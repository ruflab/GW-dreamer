import os
import sys
import csv
import random
import absl.logging
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import torch
import numpy as np

from shimmer_robodesk import DEBUG_MODE
from shimmer_robodesk.modules.contrastive_loss import VSEPPContrastiveLoss
from shimmer_robodesk.modules.domains import load_pretrained_domains

from shimmer.modules.selection import FixedSharedSelection, SelectionBase
from shimmer.types import LatentsDomainGroupT
from shimmer.utils import group_batch_size, group_device

from gw_dreamer.config import load_config
from gw_dreamer.utils.envs import make_gw_dreamer_env
from gw_dreamer.utils.utils import normalize_to_3d
from gw_dreamer import PROJECT_DIR, ROOT_DIR
from gw_dreamer.dreamer import Agent

from torch.optim.lr_scheduler import OneCycleLR
from torch.optim.optimizer import Optimizer
from shimmer import ContrastiveLossType
from shimmer.modules.global_workspace import GlobalWorkspaceFusion
from torch import set_float32_matmul_precision
from tqdm import tqdm

absl.logging.set_verbosity(absl.logging.ERROR)


# ============================================================================
# Evaluation settings — edit these directly instead of passing CLI flags.
# ============================================================================
CHECKPOINT_PATH = f"{ROOT_DIR}/ckpt/best_dreamer_i9g24ahg.pth"
SEEDS = list(range(20))           # one seed per episode
MAX_EPISODE_STEPS = None          # None -> training-time TimeLimit (500 Robodesk, 100 Meta-World)
# Config file of the trained agent; its `env` field selects Robodesk or Meta-World.
CONFIG_FILE = "train_gw_dreamer_gw_metaworld.yaml"

# Modality ablation settings.
# The discarded modality gets a weight of 0 in the GW fusion (the other one gets 1),
# as in eval_dreamer_simple_shapes_ablation.py. With 'none', both modalities are
# fused with equal weights (FixedSharedSelection, as in training).
#   DISCARD_MODALITY: 'vision', 'attr', or 'none'
#   DISCARD_MODE:     'zero'  -> also replace the discarded observation with zeros
#                     'noise' -> also replace it with Gaussian noise (std = NOISE_STD)
#   (since its fusion weight is 0, the corruption does not change the GW state)
DISCARD_MODALITY = "vision"
DISCARD_MODE = "zero"
NOISE_STD = 10.0

OUTPUT_CSV = (
    f"{ROOT_DIR}/results/csv/"
    f"eval_results_i9g24ahg_discard-{DISCARD_MODALITY}-{DISCARD_MODE}.csv"
)
# ============================================================================


class SingleDomainSelection(SelectionBase):
    """Gives all the fusion weight to `keep_domain` and 0 to the other domains."""

    def __init__(self, keep_domain: str):
        super().__init__()
        self.keep_domain = keep_domain

    def forward(
        self, domains: LatentsDomainGroupT, encodings_pre_fusion: LatentsDomainGroupT
    ) -> dict[str, torch.Tensor]:
        bs = group_batch_size(domains)
        device = group_device(domains)
        return {
            domain: torch.full((bs,), 1.0 if domain == self.keep_domain else 0.0, device=device)
            for domain in domains
        }


def corrupt_observation(observation, discard_key, mode, noise_std, rng):
    """Replace the chosen modality in-place with zeros or Gaussian noise."""
    if discard_key is None:
        return observation
    arr = observation[discard_key]
    if mode == "zero":
        observation[discard_key] = np.zeros_like(arr)
    elif mode == "noise":
        observation[discard_key] = rng.normal(
            loc=0.0, scale=noise_std, size=arr.shape
        ).astype(arr.dtype)
    else:
        raise ValueError(f"Unknown DISCARD_MODE: {mode!r}")
    return observation


if __name__ == '__main__':

    set_float32_matmul_precision("medium")

    config = load_config(
        PROJECT_DIR / "config",
        load_files=[CONFIG_FILE],
        debug_mode=DEBUG_MODE,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    domain_modules, gw_encoders, gw_decoders = load_pretrained_domains(
        config.shimmer.domains,
        config.shimmer.global_workspace.latent_dim,
        config.shimmer.global_workspace.encoders.hidden_dim,
        config.shimmer.global_workspace.encoders.n_layers,
        config.shimmer.global_workspace.decoders.hidden_dim,
        config.shimmer.global_workspace.decoders.n_layers,
        is_linear=config.shimmer.global_workspace.linear_domains,
        bias=config.shimmer.global_workspace.linear_domains_use_bias,
    )

    contrastive_fn: ContrastiveLossType | None = None
    if config.shimmer.global_workspace.vsepp_contrastive_loss:
        contrastive_fn = VSEPPContrastiveLoss(
            config.shimmer.global_workspace.vsepp_margin,
            config.shimmer.global_workspace.vsepp_measure,
            config.shimmer.global_workspace.vsepp_max_violation,
            torch.tensor([1 / 0.07]).log(),
        )

    def get_scheduler(optimizer: Optimizer) -> OneCycleLR:
        return OneCycleLR(
            optimizer,
            config.shimmer.training.optim.max_lr,
            config.shimmer.training.max_steps,
            pct_start=config.shimmer.training.optim.pct_start,
            div_factor=config.shimmer.training.optim.max_lr / config.shimmer.training.optim.start_lr,
            final_div_factor=config.shimmer.training.optim.max_lr
            / config.shimmer.training.optim.end_lr,
        )
    
    domains = {}
    for domain in config.shimmer.domains:
        base = domain.domain_type.kind.value.base
        name = domain.domain_type.name
        domains[base] = name

    # Resolve modality choice into the actual observation key used downstream.
    if DISCARD_MODALITY == "vision":
        discard_key = domains['v']
        selection = SingleDomainSelection(keep_domain=domains['attr'])
    elif DISCARD_MODALITY == "attr":
        discard_key = domains['attr']
        selection = SingleDomainSelection(keep_domain=domains['v'])
    elif DISCARD_MODALITY == "none":
        discard_key = None
        selection = FixedSharedSelection()
    else:
        raise ValueError(
            f"DISCARD_MODALITY must be one of 'vision', 'attr', 'none' "
            f"(got {DISCARD_MODALITY!r})"
        )

    gw = GlobalWorkspaceFusion(
        {name: module.eval() for name, module in domain_modules.items()},
        gw_encoders,
        gw_decoders,
        config.shimmer.global_workspace.latent_dim,
        config.shimmer.global_workspace.loss_coefficients,
        config.shimmer.global_workspace.selection_temperature,
        config.shimmer.training.optim.lr,
        config.shimmer.training.optim.weight_decay,
        learn_logit_scale=config.shimmer.global_workspace.learn_logit_scale,
        contrastive_loss=contrastive_fn,
        scheduler=get_scheduler,
    )

    print(f"Environment: {config.env}, task: {config.task}")
    eval_env = make_gw_dreamer_env(config, domains, MAX_EPISODE_STEPS)

    model = Agent(gw, domains, eval_env.observation_space, eval_env.action_space, config.dreamer).to(device)

    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    model.requires_grad_(requires_grad=False)
    # The agent fuses its observations with `model.selection_module` (see Agent.encode_obs)
    model.selection_module = selection

    seeds = list(SEEDS)
    num_episodes = len(seeds)

    output_csv = OUTPUT_CSV
    if output_csv is None:
        ckpt_stem = os.path.splitext(os.path.basename(CHECKPOINT_PATH))[0]
        output_csv = (
            f"eval_results_{ckpt_stem}_discard-"
            f"{DISCARD_MODALITY}-{DISCARD_MODE}.csv"
        )

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    print(
        f"Modality ablation -> discard={DISCARD_MODALITY}, mode={DISCARD_MODE}"
        + (f", noise_std={NOISE_STD}" if DISCARD_MODE == "noise" else "")
    )

    episode_records = []

    pbar = tqdm(total=num_episodes, desc="Evaluation episodes")

    with torch.no_grad():
        for ep_idx, seed in enumerate(seeds):

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            # Independent RNG so noise corruption is reproducible per seed
            # but does not perturb the env / model RNGs.
            corruption_rng = np.random.default_rng(seed)

            observation, info = eval_env.reset(seed=seed)
            observation = corrupt_observation(
                observation, discard_key, DISCARD_MODE, NOISE_STD, corruption_rng
            )

            carry = None
            ep_return = 0.0
            ep_len = 0
            success_steps = 0
            first_success_step = -1
            done = False

            while not done:
                observation = normalize_to_3d(observation)
                tensor_observation = {
                    key: torch.from_numpy(value).to(device)
                    for key, value in observation.items()
                }
                act, carry = model(tensor_observation, carry)
                act = {name: value[0, 0] for name, value in act.items()}

                observation, info = eval_env.step(act)
                observation = corrupt_observation(
                    observation, discard_key, DISCARD_MODE, NOISE_STD, corruption_rng
                )

                step_reward = float(np.asarray(observation['reward']).item())
                step_success = int(info.get('success', 0))

                ep_return += step_reward
                ep_len += 1
                success_steps += step_success
                if step_success and first_success_step < 0:
                    first_success_step = ep_len

                done = bool(observation['is_last'])

            episode_records.append({
                "episode": ep_idx,
                "seed": seed,
                "return": ep_return,
                "ep_len": ep_len,
                "success_steps": success_steps,
                "success": int(success_steps > 0),
                "first_success_step": first_success_step,
            })

            pbar.update(1)
            pbar.set_postfix({
                "return": f"{ep_return:.2f}",
                "success": success_steps > 0,
            })

    pbar.close()

    fieldnames = ["episode", "seed", "return", "ep_len", "success_steps", "success", "first_success_step"]
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in episode_records:
            writer.writerow(row)

    returns = np.array([r["return"] for r in episode_records], dtype=np.float64)
    successes = np.array([r["success"] for r in episode_records], dtype=np.int64)
    success_steps_arr = np.array([r["success_steps"] for r in episode_records], dtype=np.int64)

    print("\n===== Evaluation summary =====")
    print(f"Discard modality: {DISCARD_MODALITY} ({DISCARD_MODE})")
    print(f"Episodes        : {len(episode_records)}")
    print(f"Mean return     : {returns.mean():.4f}  (std {returns.std():.4f})")
    print(f"Success rate    : {successes.mean():.4f}  ({int(successes.sum())}/{len(successes)})")
    print(f"Mean success steps/ep: {success_steps_arr.mean():.4f}")
    print(f"CSV written to  : {output_csv}")
