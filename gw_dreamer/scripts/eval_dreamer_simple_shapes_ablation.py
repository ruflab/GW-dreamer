import os
import sys
import csv
import random
import absl.logging
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import torch
import numpy as np
from gymnasium.wrappers import TimeLimit

from RL_Simple_Shapes.Env import Simple_Env

from shimmer_ssd import DEBUG_MODE
from shimmer_ssd.modules.contrastive_loss import VSEPPContrastiveLoss
from shimmer_ssd.modules.domains import load_pretrained_domains

from shimmer.modules.selection import SelectionBase, FixedSharedSelection
from shimmer.modules.global_workspace import GlobalWorkspaceFusion
from shimmer.types import LatentsDomainGroupT
from shimmer.utils import group_device
from shimmer import ContrastiveLossType

from gw_dreamer.config_ssd import load_config
from gw_dreamer.utils.wrappers.ssd_wrapper import TerminatedWrapper, ActWrapper, FuseGwWrapper
from gw_dreamer.utils.wrappers.from_gym import DreamerV3Wrapper
from gw_dreamer.utils.utils import normalize_to_3d
from gw_dreamer import PROJECT_DIR, ROOT_DIR
from gw_dreamer.dreamer import Agent

from torch import set_float32_matmul_precision
from tqdm import tqdm

absl.logging.set_verbosity(absl.logging.ERROR)


# ============================================================================
# Evaluation settings — edit these directly instead of passing CLI flags.
# ============================================================================
CHECKPOINT_PATH = f"{ROOT_DIR}/ckpt/best_dreamer_jxetxc13.pth"
SEEDS = list(range(20))           # one seed per episode
MAX_EPISODE_STEPS = 100           # must match training-time TimeLimit

# Modality ablation settings.
#   DISCARD_MODALITY: 'vision' -> GW uses only attr  (vision weight = 0)
#                     'attr'   -> GW uses only vision (attr weight = 0)
#                     'none'   -> GW uses both equally (FixedSharedSelection)
DISCARD_MODALITY = "vision"

OUTPUT_CSV = (
    f"{ROOT_DIR}/results/csv/"
    f"eval_simple_shapes_jxetxc13_discard-{DISCARD_MODALITY}.csv"
)
# ============================================================================


class ProgressiveSingleDomainSelection(SelectionBase):
    """
    Forces the GW to fuse using only one domain by setting the other's weight to 0.

    domain: the domain that receives `value` weight ('v_latents' or 'attr').
    value:  weight assigned to `domain`; the other domain gets (1 - value).

    Examples:
      ProgressiveSingleDomainSelection('attr', 1.0)      -> only attr used
      ProgressiveSingleDomainSelection('v_latents', 1.0) -> only vision used
    """

    def __init__(self, domain: str, value: float):
        super().__init__()
        self.domain = domain
        self.value = value

    def forward(
        self,
        domains: LatentsDomainGroupT,
        encodings_pre_fusion: LatentsDomainGroupT,
    ) -> dict[str, torch.Tensor]:
        dev = group_device(domains)
        if self.domain == 'attr':
            return {
                'v_latents': torch.tensor([1.0 - self.value], device=dev),
                'attr': torch.tensor([self.value], device=dev),
            }
        else:  # 'v_latents'
            return {
                'v_latents': torch.tensor([self.value], device=dev),
                'attr': torch.tensor([1.0 - self.value], device=dev),
            }


if __name__ == '__main__':

    set_float32_matmul_precision("medium")

    config = load_config(
        PROJECT_DIR / "config",
        load_files=["train_gw_dreamer_simple_shapes.yaml"],
        debug_mode=DEBUG_MODE,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if DISCARD_MODALITY == "vision":
        selection = ProgressiveSingleDomainSelection('attr', 1.0)
    elif DISCARD_MODALITY == "attr":
        selection = ProgressiveSingleDomainSelection('v_latents', 1.0)
    elif DISCARD_MODALITY == "none":
        selection = FixedSharedSelection()
    else:
        raise ValueError(
            f"DISCARD_MODALITY must be one of 'vision', 'attr', 'none' "
            f"(got {DISCARD_MODALITY!r})"
        )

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

    gw = GlobalWorkspaceFusion.load_from_checkpoint(
        config.shimmer.global_workspace.checkpoint,
        domain_mods=domain_modules,
        gw_encoders=gw_encoders,
        gw_decoders=gw_decoders,
        workspace_dim=config.shimmer.global_workspace.latent_dim,
        loss_coefs=config.shimmer.global_workspace.loss_coefficients,
        contrastive_fn=contrastive_fn,
        strict=True,
    )

    for param in gw.parameters():
        param.requires_grad = False
    gw.eval()
    gw = gw.to(device)

    eval_env = Simple_Env(render_mode=None, boundaries=True, rot_coef=10.)
    eval_env = TerminatedWrapper(eval_env)
    eval_env = FuseGwWrapper(eval_env, gw, selection)
    eval_env = TimeLimit(eval_env, max_episode_steps=MAX_EPISODE_STEPS)
    eval_env = ActWrapper(eval_env)
    eval_env = DreamerV3Wrapper(eval_env)

    domains = {}
    for domain in config.shimmer.domains:
        base = domain.domain_type.kind.value.base
        name = domain.domain_type.name
        domains[base] = name

    model = Agent(gw, domains, eval_env.observation_space, eval_env.action_space, config.dreamer).to(device)

    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    model.requires_grad_(requires_grad=False)

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    print(f"Modality ablation -> discard={DISCARD_MODALITY}")

    episode_records = []
    pbar = tqdm(total=len(SEEDS), desc="Evaluation episodes")

    with torch.no_grad():
        for ep_idx, seed in enumerate(SEEDS):

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            observation, info = eval_env.reset(seed=seed)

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
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in episode_records:
            writer.writerow(row)

    returns = np.array([r["return"] for r in episode_records], dtype=np.float64)
    successes = np.array([r["success"] for r in episode_records], dtype=np.int64)
    success_steps_arr = np.array([r["success_steps"] for r in episode_records], dtype=np.int64)

    print("\n===== Evaluation summary =====")
    print(f"Discard modality: {DISCARD_MODALITY}")
    print(f"Episodes        : {len(episode_records)}")
    print(f"Mean return     : {returns.mean():.4f}  (std {returns.std():.4f})")
    print(f"Success rate    : {successes.mean():.4f}  ({int(successes.sum())}/{len(successes)})")
    print(f"Mean success steps/ep: {success_steps_arr.mean():.4f}")
    print(f"CSV written to  : {OUTPUT_CSV}")
