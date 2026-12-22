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
CHECKPOINT_PATH = f"{ROOT_DIR}/ckpt/best_dreamer_gyxx7lq7.pth"
SEEDS = list(range(20))           # one seed per episode
MAX_EPISODE_STEPS = None          # None -> training-time TimeLimit (500 Robodesk, 100 Meta-World)
# Config file of the trained agent; its `env` field selects Robodesk or Meta-World.
CONFIG_FILE = "train_gw_dreamer_gw_metaworld.yaml"
OUTPUT_CSV = f"{ROOT_DIR}/results/csv/eval_results_gyxx7lq7_2.csv"                 # None -> ./eval_results_<ckpt_stem>.csv
# ============================================================================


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

    domains = {}
    for domain in config.shimmer.domains:
        base = domain.domain_type.kind.value.base
        name = domain.domain_type.name
        domains[base] = name

    print(f"Environment: {config.env}, task: {config.task}")
    eval_env = make_gw_dreamer_env(config, domains, MAX_EPISODE_STEPS)

    model = Agent(gw, domains, eval_env.observation_space, eval_env.action_space, config.dreamer).to(device)

    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    model.requires_grad_(requires_grad=False)

    seeds = list(SEEDS)
    num_episodes = len(seeds)

    output_csv = OUTPUT_CSV
    if output_csv is None:
        ckpt_stem = os.path.splitext(os.path.basename(CHECKPOINT_PATH))[0]
        output_csv = f"eval_results_{ckpt_stem}.csv"
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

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
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in episode_records:
            writer.writerow(row)

    returns = np.array([r["return"] for r in episode_records], dtype=np.float64)
    successes = np.array([r["success"] for r in episode_records], dtype=np.int64)
    success_steps_arr = np.array([r["success_steps"] for r in episode_records], dtype=np.int64)

    print("\n===== Evaluation summary =====")
    print(f"Episodes        : {len(episode_records)}")
    print(f"Mean return     : {returns.mean():.4f}  (std {returns.std():.4f})")
    print(f"Success rate    : {successes.mean():.4f}  ({int(successes.sum())}/{len(successes)})")
    print(f"Mean success steps/ep: {success_steps_arr.mean():.4f}")
    print(f"CSV written to  : {output_csv}")
