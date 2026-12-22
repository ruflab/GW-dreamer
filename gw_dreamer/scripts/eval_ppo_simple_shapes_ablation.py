import os
import sys
import csv
import random
import absl.logging
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import torch
import numpy as np
from stable_baselines3 import PPO

from shimmer_ssd import DEBUG_MODE
from shimmer.modules.selection import FixedSharedSelection

from gw_dreamer.config_ssd import load_config
from gw_dreamer.scripts.eval_dreamer_simple_shapes_ablation import ProgressiveSingleDomainSelection
from gw_dreamer.scripts.train_ppo_simple_shapes import load_frozen_gw, make_gw_env, MAX_EPISODE_STEPS
from gw_dreamer import PROJECT_DIR, ROOT_DIR

from torch import set_float32_matmul_precision
from tqdm import tqdm

absl.logging.set_verbosity(absl.logging.ERROR)


# ============================================================================
# Evaluation settings — edit these directly instead of passing CLI flags.
# Same protocol as eval_dreamer_simple_shapes_ablation.py.
# ============================================================================
CHECKPOINT_PATH = f"{ROOT_DIR}/ckpt/ppo_<run_id>.zip"   # written by train_ppo_simple_shapes.py
SEEDS = list(range(20))           # one seed per episode
DETERMINISTIC = False             # sample actions from the policy (SB3 predict default)

# Modality ablation settings.
#   DISCARD_MODALITY: 'vision' -> GW uses only attr  (vision weight = 0)
#                     'attr'   -> GW uses only vision (attr weight = 0)
#                     'none'   -> GW uses both equally (FixedSharedSelection, as in training)
DISCARD_MODALITY = "vision"

OUTPUT_CSV = (
    f"{ROOT_DIR}/results/csv/"
    f"eval_ppo_simple_shapes_{os.path.splitext(os.path.basename(CHECKPOINT_PATH))[0]}"
    f"_discard-{DISCARD_MODALITY}.csv"
)
# ============================================================================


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

    gw = load_frozen_gw(config, device)
    eval_env = make_gw_env(gw, selection)

    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    model = PPO.load(CHECKPOINT_PATH, device=device)

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    print(f"Modality ablation -> discard={DISCARD_MODALITY}")

    episode_records = []
    pbar = tqdm(total=len(SEEDS), desc="Evaluation episodes")

    for ep_idx, seed in enumerate(SEEDS):

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        observation, info = eval_env.reset(seed=seed)

        ep_return = 0.0
        ep_len = 0
        success_steps = 0
        first_success_step = -1
        done = False

        while not done:
            action, _ = model.predict(observation, deterministic=DETERMINISTIC)
            observation, reward, terminated, truncated, info = eval_env.step(int(action))

            step_success = int(info.get('success', 0))

            ep_return += float(reward)
            ep_len += 1
            success_steps += step_success
            if step_success and first_success_step < 0:
                first_success_step = ep_len

            done = terminated or truncated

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
    print(f"Max ep. steps   : {MAX_EPISODE_STEPS}")
    print(f"Mean return     : {returns.mean():.4f}  (std {returns.std():.4f})")
    print(f"Success rate    : {successes.mean():.4f}  ({int(successes.sum())}/{len(successes)})")
    print(f"Mean success steps/ep: {success_steps_arr.mean():.4f}")
    print(f"CSV written to  : {OUTPUT_CSV}")
