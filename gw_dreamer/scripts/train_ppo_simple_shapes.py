import os
import sys
import absl.logging
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import numpy as np
import torch
import torch.nn as nn

from gymnasium.wrappers import FlattenObservation, TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from RL_Simple_Shapes.Env import Simple_Env

from shimmer_ssd import DEBUG_MODE
from shimmer_ssd.modules.contrastive_loss import VSEPPContrastiveLoss
from shimmer_ssd.modules.domains import load_pretrained_domains

from gw_dreamer.config_ssd import load_config
from gw_dreamer.utils.wrappers.ssd_wrapper import FuseGwWrapper, TerminatedWrapper
from gw_dreamer.utils.logger import WandbLogger, LoggersContainer
from gw_dreamer import PROJECT_DIR, ROOT_DIR

from shimmer import ContrastiveLossType
from shimmer.modules.global_workspace import GlobalWorkspaceFusion
from shimmer.modules.selection import FixedSharedSelection, SelectionBase
from torch import set_float32_matmul_precision

absl.logging.set_verbosity(absl.logging.ERROR)


# ============================================================================
# PPO settings — edit these directly instead of passing CLI flags.
# The GW checkpoint and wandb settings come from train_gw_dreamer_simple_shapes.yaml.
# ============================================================================
SEED = 0
N_ENVS = 4
MAX_EPISODE_STEPS = 100           # same TimeLimit as Dreamer
TOTAL_TIMESTEPS = 1_000_000

PPO_SETTINGS = dict(
    policy="MlpPolicy",
    learning_rate=1e-3,
    n_steps=256,
    batch_size=512,
    n_epochs=10,
    gamma=0.9,
    gae_lambda=0.95,
    vf_coef=0.5,
    ent_coef=0.001,
    policy_kwargs=dict(net_arch=[256, 256, 256], activation_fn=nn.ReLU),
)
# ============================================================================


def count_trainable_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def load_frozen_gw(config, device) -> GlobalWorkspaceFusion:
    """Loads the pretrained Global Workspace used as a frozen observation encoder."""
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
    return gw.to(device)


def make_gw_env(gw: GlobalWorkspaceFusion, selection: SelectionBase):
    """Simple Shapes env whose observation is the fused GW latent (as for Dreamer)."""
    env = Simple_Env(render_mode=None, boundaries=True, rot_coef=10.)
    env = TerminatedWrapper(env)
    env = FuseGwWrapper(env, gw, selection)
    env = FlattenObservation(env)  # FuseGwWrapper returns (1, D); SB3 expects (D,)
    env = TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)
    return env


class EpisodeLoggerCallback(BaseCallback):
    """Logs return, length and success of finished episodes with the project logger."""

    def __init__(self, ep_logger: LoggersContainer):
        super().__init__()
        self.ep_logger = ep_logger

    def _on_step(self) -> bool:
        episodes = [info for info in self.locals["infos"] if "episode" in info]
        if episodes:
            self.ep_logger.log({
                "train/return_one_ep": np.mean([info["episode"]["r"] for info in episodes]),
                "train/len_one_ep": np.mean([info["episode"]["l"] for info in episodes]),
                "train/success": np.mean([info["success"] for info in episodes]),
                "nb_env_steps": self.num_timesteps,
            }, step=self.num_timesteps)
        return True


if __name__ == '__main__':

    set_float32_matmul_precision("medium")

    config = load_config(
        PROJECT_DIR / "config",
        load_files=["train_gw_dreamer_simple_shapes.yaml"],
        debug_mode=DEBUG_MODE,
    )

    loggers = []
    if config.wandb.enabled:
        loggers.append(
            WandbLogger(
                project_name="dreamerv3",
                config=config
            )
        )
        loggers[0].run.config.update({
            "model": "PPO",
            "seed": SEED,
            "n_envs": N_ENVS,
            "total_timesteps": TOTAL_TIMESTEPS,
            "ppo": {k: str(v) for k, v in PPO_SETTINGS.items()},
        })
    logger = LoggersContainer(loggers)
    run_id = loggers[0].run.id if loggers else "local"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gw = load_frozen_gw(config, device)
    selection = FixedSharedSelection()

    def make_env(rank: int):
        def _init():
            env = Monitor(make_gw_env(gw, selection), info_keywords=("success",))
            env.reset(seed=SEED + rank)
            return env
        return _init

    set_random_seed(SEED)
    env = DummyVecEnv([make_env(i) for i in range(N_ENVS)])

    model = PPO(env=env, seed=SEED, verbose=1, **PPO_SETTINGS)

    print(f"Trainable parameters: {count_trainable_parameters(model.policy)}")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
        callback=EpisodeLoggerCallback(logger),
    )

    save_path = ROOT_DIR / "ckpt" / f"ppo_{run_id}.zip"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    print(f"Model saved to {save_path}")

    logger.finish()
