import gymnasium as gym
from gymnasium.wrappers import TimeLimit

from gw_dreamer.utils.wrappers.from_gym import DreamerV3Wrapper

# Episode length (in agent steps) used at training time for each environment.
DEFAULT_MAX_EPISODE_STEPS = {"robodesk": 500, "metaworld": 100}


def make_gw_dreamer_env(config, domains: dict[str, str], max_episode_steps: int | None = None):
    """
    Creates the environment selected by `config.env` ("robodesk" or "metaworld") for
    `config.task`, with observations encoded for the GW domains (DINOv2 features + state).
    """
    if max_episode_steps is None:
        max_episode_steps = DEFAULT_MAX_EPISODE_STEPS[config.env]

    if config.env == "robodesk":
        import robodesk
        from gw_dreamer.utils.wrappers.robodesk_wrapper import (
            RawObservationWrapper,
            TerminatedWrapper,
            UniEncObsGW,
        )

        attr_args = config.shimmer.domains[1].args
        vel = not (attr_args["no_vel_robot"] and attr_args["no_vel_objects"])

        env = robodesk.RoboDesk(task=config.task, reward='dense', action_repeat=4, episode_length=500 * 4)
        env = TerminatedWrapper(env)
        env = RawObservationWrapper(env)
        env = UniEncObsGW(env, domains, vel=vel, conf=config.shimmer)

    elif config.env == "metaworld":
        import metaworld  # noqa: F401  (registers Meta-World envs with gymnasium)
        from gw_dreamer.utils.wrappers.meta_world_wrapper import (
            RenderWrapper,
            TerminatedWrapper,
            UniEncObsGW,
        )

        env = gym.make("Meta-World/MT1", env_name=config.task, render_mode='rgb_array', camera_name='corner2')
        env = TerminatedWrapper(env)
        env = RenderWrapper(env)
        env = UniEncObsGW(env, domains)

    else:
        raise ValueError(f"Unknown env {config.env!r}, expected 'robodesk' or 'metaworld'")

    env = TimeLimit(env, max_episode_steps=max_episode_steps)
    return DreamerV3Wrapper(env)
