import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import numpy as np
from gymnasium.wrappers import TimeLimit

from RL_Simple_Shapes.Env import Simple_Env
from gw_dreamer.utils.wrappers.ssd_wrapper import TerminatedWrapper

N_EPISODES      = 20
MAX_EPISODE_STEPS = 100

env = Simple_Env(render_mode=None, boundaries=True, rot_coef=10.)
env = TerminatedWrapper(env)
env = TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)

returns = []
for seed in range(N_EPISODES):
    obs, _ = env.reset(seed=seed)
    ep_return = 0.0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_return += reward
        done = terminated or truncated
    returns.append(ep_return)
    print(f"Episode {seed:2d}  return={ep_return:.2f}")

returns = np.array(returns)
print(f"\nMean return: {returns.mean():.2f}  (std {returns.std():.2f})")
