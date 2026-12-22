import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DreamerV3Wrapper(gym.Wrapper):
    """
    Minimal Gymnasium wrapper for DreamerV3-style episode handling.
    
    Adds episode boundary metadata and handles automatic resets to create
    a continuous experience stream.
    """
    
    def __init__(self, env):
        super().__init__(env)
        
        # Add reset action to action space
        if isinstance(self.action_space, spaces.Dict):
            self.action_space = spaces.Dict({
                **self.action_space.spaces,
                'reset': spaces.Discrete(2)  # 0 = no reset, 1 = reset
            })
        else:
            # Wrap single action space in dict with reset
            self.action_space = spaces.Dict({
                'action': self.action_space,
                'reset': spaces.Discrete(2)
            })
        
        # Add metadata to observation space
        if isinstance(self.observation_space, spaces.Dict):
            self.observation_space = spaces.Dict({
                **self.observation_space.spaces,
                'reward': spaces.Box(low=-np.inf, high=np.inf, shape=(), dtype=np.float32),
                'is_first': spaces.Discrete(2),
                'is_last': spaces.Discrete(2), 
                'is_terminal': spaces.Discrete(2)
            })
        else:
            # Wrap single observation space in dict with metadata
            self.observation_space = spaces.Dict({
                'obs': self.observation_space,
                'reward': spaces.Box(low=-np.inf, high=np.inf, shape=(), dtype=np.float32),
                'is_first': spaces.Discrete(2),
                'is_last': spaces.Discrete(2),
                'is_terminal': spaces.Discrete(2)
            })
        
        self._done = True
        self._last_obs = None
        self._last_info = None

    def reset(self, **kwargs):
        """Reset environment and return first observation with metadata."""
        obs, info = self.env.reset(**kwargs)
        self._done = False
        self._last_info = info
        
        # Wrap observation if needed
        if not isinstance(obs, dict):
            obs = {'obs': obs}
            
        # Add metadata
        obs.update({
            'reward': np.float32(0.0),
            'is_first': True,
            'is_last': False,
            'is_terminal': False
        })
        
        self._last_obs = obs
        return obs, info

    def step(self, action):
        """
        Step with automatic reset handling and episode metadata.
        
        Args:
            action: Dict with 'action' key and optional 'reset' key
        """
        # Handle explicit or automatic reset
        if action.get('reset', False) or self._done:
            return self.reset()
        
        # Extract the actual action for the environment
        if 'action' in action:
            env_action = action['action'].cpu()
        else:
            # If no 'action' key, assume the dict IS the action (minus reset)
            env_action = {k: v.cpu() for k, v in action.items() if k != 'reset'}
            if len(env_action) == 1:
                env_action = list(env_action.values())[0]
        
        # Step the environment
        obs, reward, terminated, truncated, info = self.env.step(env_action)
        
        # Track episode state
        self._done = terminated or truncated
        self._last_info = info
        
        # Wrap observation if needed
        if not isinstance(obs, dict):
            obs = {'obs': obs}
        
        # Add metadata
        obs.update({
            'reward': np.float32(reward),
            'is_first': False,
            'is_last': bool(self._done),
            'is_terminal': bool(terminated)  # Only true termination, not truncation
        })
        
        self._last_obs = obs
        return obs, info
