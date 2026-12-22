import numpy as np
from gymnasium import ObservationWrapper, Wrapper
from gymnasium import spaces
import gymnasium as gym
import torch
from gw_dreamer.utils.utils import NormalizeAttributes, tensor_to_attribute


class ActWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        action = action.item()
        obs, reward, done, truncated, info = self.env.step(action)
        return obs, reward, done, truncated, info
    

class TerminatedWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)

        self.env = env

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['success'] = 0.
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info['success'] = 0.
        if terminated:
            info['success'] = 1.0
        return obs, reward, terminated, truncated, info


class FuseGwWrapper(ObservationWrapper):
    def __init__(self, env, gw_model, selection):
        super().__init__(env)
        self.gw = gw_model
        self.device = next(gw_model.parameters()).device

        latent_dim = self.gw.workspace_dim
        self.observation_space = spaces.Box(
            low=-1., high=1., shape=(latent_dim,), dtype=np.float32
        )

        self.selection = selection

        self.norm_attr = NormalizeAttributes()

    def observation(self, observation):

        img = torch.tensor(observation['v']/255.).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        attr = tensor_to_attribute(torch.tensor(observation['attr']).unsqueeze(0))
        attr = self.norm_attr(attr).to(self.device)
        attr = attr.to(self.device).to(torch.float32)

        with torch.no_grad():
            uni_img = self.gw.domain_mods['v_latents'].visual_module.vae.encoder(img)[0]
            uni_attr = self.gw.domain_mods['attr'].vae.encoder(attr)[0]
            gw_obs = self.gw.encode_and_fuse({frozenset({'attr', 'v_latents'}): {'v_latents': uni_img, 'attr': uni_attr}}, self.selection)[frozenset({'attr', 'v_latents'})]

        return gw_obs.cpu().numpy()


class UniEncObsGW(ObservationWrapper):
    """
    Observations for training the GW end-to-end: the image is encoded with the frozen
    visual VAE (input of the `v_latents` domain) and the attributes are normalized
    ([one-hot category (3), attributes (8)] concatenated, input of the `attr` domain).
    """

    def __init__(self, env, domain_modules, domains):
        super().__init__(env)
        self.visual_module = domain_modules[domains['v']].visual_module
        self.device = next(self.visual_module.parameters()).device
        self.domains = domains

        self.observation_space = spaces.Dict({
            domains['v']: spaces.Box(-np.inf, np.inf, shape=(1, self.visual_module.latent_dim), dtype=np.float32),
            domains['attr']: spaces.Box(-np.inf, np.inf, shape=(1, 11), dtype=np.float32),
        })

        self.norm_attr = NormalizeAttributes(image_size=32)

    def observation(self, observation):
        img = torch.tensor(observation['v'] / 255.).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        attr = tensor_to_attribute(torch.tensor(observation['attr']).unsqueeze(0))
        attr = self.norm_attr(attr).float()

        with torch.no_grad():
            uni_img = self.visual_module.encode(img)

        return {
            self.domains['v']: uni_img.cpu().numpy(),
            self.domains['attr']: attr.cpu().numpy(),
        }


class RawObservationWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        info['raw_obs'] = obs['v']
        return obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['raw_obs'] = obs['v']
        return obs, info
