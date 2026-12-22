import numpy as np
from gymnasium import ObservationWrapper, Wrapper
from gymnasium import spaces
import gymnasium as gym
import torch
import torch.nn.functional as F

from robodesk_dataset.pre_process import NormalizeAttr


class TerminatedWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)

        self.env = env

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        obs, reward, _, truncated, info = self.env.step(action)
        return obs, reward, False, truncated, info


class RawObservationWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        info['raw_obs'] = obs['image']
        info['big_image'] = obs['big_image']
        return obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['raw_obs'] = obs['image']
        info['big_image'] = obs['big_image']
        return obs, info
    

class FuseGwWrapper(ObservationWrapper):
    def __init__(self, env, gw_model, selection, conf):
        super().__init__(env)
        self.gw = gw_model
        self.device = next(gw_model.parameters()).device

        latent_dim = self.gw.workspace_dim
        self.observation_space = spaces.Box(
            low=-1., high=1., shape=(latent_dim,), dtype=np.float32
        )

        self.selection = selection
        
        self.pre_process_attr = NormalizeAttr(conf.dataset.path)

    def observation(self, observation):

        img = torch.tensor(observation['image']/255.).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        attr_name = ['qpos_robot', 'qvel_robot', 'end_effector', 'qpos_objects', 'qvel_objects']
        attr_arr = np.concatenate([observation[key] for key in attr_name], axis=0)
        attr = torch.tensor(attr_arr)
        attr = self.pre_process_attr(attr)
        attr = attr.to(self.device).to(torch.float32).unsqueeze(0)

        with torch.no_grad():
            uni_img = self.gw.domain_mods['v_latents'].visual_module.vae.encoder(img)[0]
            uni_attr = self.gw.domain_mods['attr'].vae.encoder(attr)[0]
            gw_obs = self.gw.encode_and_fuse({frozenset({'attr', 'v_latents'}): {'v_latents': uni_img, 'attr': uni_attr}}, self.selection)[frozenset({'attr', 'v_latents'})]

        return gw_obs.cpu().numpy()


class UniEncObsGW(ObservationWrapper):
    def __init__(self, env, domains, conf, vel=True, device='cuda'):
        super().__init__(env)

        self.dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.dino = self.dino.to('cuda')
        self.dino.eval()
        self.domains = domains

        if vel:
            self.observation_space = spaces.Dict({
                self.domains['v']: spaces.Box(0.0, 1.0, shape=(1, 768), dtype=np.float32),
                self.domains['attr']: spaces.Box(-np.inf, np.inf, shape=(1,76), dtype=np.float32) 
            })
        else:
            self.observation_space = spaces.Dict({
                self.domains['v']: spaces.Box(0.0, 1.0, shape=(1, 768), dtype=np.float32),
                self.domains['attr']: spaces.Box(-np.inf, np.inf, shape=(1,41), dtype=np.float32) 
            })

        self.vel = vel
        self.pre_process_attr = NormalizeAttr(conf.dataset.path)
        self.device = device

    def observation(self, observation):

        img = torch.tensor(observation['image']/255.).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        img = F.interpolate(img, size=(224, 224), mode='bicubic', align_corners=False)
        attr_name = ['qpos_robot', 'qvel_robot', 'end_effector', 'qpos_objects', 'qvel_objects']
        attr_arr = np.concatenate([observation[key] for key in attr_name], axis=0)
        attr = torch.tensor(attr_arr)
        attr = self.pre_process_attr(attr)
        if not self.vel:
            attr = torch.cat((attr[:9], attr[18:50]), dim=0)
        attr = attr.unsqueeze(0).numpy()
        with torch.no_grad():
            uni_img = self.dino(img.to('cuda'))

        obs = {self.domains['v']: uni_img.cpu().numpy(), self.domains['attr']: attr}
        
        return obs
