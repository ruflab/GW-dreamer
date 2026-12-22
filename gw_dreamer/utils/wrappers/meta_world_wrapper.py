import numpy as np
from gymnasium import ObservationWrapper, Wrapper
from gymnasium import spaces
import torch
import torch.nn.functional as F


class TerminatedWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)

        self.env = env

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        action = action.numpy()
        obs, reward, done, truncated, info = self.env.step(action)
        return obs, reward, done, truncated, info


class RenderWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)

        self.observation_space = spaces.Dict({
            'image': spaces.Box(0.0, 255.0, shape=(1, 3, 224, 224), dtype=np.uint8),
            'state': spaces.Box(-np.inf, np.inf, shape=(1,39), dtype=np.float32) 
        })

        self.env = env
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        image = self.env.render()
        image = np.rot90(image, k=2)
        obs = {'image': image, 'state': obs}
        info['raw_obs'] = image
        info['success'] = False
        return obs, info

    def step(self, action):
        obs, reward, _, truncated, info = self.env.step(action)
        image = self.env.render()
        image = np.rot90(image, k=2)
        obs = {'image': image, 'state': obs}
        info['raw_obs'] = image
        return obs, reward, False, truncated, info


class UniEncObsGW(ObservationWrapper):
    def __init__(self, env, domains, device='cuda'):
        super().__init__(env)

        self.dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        self.dino = self.dino.to('cuda')
        self.dino.eval()
        self.domains = domains

        
        self.observation_space = spaces.Dict({
            self.domains['v']: spaces.Box(0.0, 1.0, shape=(1, 384), dtype=np.float32),
            self.domains['attr']: spaces.Box(-np.inf, np.inf, shape=(1,39), dtype=np.float32) 
        })
        
        self.device = device

    def observation(self, observation):

        img = torch.tensor(observation['image']/255.).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        img = (img - mean) / std
        img = F.interpolate(img, size=(224, 224), mode='bicubic', align_corners=False)
        attr = torch.tensor(observation['state'])
        attr = attr.to(torch.float32).unsqueeze(0).numpy()
        with torch.no_grad():
            uni_img = self.dino(img.to('cuda'))

        obs = {self.domains['v']: uni_img.cpu().numpy(), self.domains['attr']: attr}
        
        return obs
