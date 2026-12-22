from collections.abc import Sequence

import torch
import numpy as np


def separate_attr(tensor: torch.Tensor) -> Sequence[torch.Tensor]:

    pos = torch.cat((tensor[:9], tensor[18:50]), dim=0)
    vel = torch.cat((tensor[9:18], tensor[50:]), dim=0)

    return [pos, vel]


class NormalizeAttr:
    def __init__(self, dataset_path: str):
        self.mean = torch.from_numpy(np.load(f'{dataset_path}/mean_labels.npy'))
        self.std = torch.from_numpy(np.load(f'{dataset_path}/std_labels.npy'))

    def __call__(self, attr: torch.Tensor):
        mean = self.mean.to(attr.device)
        std = self.std.to(attr.device)

        return (attr - mean) / std
