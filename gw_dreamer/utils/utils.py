import torch
from torch.nn import functional as F
from collections.abc import Sequence

import numpy as np


def tensor_to_attribute(tensor: Sequence[torch.Tensor]) -> Sequence[torch.Tensor]:
    category = tensor[:, 0]
    attr = tensor[:, 1:]

    return [
        F.one_hot(category.to(torch.int64), num_classes=3),
        torch.cat(
            [
                attr[:,0].unsqueeze(1),
                attr[:,1].unsqueeze(1),
                attr[:,2].unsqueeze(1),
                torch.cos(attr[:,3]).unsqueeze(1),
                torch.sin(attr[:,3]).unsqueeze(1),
                (attr[:,4] / 255).unsqueeze(1),
                (attr[:,5] / 255).unsqueeze(1),
                (attr[:,6] / 255).unsqueeze(1),
            ], dim=1
        )
    ]


class NormalizeAttributes:
    def __init__(self, min_size: int = 7, max_size: int = 14, image_size: int = 32):
        self.min_size = min_size
        self.max_size = max_size
        self.scale_size = self.max_size - self.min_size

        self.image_size = image_size
        self.min_position = self.max_size // 2
        self.max_position = self.image_size - self.min_position
        self.scale_position = self.max_position - self.min_position

    def __call__(self, attributes: Sequence[torch.Tensor]) -> Sequence[torch.Tensor]:
        category = attributes[0]
        attr = attributes[1]
        attr[:,0] = ((attr[:,0] - self.min_position) / self.scale_position) * 2 - 1
        attr[:,1] = ((attr[:,1] - self.min_position) / self.scale_position) * 2 - 1
        attr[:,2] = ((attr[:,2] - self.min_size) / self.scale_size) * 2 - 1
        attr[:,5] = attr[:,5] * 2 - 1
        attr[:,6] = attr[:,6] * 2 - 1
        attr[:,7] = attr[:,7] * 2 - 1
        return torch.cat([category, attr], dim=-1)


def normalize_to_3d(data_dict, target_shape=None):
    """
    Normalize all arrays in dictionary to 3D shape (T, B, D).
    
    Parameters:
    - data_dict: Dictionary containing arrays of max 3 dimensions
    - target_shape: Optional tuple (T, B, D) to specify exact target dimensions
    
    Returns:
    - Dictionary with all arrays reshaped to 3D
    """
    normalized_dict = {}
    
    for key, array in data_dict.items():
        # Convert to numpy array if not already
        arr = np.array(array)
        
        # Get current shape
        current_shape = arr.shape
        current_dims = len(current_shape)
        
        if key == 'v':
            normalized_arr = arr.reshape(1, *current_shape)
        else:
            if current_dims == 0:  # Scalar
                # Convert scalar to (1, 1, 1)
                normalized_arr = arr.reshape(1, 1, 1)
                
            elif current_dims == 1:  # 1D array
                # Convert (D,) to (1, 1, D)
                normalized_arr = arr.reshape(1, 1, current_shape[0])
                
            elif current_dims == 2:  # 2D array
                # Convert (B, D) to (1, B, D)
                normalized_arr = arr.reshape(1, current_shape[0], current_shape[1])
                
            elif current_dims == 3:  # Already 3D
                # Keep as is - already (T, B, D)
                normalized_arr = arr
                
            else:
                raise ValueError(f"Array '{key}' has more than 3 dimensions: {current_shape}")
        
        # If target_shape is specified, broadcast/pad to match
        if target_shape is not None:
            T_target, B_target, D_target = target_shape
            T_current, B_current, D_current = normalized_arr.shape
            
            # Broadcast or pad each dimension as needed
            if T_current == 1 and T_target > 1:
                # Repeat along T dimension
                normalized_arr = np.repeat(normalized_arr, T_target, axis=0)
            elif T_current != T_target:
                raise ValueError(f"Cannot reshape T dimension from {T_current} to {T_target} for key '{key}'")
                
            if B_current == 1 and B_target > 1:
                # Repeat along B dimension
                normalized_arr = np.repeat(normalized_arr, B_target, axis=1)
            elif B_current != B_target:
                raise ValueError(f"Cannot reshape B dimension from {B_current} to {B_target} for key '{key}'")
                
            if D_current == 1 and D_target > 1:
                # Repeat along D dimension
                normalized_arr = np.repeat(normalized_arr, D_target, axis=2)
            elif D_current != D_target:
                # Pad or truncate D dimension
                if D_current < D_target:
                    # Pad with zeros
                    pad_width = ((0, 0), (0, 0), (0, D_target - D_current))
                    normalized_arr = np.pad(normalized_arr, pad_width, mode='constant', constant_values=0)
                elif D_current > D_target:
                    # Truncate
                    normalized_arr = normalized_arr[:, :, :D_target]
        
        normalized_dict[key] = normalized_arr
    
    return normalized_dict


def concat_dict(mapping, batch_shape=None):
    tensors = [v for k, v in sorted(mapping.items(), key=lambda x: x[0])]
    if batch_shape is not None:
        tensors = [v.reshape(*batch_shape, -1) for v in tensors]
    return torch.cat(tensors, dim=-1)
