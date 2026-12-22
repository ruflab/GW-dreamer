import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as torchdist

from typing import Union, Dict
from torch import Tensor
from typing import Callable


def symlog(x):
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class Input:
    def __init__(self, keys, featdims=1):
        self.keys = keys
        self.featdims = featdims

    def __call__(self, inputs: Union[torch.Tensor, Dict[str, torch.Tensor]], bdims=2, dtype=torch.float32):
        if isinstance(inputs, torch.Tensor):
            return inputs.to(dtype)
        elif isinstance(inputs, dict):
            feats = [inputs[k].to(dtype) for k in self.keys if k in inputs]
            return torch.cat(feats, dim=-1)
        else:
            raise TypeError("Unsupported input type for Input module")


class MLP(nn.Module):
    def __init__(self, shape, dist='mse', inputs=['tensor'], in_dim=256, out_dim=255, layers=2, units=256, **kw):
        super().__init__()
        self.shape = shape
        self.dist = dist
        self.inputs = Input(inputs, featdims=1)

        self.hidden_layers = nn.ModuleList()
        self.units = units

        for i in range(layers):
            self.hidden_layers.append(nn.Linear(in_dim, units))
            in_dim = units

        if isinstance(self.shape, dict):
            self.output_heads = nn.ModuleDict()
            for k, v in self.shape.items():
                self.output_heads[k.replace('/', '_').replace('.', '_')] = Dist(v, units, out_dim, self.dist[k], **kw)
        else:
            self.output_heads = nn.ModuleDict({
                'dist': Dist(self.shape, units, out_dim, self.dist, **kw)
            })

    def forward(self, inputs, bdims=2):
        feat = self.inputs(inputs, bdims, dtype=torch.float32)
        B = feat.shape[:bdims]
        x = feat.view(-1, feat.shape[-1])
        for layer in self.hidden_layers:
            x = layer(x)
            x = F.relu(x)
        x = x.view(*B, -1)

        if self.shape is None:
            return x
        elif isinstance(self.shape, dict):
            return {k: self.output_heads[k](x) for k in self.output_heads}
        else:
            return self.output_heads['dist'](x)


class Dist(nn.Module):
    def __init__(self, shape, in_dim, out_dim, dist='mse', outscale=0.1, minstd=0.1, maxstd=1.0, unimix_ratio=0.0, bins=255, **kw):
        super().__init__()
        self.shape = shape if isinstance(shape, (tuple, list)) else (shape,)
        self.dist = dist
        self.outscale = outscale
        self.minstd = minstd
        self.maxstd = maxstd
        self.unimix_ratio = unimix_ratio
        self.bins = bins

        out_features = out_dim
        self.output = nn.Linear(in_dim, out_features)

        if 'normal' in self.dist or 'trunc_normal' in self.dist:
            self.std_layer = nn.Linear(in_dim, out_features)

    def forward(self, x):
        out = self.output(x)

        if self.dist == 'mse':
            return torch.distributions.Independent(torch.distributions.Normal(out, 1.0), len(self.shape))

        elif self.dist == 'normal':
            std = self.std_layer(x)
            std = torch.sigmoid(std + 2.0) * (self.maxstd - self.minstd) + self.minstd
            return torch.distributions.Independent(torch.distributions.Normal(torch.tanh(out), std), len(self.shape))

        elif self.dist == 'binary':
            return torch.distributions.Independent(torch.distributions.Bernoulli(logits=out), len(self.shape))
        
        elif self.dist == "onehot":
            return OneHotDist(out, unimix_ratio=self.unimix_ratio)

        elif self.dist == 'twohot':
            return TwoHotDist(out)

        else:
            raise NotImplementedError(f"Distribution '{self.dist}' not implemented")


class TwoHotDist:
    def __init__(
            self,
            logits: Tensor,
            low: int = -20.0,
            high: int = 20.0,
            trans_fwd: Callable[[Tensor], Tensor] = symlog,
            trans_bwd: Callable[[Tensor], Tensor] = symexp,
            device: str = "cuda",
    ):
        
        self.logits = logits
        self.probs = torch.softmax(logits, dim=-1)
        self.bins = torch.linspace(low, high, steps=255, device=device)
        self.width = (self.bins[-1] - self.bins[0]) / 255
        self.trans_fwd = trans_fwd
        self.trans_bwd = trans_bwd
    
    @property
    def mean(self) -> Tensor:
        return self.trans_bwd((self.probs * self.bins).sum(dim=-1, keepdim=True))
    
    def mode(self) -> Tensor:
        return self.trans_bwd((self.probs * self.bins).sum(dim=-1, keepdim=True))
    
    def log_prob(self, x: Tensor) -> Tensor:
        x = self.trans_fwd(x)

        below = (self.bins <= x[..., None]).to(torch.int32).sum(dim=-1) - 1
        above = below + 1

        below = torch.clip(below, 0, len(self.bins) - 1)
        above = torch.clip(above, 0, len(self.bins) - 1)
        equal = below == above

        dist_to_below = torch.where(equal, 1, torch.abs(self.bins[below] - x))
        dist_to_above = torch.where(equal, 1, torch.abs(self.bins[above] - x))
        total = dist_to_below + dist_to_above
        weight_below = dist_to_above / total
        weight_above = dist_to_below / total
        target = (
            F.one_hot(below, num_classes=len(self.bins)) * weight_below[..., None]
            + F.one_hot(above, num_classes=len(self.bins)) * weight_above[..., None]
        ).squeeze(-2)
        log_pred = self.logits - torch.logsumexp(self.logits, dim=-1, keepdim=True)

        return (target * log_pred).sum(dim=-1)


class OneHotDist(torchdist.one_hot_categorical.OneHotCategorical):
    def __init__(self, logits=None, probs=None, unimix_ratio=0.0):
        if logits is not None and unimix_ratio > 0.0:
            probs = F.softmax(logits, dim=-1)
            probs = probs * (1.0 - unimix_ratio) + unimix_ratio / probs.shape[-1]
            logits = torch.log(probs)
            super().__init__(logits=logits, probs=None)
        else:
            super().__init__(logits=logits, probs=probs)

    @property
    def mode(self):
        _mode = F.one_hot(
            torch.argmax(super().logits, axis=-1), super().logits.shape[-1]
        )
        return _mode.detach() + super().logits - super().logits.detach()
    
    def mean(self):
        return super().probs

    def sample(self, sample_shape=(), seed=None):
        sample = super().sample(sample_shape)
        probs = super().probs
        return sample + probs - probs.detach()