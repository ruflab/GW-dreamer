import torch
import torch.nn as nn

from gw_dreamer.utils.utils import  concat_dict
from gw_dreamer.gru_utils import BlockGRU, GRU



class RSSM(nn.Module):

    def __init__(
            self,
            deter: int = 4096,
            hidden: int = 2048,
            gw_size: int = 50,
            act_size: int = 5,
            gru: str = 'gru',
            norm: str = 'rms',
            act: str = 'relu',
            unimix: float = 0.01,
            outscale: float = 1.0,
            imglayers: int = 2,
            obslayers: int = 1,
            dynlayers: int = 1,
            blocks: int = 8,
            gw_linear: bool = False
        ):
        super(RSSM, self).__init__()

        self.deter = deter
        self.hidden = hidden
        self.gw_size = gw_size
        self.act_size = act_size
        self.norm = norm
        self.act = act
        self.unimix = unimix
        self.outscale = outscale
        self.imglayers = imglayers
        self.obslayers = obslayers
        self.dynlayers = dynlayers
        self.blocks = blocks
        self.gw_linear = gw_linear

        if gru == 'blockgru':
            self.gru = BlockGRU(self.deter, self.gw_size, self.act_size, self.hidden, norm=self.norm, act=self.act)
        elif gru == 'gru':
            self.gru = GRU(self.deter, self.gw_size, self.act_size,  self.hidden)

        self.img_mlp = nn.Sequential(*[
            nn.Linear(self.deter, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.gw_size)
        ])
        if self.gw_linear:
            self.img_mlp = nn.Sequential(*[
                nn.Linear(self.deter, self.gw_size),
                nn.Tanh()
            ])
    
    def initial(self, batch_len, batch_size):
        device = next(self.parameters()).device
        return {
            'deter': torch.zeros(batch_len, batch_size, self.deter).to(device),
            'gw': torch.zeros(batch_len, batch_size, self.gw_size).to(device)
        }

    def reset(self, tensor_tuple, reset):
        result = []
        for value in tensor_tuple:
            result.append(value * (~reset))
        return tuple(result)

    def observe(self, prev_lat, actions, embed, reset):
        # input shape: (T, B, D)
        latents = []
        if isinstance(actions,dict):
            actions = concat_dict(actions)
        # unroll for each timestep, shape: (B, D)
        latent = {k: v[0] for k, v in prev_lat.items()} # Remove T dim carry
        for t in range(actions.shape[0]):
            act_t = actions[t]
            emb_t = embed[t]
            reset_t = reset[t].bool()

            # reset steps needed to be reset
            latent['deter'], latent['gw'], act_t = self.reset((latent['deter'], latent['gw'], act_t), reset_t)
            
            # observation step from GRU
            latent = self._observe_step(latent, act_t, emb_t)
            latents.append(latent)

        latents_hist = {k: torch.stack([o[k] for o in latents], dim=0) for k in latents[0]}
        return latent, latents_hist # shapes: (B, D), (T, B, D)
    
    def _observe_step(self, latent, action, embed):
        # input shape: (B, D)
        deter, _ = self.gru(latent['deter'], latent['gw'], action) #input & output shape (B, D)
        latent = {'deter': deter, 'gw': embed} #shape (B, D)
        return latent
    
    def imagine_step(self, latent, action):
        # input shape: (B, D)
        if isinstance(action, dict):
            action = torch.cat(list(action.values()), dim=-1)

        B = action.shape[0]
        deter = latent['deter'].view(B, latent['deter'].shape[-1])
        gw = latent['gw'].view(B, latent['gw'].shape[-1])
        action = action.view(B, action.shape[-1])

        deter, _  = self.gru(deter, gw, action)

        gw = self.img_mlp(deter)

        latent = {'deter': deter.view(B,latent['deter'].shape[-1]), 'gw': gw.view(B,latent['gw'].shape[-1])}
        return latent

    def outs_to_latent(self, outs):
        return {k: outs[k][-1:] for k in ['deter', 'gw']}