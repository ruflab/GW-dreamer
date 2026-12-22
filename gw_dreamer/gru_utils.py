import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

class BlockLinear(nn.Module):
    def __init__(self, in_dim, out_dim, groups, bias=True, act='none', norm='none', block_norm=False):
        super().__init__()
        assert in_dim % groups == 0 and out_dim % groups == 0
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.groups = groups
        self.group_in = in_dim // groups
        self.group_out = out_dim // groups
        self.block_norm = block_norm

        self.weight = nn.Parameter(torch.randn(groups, self.group_in, self.group_out))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None

        if block_norm and norm != 'none':
            self.norms = nn.ModuleList([
                nn.LayerNorm(self.group_out) for _ in range(groups)
            ])
        elif norm != 'none':
            self.norms = nn.RMSNorm(out_dim)
        else:
            self.norms = None

        self.activation = {
            'none': lambda x: x,
            'relu': F.relu,
            'tanh': torch.tanh,
            'sigmoid': torch.sigmoid,
        }[act]

    def forward(self, x):
        # x: [B, D]
        B = x.shape[0]
        x = x.view(B, self.groups, self.group_in)  # [T, B, G, D/G]
        out = torch.einsum('...gi,gio->...go', x, self.weight)  # [B, G, out/G]

        if self.block_norm and self.norms:
            out = torch.stack([
                self.norms[i](out[:, :, i])
                for i in range(self.groups)
            ], dim=2)
        elif self.norms:
            out = self.norms(out.contiguous().view(B, self.out_dim)).contiguous().view(B, self.groups, self.group_out)

        out = self.activation(out)
        out = out.contiguous().view(B, self.out_dim)

        if self.bias is not None:
            out = out + self.bias

        return out


class BlockGRU(nn.Module):
    def __init__(self, deter_dim, stoch_dim, action_dim, hidden_dim, blocks=8, dynlayers=1,
                 norm='none', act='none', block_norm=False):
        super().__init__()
        self.deter_dim = deter_dim
        self.hidden_dim = hidden_dim
        self.blocks = blocks

        self.dynin0 = nn.Linear(deter_dim, hidden_dim)
        self.dynin1 = nn.Linear(stoch_dim, hidden_dim)
        self.dynin2 = nn.Linear(action_dim, hidden_dim)

        self.block_layers = nn.ModuleList([
            BlockLinear(deter_dim + 3 * hidden_dim * blocks, deter_dim, blocks,
                        act=act, norm=norm, block_norm=block_norm)
            for _ in range(dynlayers)
        ])

        self.dyncore = BlockLinear(deter_dim, 3 * deter_dim, blocks,
                                   act='none', norm='none', block_norm=False)
        
        self.flat2group = lambda x: einops.rearrange(x, '... (g h) -> ... g h', g=blocks)
        self.group2flat = lambda x: einops.rearrange(x, '... g h -> ... (g h)', g=blocks)

    def forward(self, deter, stoch, action):
        # Input shape: [B, D]
        action = (action / torch.clamp(action.abs(), min=1.0).detach())

        x0 = self.dynin0(deter)
        x1 = self.dynin1(stoch)
        x2 = self.dynin2(action)

        x = torch.cat([x0, x1, x2], dim=-1)  # [B, 3*H]
        x = einops.repeat(x, '... h -> ... g h', g=self.blocks) # [B, G, 3*H]
        deter_grouped = self.flat2group(deter) # [B, G, D//G]
        x = torch.cat([deter_grouped, x], dim=-1) # [B, G, D//G + 3*H]
        x = self.group2flat(x)

        for layer in self.block_layers:
            x = layer(x) # [B, H]

        x_core = self.dyncore(x) # [B, 3*H]
        x_grouped = self.flat2group(x_core) # [B, G, 3*H // G]
        gates = torch.chunk(x_grouped, 3, dim=-1) # 3*[B, G, H // G]
        reset, cand, update = [self.group2flat(g) for g in gates] # 3*[B, H]
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)
        deter_new = update * cand + (1 - update) * deter
        out = deter_new
        return deter_new, out # [B, H]


class GRU(nn.Module):
    def __init__(self, deter_dim, stoch_dim, action_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.deter_dim = deter_dim
        self.gw_dim = stoch_dim
        self.act_dim = action_dim
        self.hidden_dim = hidden_dim

        input_size = 2*hidden_dim

        self.gru = nn.GRU(input_size, deter_dim, num_layers, batch_first=False)

        self.dynin0 = nn.Linear(stoch_dim, hidden_dim)
        self.dynin1 = nn.Linear(action_dim, hidden_dim)

    def forward(self, deter, stoch, action):

        action = (action / torch.clamp(action.abs(), min=1.0).detach())

        x0 = self.dynin0(stoch)
        x1 = self.dynin1(action)
        x = torch.cat([x0.unsqueeze(0), x1.unsqueeze(0)], dim=-1)
        
        out, h_n = self.gru(x, deter.unsqueeze(0))

        return out[0], h_n[0]
