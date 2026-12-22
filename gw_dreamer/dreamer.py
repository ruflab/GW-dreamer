import torch
import copy
import torch.nn.functional as F
import gymnasium as gym
from torch import nn

from gw_dreamer.world_model import  RSSM
from gw_dreamer.utils.MLP import MLP

from shimmer.modules.selection import FixedSharedSelection
from shimmer_ssd.modules.domains.attribute import AttributeDomainModule as SSDAttributeDomainModule


class Agent(nn.Module):
    def __init__(self, gw, domains, obs_space, act_space, config):
        super().__init__()
        self.gw = gw
        self.train_gw = config.train_gw
        if not self.train_gw:
            self.gw.eval()
            self.gw.freeze()
            for param in self.gw.parameters():
                param.requires_grad = False
        for name, mod in self.gw.domain_mods.items():
            for param in mod.parameters():
                param.requires_grad = False
        self.config = config
        self._step = 0
        self.ema_decay = 0.05
        self.loss_scales = config.loss_scales
        self.discount = config.discount

        self.domains = domains
        self.v_domain, self.attr_domain = domains['v'], domains['attr']

        self.register_buffer("ema_low", torch.zeros((), dtype=torch.float32))
        self.register_buffer("ema_high", torch.zeros((), dtype=torch.float32))

        self.obs_space = {
        k: v for k, v in obs_space.items() if not k.startswith('log_')}
        self.act_space = {
            k: v for k, v in act_space.items() if k != 'reset'}

        # World Model
        self.dyn = RSSM(
            deter=config.model.world_model.dynamic.deter,
            hidden=config.model.world_model.dynamic.hidden,
            gru=config.model.world_model.dynamic.gru,
            gw_size=gw.workspace_dim,
            act_size=self.act_space['action'].n if isinstance(self.act_space['action'], gym.spaces.Discrete) else self.act_space['action'].shape[0],
            gw_linear=config.model.world_model.gw_linear
        )
        self.rew = MLP(
            (),
            dist=config.model.world_model.rew.dist,
            inputs=config.model.world_model.rew.inputs,
            in_dim=config.model.world_model.dynamic.deter + gw.workspace_dim,
            out_dim=config.model.world_model.rew.out_dim,
            layers=config.model.world_model.rew.layers,
            units=config.model.world_model.rew.units
        )
        self.cont = MLP(
            (),
            dist=config.model.world_model.cont.dist,
            inputs=config.model.world_model.cont.inputs,
            in_dim=config.model.world_model.dynamic.deter + gw.workspace_dim,
            out_dim=config.model.world_model.cont.out_dim,
            layers=config.model.world_model.cont.layers,
            units=config.model.world_model.cont.units
        )

        # Actor Critic
        shape = {
            k: (*s.shape, s.n) if isinstance(s, gym.spaces.Discrete) else s.shape
            for k, s in self.act_space.items()}
        dist = {
            k: config.actor_dist_disc if isinstance(s, gym.spaces.Discrete) else config.actor_dist_cont
            for k, s in self.act_space.items()}
        self.actor = MLP(
            shape,
            dist=dist,
            inputs=config.model.actor_critic.inputs,
            in_dim=config.model.world_model.dynamic.deter + gw.workspace_dim,
            out_dim=self.act_space['action'].n if isinstance(self.act_space['action'], gym.spaces.Discrete) else self.act_space['action'].shape[0],
            layers=config.model.actor_critic.layers,
            units=config.model.actor_critic.units,
            unimix_ratio = config.model.actor_critic.actor.unimix_ratio
        )
        self.critic = MLP(
            (),
            dist=config.model.actor_critic.critic.dist,
            inputs=config.model.actor_critic.inputs,
            in_dim=config.model.world_model.dynamic.deter + gw.workspace_dim,
            out_dim=config.model.actor_critic.critic.out_dim,
            layers=config.model.actor_critic.layers,
            units=config.model.actor_critic.units
        )

        self.target_critic = copy.deepcopy(self.critic)
        self._updates = 0
        self._target_critic_update = 1
        self._target_critic_fraction = 0.02
        self.selection_module = FixedSharedSelection()

        self.optimizer = self.configure_optimizers()
    

    def _make_optimizer(self, params, lr: float):
        name = getattr(self.config.training, 'optimizer', 'adam').lower()
        if name == 'rmsprop':
            return torch.optim.RMSprop(
                filter(lambda p: p.requires_grad, params),
                lr=lr,
                alpha=0.99,
                eps=1e-8,
                momentum=0.0,
                weight_decay=0.0,
            )
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, params),
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )

    def configure_optimizers(self):

        optimizer_gw = None
        if self.train_gw:
            optimizer_gw = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.gw.parameters()),
                lr=3e-3,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=0.0
            )
            self.schedulers = {
                'gw': torch.optim.lr_scheduler.StepLR(
                    optimizer_gw,
                    step_size=1000,
                    gamma=0.99
                )
            }
        rest_params = []
        rest_params.extend(self.dyn.parameters())
        rest_params.extend(self.rew.parameters())
        rest_params.extend(self.cont.parameters())
        rest_params.extend(self.actor.parameters())
        rest_params.extend(self.critic.parameters())

        optimizer_rest = self._make_optimizer(rest_params, self.config.training.lr)
        return {'gw': optimizer_gw, 'dreamer': optimizer_rest}

    def initial_act(self, batch_len, batch_size):
        device = next(self.parameters()).device
        return torch.zeros(batch_len, batch_size, self.act_space['action'].n if isinstance(self.act_space['action'], gym.spaces.Discrete) else self.act_space['action'].shape[0]).to(device)

    def __call__(self, observation, carry, random=False):
        # input shape: (T,B,D)
        if carry is None:
            carry = (self.dyn.initial(observation['reward'].shape[0], observation['reward'].shape[1]), self.initial_act(observation['reward'].shape[0], observation['reward'].shape[1]))
        
        action, new_lat, carry = self.policy(observation, carry, random)

        return action, carry
            
    def policy(self, obs, carry, random = False):
        # input shape: (T,B,D)
        obs = self.preprocess(obs)
        device = next(self.parameters()).device
        if self.train_gw:
            obs['obs'] = self.encode_obs(obs)
        embed = obs['obs']
        prev_lat, prev_act = carry
        _, new_lat = self.dyn.observe(prev_lat, prev_act, embed, obs['is_first'])
        if random:
            T, B = obs['is_first'].shape[:2]
            act = {}
            for name, space in self.act_space.items():
                if isinstance(space, gym.spaces.Discrete):
                    act[name] = torch.rand(T, B, space.n, device=device)
                else:
                    act[name] = torch.rand(T, B, *space.shape, device=device)
        else:
            dists = self.actor(new_lat)
            act = {name: dist.sample() for name, dist in dists.items()}
        carry = (new_lat, act)
        act = {
            k: torch.argmax(act[k], dim=-1).to(torch.int32)
            if isinstance(s, gym.spaces.Discrete) else act[k] for k, s in self.act_space.items()
        }
        return act, new_lat, carry
    
    def train_step(self, data):
        # input shape: (T, B, D)
        data = self.preprocess(data)
        if self.train_gw:
            data['obs'] = self.encode_obs(data)

        # provide a context to Dreamer from data
        K = 1
        data = data.copy()
        stale_deter = data.pop('deter')[:K]
        data.pop('gw')

        fresh_gw = data['obs'][:K]
        context = {'deter': stale_deter, 'gw': fresh_gw}
        prev_lat = self.dyn.outs_to_latent(context)
        prev_act = {k: data[k][K - 1:K] for k in self.act_space}
        carry = (prev_lat, prev_act)
        data = {k: [tensor[K:] for tensor in v] if isinstance(v, list) else v[K:] for k, v in data.items()}

        with torch.autocast(device_type='cuda', dtype=torch.float16):
            loss, (out, carry, metrics) = self.loss(data, carry)

        self.optimizer['dreamer'].zero_grad()
        loss.backward()
        params = [p for group in self.optimizer['dreamer'].param_groups for p in group['params']]
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=100.0)
        metrics['grad_norm'] = grad_norm
        self.optimizer['dreamer'].step()

        self._update_target_critic()

        return metrics

    def training_gw(self, data):
        metrics = {}
        if isinstance(data[self.attr_domain], list):
            attr = [d.flatten(0, 1) for d in data[self.attr_domain]]
        else:
            attr = self._split_ssd_attr(data[self.attr_domain].flatten(0, 1))
        v = data[self.v_domain].flatten(0, 1)
        raw_data ={frozenset({self.v_domain, self.attr_domain}):{self.v_domain: v, self.attr_domain: attr}}
        enc_attr = self.gw.domain_mods[self.attr_domain].encode(attr)
        enc_v = self.gw.domain_mods[self.v_domain].encode(v)
        gw_data = {frozenset({self.v_domain, self.attr_domain}):{self.attr_domain: enc_attr, self.v_domain: enc_v}}
        mode = "GW_LOSS"

        loss_output = self.gw.loss_mod.step(raw_data, gw_data, mode)
        
        for name, metric in loss_output.all.items():
            metrics[f"{mode}/{name}"] = metric

        total_loss = loss_output.loss
        metrics[f"{mode}/GW_loss"] = total_loss

        unimodal_losses = self.gw.unimodal_losses(raw_data)
        if unimodal_losses is not None:
            for name, metric in unimodal_losses.all.items():
                metrics[f"{mode}/domain_loss/{name}"] = metric

            total_loss += unimodal_losses.loss
                                
        return loss_output.loss, metrics

    def loss(self, data, carry, update=True):
        # input shape: (T, B, D)
        T, B = data['is_first'].shape[:2]
        metrics = {}
        losses = {}
        prev_lat, prev_act = carry

        # ==================== GW LOSS ====================
        # GW
        if self.train_gw:
            self.optimizer['gw'].zero_grad()
            gw_loss, metrics = self.training_gw(data)
            gw_loss.backward()
            self.optimizer['gw'].step()
            self.schedulers['gw'].step()

        # ==================== WORLD MODEL LOSSES ====================
        # Replay rollout
        prev_acts = {
            k: torch.cat([prev_act[k], data[k][:-1]], dim=0)
            for k in self.act_space
        }
        prev_acts = self.onehot_dict(prev_acts)
        embed = data['obs']
        #new_lat: (B,D) post: (T,B,D) deter & gw, new_lat = last latents in post
        new_lat, latent_hist = self.dyn.observe(prev_lat, prev_acts, embed, data['is_first'])

        # World model losses
        features = latent_hist
        # GW latent reconstruction
        gw = self.dyn.img_mlp(latent_hist['deter'])
        # Reward & Cont flag prediction
        reward_pred = self.rew(features)
        cont_pred = self.cont(features)

        losses['recon'] = F.mse_loss(gw, data['obs'])
        losses['reward'] = -reward_pred.log_prob(data['reward']).float()
        losses['cont'] = -cont_pred.log_prob(data['cont']).float()

        # ==================== IMAGINATION ROLLOUT ====================
        imag_start_lat = {k: v.reshape(-1, v.shape[-1]).detach() for k, v in latent_hist.items()} #(T*B, D)
        start_feat = imag_start_lat

        start_rew = data['reward'].reshape(1, -1, *data['reward'].shape[2:]) # (1, T*B, D)
        start_con = data['cont'].reshape(1, -1, *data['cont'].shape[2:]) # (1, T*B, D)

        # Imagination rollout
        imag_lats, imag_acts = self.imagine_rollout(start_feat)

        # ==================== ACTOR-CRITIC LOSSES ====================
        # Annotate
        imag_rew = torch.cat([start_rew, self.rew(imag_lats).mean[1:]], dim=0).detach()
        imag_con = torch.cat([start_con, self.cont(imag_lats).mean[1:]], dim=0).detach()

        imag_acts_detached = {k: v.detach() for k, v in imag_acts.items()}
        # Reconstruct valid one-hot from argmax to guard against numerical artifacts
        for k, v in list(imag_acts_detached.items()):
            space = self.act_space.get(k)
            if isinstance(space, gym.spaces.Discrete):
                idx = v.argmax(dim=-1).clamp(0, space.n - 1)
                imag_acts_detached[k] = F.one_hot(idx, num_classes=space.n).float()
        imag_lats_detached = {k: v.detach() for k,v in imag_lats.items()}

        actor_dist = self.actor(imag_lats_detached)
        critic_dist = self.critic(imag_lats_detached)
        slow_critic_dist = self.target_critic(imag_lats_detached)

        slow_values = slow_critic_dist.mean

        discount = self.discount
        weights = torch.cat([
            torch.ones_like(imag_con[:1]),
            torch.cumprod(discount * imag_con[1:], dim=0)
        ], dim=0).detach()

        # Return — bootstrap and baseline both use the slow/target critic for stability.
        # Using the current critic for bootstrap creates a feedback loop (G_λ and V move
        # together) that keeps advantages persistently positive and prevents convergence.
        lambda_values = self.compute_lambda_values(
            imag_rew, slow_values, imag_con, self.config.return_lambda, discount
        )

        # Actor
        offset, invscale = self.compute_ema(lambda_values)

        advantages = ((lambda_values[:-1] - slow_values[:-1]) / invscale).detach()

        log_probs = sum([dist.log_prob(imag_acts_detached[k])[:-1] for k, dist in actor_dist.items()])
        entropies = sum([dist.entropy()[:-1] for dist in actor_dist.values()])

        actor_loss = weights[:-1].squeeze(-1) * -(
            (
                advantages.squeeze(-1) * log_probs + 
                self.config.actent * entropies
            )
        )

        # Critic
        value_targets = lambda_values.detach()
        critic_logprob = critic_dist.log_prob(value_targets)[:-1]
        slow_reg = self.config.slowreg * critic_dist.log_prob(slow_values.detach())[:-1]
        
        critic_loss = -weights[:-1].squeeze(-1) * (critic_logprob + slow_reg)

        losses['actor'] = actor_loss
        losses['critic'] = critic_loss

        # ==================== COMBINE LOSSES ====================
        # Combine
        scaled_losses = [v.mean() * self.loss_scales[k] for k, v in losses.items()]
        total_loss = sum(scaled_losses)

        new_act = {k: data[k][-1] for k in self.act_space}
        for k, v in losses.items():
            metrics[f'{k}_loss'] = v.mean()
        metrics['entropy/mean'] = entropies.mean()
        metrics['advantages/mean'] = advantages.mean()
        metrics['advantages/min'] = advantages.min()
        metrics['advantages/max'] = advantages.max()
        carry = (new_lat, new_act)

        return total_loss, ({'replay_outs': latent_hist, 'prevacts': prev_acts, 'embed': embed}, carry, metrics)

    def imagine_rollout(self, start_latent):

        def imgstep(latent, act):
            next_latent = self.dyn.imagine_step(latent, act)
            next_latent = {k: v.detach() if k == 'gw' else v for k, v in next_latent.items()}

            act_dist = self.actor(next_latent, bdims=1)
            next_act = {k: dist.sample().detach() for k, dist in act_dist.items()}
            return next_latent, next_act

        start_act_dist = self.actor(start_latent, bdims=1)
        start_act = {k: dist.sample().detach() for k, dist in start_act_dist.items()}

        latent, act = start_latent, start_act
        lat_seq = [start_latent]
        act_seq = [start_act]

        for _ in range(self.config.imag_length):
            latent, act = imgstep(latent, act)
            lat_seq.append(latent)
            act_seq.append(act)

        # Stack across time: shape: (H+1, T*B, D)
        imag_lats = {key: torch.stack([d[key] for d in lat_seq], dim=0) 
                     for key in lat_seq[0].keys()}
        imag_acts = {key: torch.stack([d[key] for d in act_seq], dim=0) 
                     for key in act_seq[0].keys()}

        return imag_lats, imag_acts

    def onehot_dict(self, acts):
        onehot_acts = {}
        for k, act in acts.items():
            space = self.act_space[k]
            if isinstance(space, gym.spaces.Discrete):
                onehot_acts[k] = F.one_hot(act.long(), num_classes=space.n).float()
            else:
                onehot_acts[k] = act.float()
        return onehot_acts
    
    def _split_ssd_attr(self, attr):
        # The Simple Shapes attribute domain expects [one-hot category (3), attributes (8)]
        if isinstance(self.gw.domain_mods[self.attr_domain], SSDAttributeDomainModule):
            return [attr[:, :3], attr[:, 3:]]
        return attr

    def encode_obs(self, data):
        T, B = data['reward'].shape[:2]
        if isinstance(data[self.attr_domain], list):
            attr = [d.flatten(0, 1) for d in data[self.attr_domain]]
        else:
            attr = self._split_ssd_attr(data[self.attr_domain].flatten(0,1))
        v = data[self.v_domain].flatten(0, 1)
        enc_attr = self.gw.domain_mods[self.attr_domain].encode(attr)
        enc_v = self.gw.domain_mods[self.v_domain].encode(v)
        data_uni ={frozenset({self.v_domain, self.attr_domain}):{self.attr_domain: enc_attr, self.v_domain: enc_v}}
        gw_data = self.gw.encode_and_fuse(data_uni, self.selection_module)[frozenset({self.v_domain, self.attr_domain})]
        return gw_data.view(T, B, -1).detach()
    
    def compute_ema(self, x):
        flat_x = torch.flatten(x.detach())
        low = torch.quantile(flat_x, 0.05)
        high = torch.quantile(flat_x, 0.95)
        self.ema_low = (1 - self.ema_decay) * self.ema_low + self.ema_decay * low
        self.ema_high = (1 - self.ema_decay) * self.ema_high + self.ema_decay * high
        invscale = torch.maximum(self.ema_high - self.ema_low, torch.tensor(1.0))

        return self.ema_low.detach(), invscale.detach()
    
    def compute_lambda_values(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        continues: torch.Tensor,
        lambda_: float = 0.95,
        discount: float = 1.0
    ):
        vals = [values[-1]]

        disc = continues[1:] * discount
        interm = rewards[1:] + (1 - lambda_) * disc * values[1:]

        for t in reversed(range(disc.shape[0])):
            vals.append(interm[t] + disc[t] * lambda_ * vals[-1])
        
        ret = torch.stack(list(reversed(vals)), dim=0)
        return ret

    def _update_target_critic(self):
        if self._updates % self._target_critic_update == 0:
            mix = self._target_critic_fraction
            for s, d in zip(self.critic.parameters(), self.target_critic.parameters()):
                d.data = mix * s.data + (1 - mix) * d.data
        self._updates += 1

    def preprocess(self, obs):
        result = {}
        for key, value in obs.items():
            result[key] = value
        result['cont'] = 1.0 - result['is_terminal'].float()
        return result
