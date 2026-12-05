import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from gymnasium.spaces.utils import flatdim

from model import Policy
from storage import RolloutStorage


class BatchedPolicy(nn.Module):
    LAYERS = {
        "actor1": "base.actor.0",
        "actor2": "base.actor.2",
        "critic1": "base.critic.0",
        "critic2": "base.critic.2",
        "value": "base.critic_linear",
        "logits": "dist.linear",
    }

    def __init__(self, obs_spaces, action_spaces):
        super().__init__()
        self.spaces = list(zip(obs_spaces, action_spaces))
        policies = [self._policy(i) for i in range(len(self.spaces))]
        for name, attr in self.LAYERS.items():
            linears = [p.get_submodule(attr) for p in policies]
            W = torch.stack([l.weight.data.t() for l in linears])  # [N, in, out]
            b = torch.stack([l.bias.data for l in linears]).unsqueeze(1)  # [N, 1, out]
            self.register_parameter(f"{name}_W", nn.Parameter(W))
            self.register_parameter(f"{name}_b", nn.Parameter(b))

    def _policy(self, i):
        return Policy(*self.spaces[i], base_kwargs={"recurrent": False})

    def _linear(self, name, x):
        return torch.baddbmm(getattr(self, f"{name}_b"), x, getattr(self, f"{name}_W"))

    def forward(self, x):
        actor = F.relu(self._linear("actor2", F.relu(self._linear("actor1", x))))
        critic = F.relu(self._linear("critic2", F.relu(self._linear("critic1", x))))
        return self._linear("value", critic), self._linear("logits", actor)

    @torch.no_grad()
    def act(self, x, deterministic=False):
        value, logits = self(x)
        log_probs = F.log_softmax(logits, dim=-1)
        if deterministic:
            action = logits.argmax(-1, keepdim=True)
        else:
            action = torch.multinomial(log_probs.exp().flatten(0, -2), 1).view_as(value)
        return value, action, log_probs.gather(-1, action)

    def export_policy(self, i):
        policy = self._policy(i)
        for name, attr in self.LAYERS.items():
            linear = policy.get_submodule(attr)
            linear.weight.data.copy_(getattr(self, f"{name}_W")[i].t())
            linear.bias.data.copy_(getattr(self, f"{name}_b")[i, 0])
        return policy


class BatchedRolloutStorage(RolloutStorage):

    def __init__(self, n_agents, obs_size, num_steps, num_processes):
        S, NP = num_steps, (n_agents, num_processes)
        self.obs = torch.zeros(S + 1, *NP, obs_size)
        self.actions = torch.zeros(S, *NP, 1, dtype=torch.long)
        self.rewards = torch.zeros(S, *NP, 1)
        self.action_log_probs = torch.zeros(S, *NP, 1)
        self.value_preds = torch.zeros(S + 1, *NP, 1)
        self.returns = torch.zeros(S + 1, *NP, 1)
        self.masks = torch.ones(S + 1, *NP, 1)
        self.bad_masks = torch.ones(S + 1, *NP, 1)
        self.num_steps, self.step = num_steps, 0

    def to(self, device):
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v):
                setattr(self, k, v.to(device))

    def insert(self, obs, actions, action_log_probs, value_preds, rewards, masks, bad_masks):
        t = self.step
        self.obs[t + 1] = obs
        self.masks[t + 1] = masks
        self.bad_masks[t + 1] = bad_masks
        self.actions[t] = actions
        self.action_log_probs[t] = action_log_probs
        self.value_preds[t] = value_preds
        self.rewards[t] = rewards
        self.step = (t + 1) % self.num_steps

    def after_update(self):
        for buf in (self.obs, self.masks, self.bad_masks):
            buf[0] = buf[-1]


class BatchedSEAC:
    def __init__(self, obs_spaces, action_spaces, lr, adam_eps, recurrent_policy,
                 num_steps, num_processes, device):
        assert not recurrent_policy, "batched SEAC does not support recurrent policies"
        obs_sizes = {flatdim(o) for o in obs_spaces}
        assert len(obs_sizes) == 1, "batched SEAC needs every agent to have the same obs size"

        self.n_agents = len(obs_spaces)
        self.device = device
        self.model = BatchedPolicy(obs_spaces, action_spaces).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr, eps=adam_eps)
        self.storage = BatchedRolloutStorage(self.n_agents, obs_sizes.pop(), num_steps, num_processes)
        self.storage.to(device)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(
            {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()},
            os.path.join(path, "batched.pt"),
        )
        for i in range(self.n_agents):
            policy = self.model.export_policy(i)
            agent_dir = os.path.join(path, f"agent{i}")
            os.makedirs(agent_dir, exist_ok=True)
            # the optimiser state can't be split per agent; a fresh one keeps A2C.restore happy
            torch.save({"model": policy, "optimizer": optim.Adam(policy.parameters())},
                       os.path.join(agent_dir, "models.pt"))

    def restore(self, path):
        checkpoint = torch.load(os.path.join(path, "batched.pt"), map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

    def compute_returns(self, use_gae, gamma, gae_lambda, use_proper_time_limits):
        with torch.no_grad():
            next_value, _ = self.model(self.storage.obs[-1])
        self.storage.compute_returns(next_value, use_gae, gamma, gae_lambda, use_proper_time_limits)

    def update(self, value_loss_coef, entropy_coef, seac_coef, max_grad_norm):
        st, N = self.storage, self.n_agents

        def flat(t):  # [S, N, P, k] -> [N, S*P, k], same step-major order as A2C
            return t.transpose(0, 1).flatten(1, 2)

        obs, actions = flat(st.obs[:-1]), flat(st.actions)
        returns = flat(st.returns[:-1]).squeeze(-1)  # [N, M]
        old_logp = flat(st.action_log_probs).squeeze(-1)  # [N, M]

        # every agent's model on every agent's data; dims below are [model, data, sample]
        values, logits = self.model(obs.flatten(0, 1).expand(N, -1, -1))
        log_probs = F.log_softmax(logits, -1).unflatten(1, (N, -1))  # [N, N, M, A]
        logp = log_probs.gather(-1, actions.expand(N, -1, -1, -1)).squeeze(-1)  # [N, N, M]
        adv = returns - values.view(N, N, -1)  # [N, N, M]

        # A2C loss on each agent's own data (the diagonal)
        own = torch.arange(N, device=adv.device)
        own_log_probs = log_probs[own, own]
        entropy = -(own_log_probs.exp() * own_log_probs).sum(-1).mean(-1)
        policy_loss = -(adv[own, own].detach() * logp[own, own]).mean(-1)
        value_loss = adv[own, own].pow(2).mean(-1)

        # SEAC: importance-weighted losses on the other agents' data (off the diagonal)
        others = ~torch.eye(N, dtype=torch.bool, device=adv.device)
        iw = (logp.exp() / (old_logp.exp() + 1e-7)).detach()
        seac_value_loss = ((iw * adv.pow(2)).mean(-1) * others).sum(-1)
        seac_policy_loss = ((-iw * logp * adv.detach()).mean(-1) * others).sum(-1)

        losses = {
            "policy_loss": policy_loss,
            "value_loss": value_loss_coef * value_loss,
            "dist_entropy": entropy_coef * entropy,
            "seac_policy_loss": seac_coef * seac_policy_loss,
            "seac_value_loss": seac_coef * value_loss_coef * seac_value_loss,
        }
        total = (losses["policy_loss"] + losses["value_loss"] - losses["dist_entropy"]
                 + losses["seac_policy_loss"] + losses["seac_value_loss"])

        self.optimizer.zero_grad()
        total.sum().backward()  # agents' params are disjoint, so summing doesn't mix gradients
        self._clip_grad_norm_per_agent(max_grad_norm)
        self.optimizer.step()

        losses = {k: v.detach() for k, v in losses.items()}
        losses["importance_sampling"] = (iw.mean(-1) * others).sum(-1) / max(N - 1, 1)
        return losses

    @torch.no_grad()
    def _clip_grad_norm_per_agent(self, max_norm):
        grads = [p.grad for p in self.model.parameters()]
        norm = sum(g.pow(2).flatten(1).sum(1) for g in grads).sqrt()  # [N]
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(scale.view(-1, *[1] * (g.dim() - 1)))
