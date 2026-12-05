"""
Batched SEAC: all agents' networks stored as stacked weight tensors with a leading
agent dimension, so acting and the SEAC update run as a handful of batched matmuls
instead of N (acting) / N^2 (update) separate small forward passes.

The maths is the same as a2c.A2C.update, run for every agent at once:
  * each agent still has its own independent weights (agent i's parameters only
    ever see agent i's slice, so summing the per-agent losses does not mix
    gradients),
  * gradient clipping is per agent,
  * Adam is elementwise, so one Adam over the stacked tensors is identical to N
    separate Adams with the same hyperparameters.

Checkpoints are also written in the original per-agent format (agentX/models.pt),
so A2C.restore / evaluate.py keep working.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from gymnasium.spaces.utils import flatdim

from model import Policy
from storage import RolloutStorage


def _stack(linears):
    """Stack nn.Linear layers (weight [out, in]) into W [N, in, out], b [N, 1, out]."""
    W = torch.stack([l.weight.data.t() for l in linears]).contiguous()
    b = torch.stack([l.bias.data for l in linears]).unsqueeze(1).contiguous()
    return nn.Parameter(W), nn.Parameter(b)


class BatchedPolicy(nn.Module):
    """N independent copies of model.Policy (non-recurrent MLPBase + Categorical)."""

    # parameter name -> (Policy linear attribute path) ; used for init and export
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
        # Build the original per-agent policies so the initialisation is identical
        # to the unbatched code, then stack their weights.
        policies = [Policy(o, a, base_kwargs={"recurrent": False})
                    for o, a in zip(obs_spaces, action_spaces)]
        self.n_agents = len(policies)
        self.obs_spaces, self.action_spaces = list(obs_spaces), list(action_spaces)
        for name, attr in self.LAYERS.items():
            W, b = _stack([policies[i].get_submodule(attr) for i in range(self.n_agents)])
            self.register_parameter(f"{name}_W", W)
            self.register_parameter(f"{name}_b", b)

    def _lin(self, name, x):
        return torch.baddbmm(getattr(self, f"{name}_b"), x, getattr(self, f"{name}_W"))

    def forward(self, x):
        """x: [N, B, obs] -> values [N, B, 1], logits [N, B, A]."""
        h_a = F.relu(self._lin("actor2", F.relu(self._lin("actor1", x))))
        h_c = F.relu(self._lin("critic2", F.relu(self._lin("critic1", x))))
        return self._lin("value", h_c), self._lin("logits", h_a)

    @torch.no_grad()
    def act(self, x, deterministic=False):
        """x: [N, P, obs] -> value [N, P, 1], action [N, P, 1] (long), log_prob [N, P, 1]."""
        value, logits = self(x)
        log_probs = F.log_softmax(logits, dim=-1)
        if deterministic:
            action = logits.argmax(-1, keepdim=True)
        else:
            A = logits.size(-1)
            action = torch.multinomial(log_probs.exp().reshape(-1, A), 1).view(*logits.shape[:-1], 1)
        return value, action, log_probs.gather(-1, action)

    def export_policy(self, i):
        """Return a model.Policy holding agent i's weights (for the per-agent checkpoint format)."""
        policy = Policy(self.obs_spaces[i], self.action_spaces[i], base_kwargs={"recurrent": False})
        for name, attr in self.LAYERS.items():
            lin = policy.get_submodule(attr)
            lin.weight.data.copy_(getattr(self, f"{name}_W")[i].t())
            lin.bias.data.copy_(getattr(self, f"{name}_b")[i, 0])
        return policy


class BatchedRolloutStorage(RolloutStorage):
    """RolloutStorage with an agent dimension: tensors are [steps(+1), N, P, ...].

    compute_returns is inherited unchanged: it is elementwise over every
    dimension after the step dimension.
    """

    def __init__(self, n_agents, obs_size, num_steps, num_processes):
        S, N, P = num_steps, n_agents, num_processes
        self.obs = torch.zeros(S + 1, N, P, obs_size)
        self.rewards = torch.zeros(S, N, P, 1)
        self.value_preds = torch.zeros(S + 1, N, P, 1)
        self.returns = torch.zeros(S + 1, N, P, 1)
        self.action_log_probs = torch.zeros(S, N, P, 1)
        self.actions = torch.zeros(S, N, P, 1, dtype=torch.long)
        self.masks = torch.ones(S + 1, N, P, 1)
        self.bad_masks = torch.ones(S + 1, N, P, 1)
        self.num_steps = num_steps
        self.step = 0

    _fields = ("obs", "rewards", "value_preds", "returns", "action_log_probs",
               "actions", "masks", "bad_masks")

    def to(self, device):
        for f in self._fields:
            setattr(self, f, getattr(self, f).to(device))

    def insert(self, obs, actions, action_log_probs, value_preds, rewards, masks, bad_masks):
        # masks / bad_masks are [P, 1] and broadcast over agents
        self.obs[self.step + 1].copy_(obs)
        self.actions[self.step].copy_(actions)
        self.action_log_probs[self.step].copy_(action_log_probs)
        self.value_preds[self.step].copy_(value_preds)
        self.rewards[self.step].copy_(rewards)
        self.masks[self.step + 1].copy_(masks)
        self.bad_masks[self.step + 1].copy_(bad_masks)
        self.step = (self.step + 1) % self.num_steps

    def after_update(self):
        self.obs[0].copy_(self.obs[-1])
        self.masks[0].copy_(self.masks[-1])
        self.bad_masks[0].copy_(self.bad_masks[-1])


class BatchedSEAC:
    def __init__(
            self,
            obs_spaces,
            action_spaces,
            lr,
            adam_eps,
            recurrent_policy,
            num_steps,
            num_processes,
            device,
    ):
        assert not recurrent_policy, "batched SEAC does not support recurrent policies"
        obs_sizes = {flatdim(o) for o in obs_spaces}
        assert len(obs_sizes) == 1, "batched SEAC needs every agent to have the same obs size"

        self.obs_spaces = list(obs_spaces)
        self.action_spaces = list(action_spaces)
        self.n_agents = len(self.obs_spaces)
        self.device = device

        self.model = BatchedPolicy(self.obs_spaces, self.action_spaces)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr, eps=adam_eps)

        self.storage = BatchedRolloutStorage(self.n_agents, obs_sizes.pop(), num_steps, num_processes)
        self.storage.to(device)

    # ---- checkpoints ---------------------------------------------------------
    def save(self, path):
        """Writes path/batched.pt (full state, incl. optimiser) and the original
        per-agent format path/agent{i}/models.pt for A2C.restore / evaluate.py."""
        os.makedirs(path, exist_ok=True)
        torch.save(
            {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()},
            os.path.join(path, "batched.pt"),
        )
        for i in range(self.n_agents):
            policy = self.model.export_policy(i)
            agent_dir = os.path.join(path, f"agent{i}")
            os.makedirs(agent_dir, exist_ok=True)
            # per-agent optimiser state can't be split back out exactly; a fresh one
            # keeps the file loadable by A2C.restore
            torch.save(
                {"model": policy, "optimizer": optim.Adam(policy.parameters())},
                os.path.join(agent_dir, "models.pt"),
            )

    def restore(self, path):
        checkpoint = torch.load(os.path.join(path, "batched.pt"), map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

    # ---- training ------------------------------------------------------------
    def compute_returns(self, use_gae, gamma, gae_lambda, use_proper_time_limits):
        with torch.no_grad():
            next_value, _ = self.model(self.storage.obs[-1])
        self.storage.compute_returns(next_value, use_gae, gamma, gae_lambda, use_proper_time_limits)

    def update(self, value_loss_coef, entropy_coef, seac_coef, max_grad_norm):
        """One SEAC update for every agent. Returns a dict of per-agent loss
        tensors ([N], detached) - call .item()/.tolist() only when logging."""
        st = self.storage
        S, N, P, D = st.obs[:-1].shape
        M = S * P

        def per_data(t):  # [S, N, P, ...] -> [N, S*P, ...] (same s-major order as A2C)
            return t.transpose(0, 1).reshape(N, M, *t.shape[3:])

        obs = per_data(st.obs[:-1])                       # [N_d, M, D]
        actions = per_data(st.actions)                    # [N_d, M, 1]
        returns = per_data(st.returns[:-1]).squeeze(-1)   # [N_d, M]
        old_logp = per_data(st.action_log_probs).squeeze(-1)

        # every model on every agent's data: [N_m, N_d * M, ...]
        x = obs.reshape(1, N * M, D).expand(N, -1, -1)
        values, logits = self.model(x)
        values = values.view(N, N, M)
        log_probs = F.log_softmax(logits, dim=-1)                       # [N_m, N_d*M, A]
        a = actions.reshape(1, N * M, 1).expand(N, -1, -1)
        logp = log_probs.gather(-1, a).view(N, N, M)                    # [N_m, N_d, M]

        idx = torch.arange(N, device=values.device)
        own_log_probs = log_probs.view(N, N, M, -1)[idx, idx]           # [N, M, A]
        dist_entropy = -(own_log_probs.exp() * own_log_probs).sum(-1).mean(-1)  # [N]

        adv = returns.unsqueeze(0) - values                             # [N_m, N_d, M]

        # own-data A2C loss (diagonal blocks)
        adv_own, logp_own = adv[idx, idx], logp[idx, idx]               # [N, M]
        policy_loss = -(adv_own.detach() * logp_own).mean(-1)
        value_loss = adv_own.pow(2).mean(-1)

        # SEAC loss on the other agents' data (off-diagonal blocks)
        off = ~torch.eye(N, dtype=torch.bool, device=values.device)     # [N_m, N_d]
        importance = (logp.exp() / (old_logp.exp().unsqueeze(0) + 1e-7)).detach()
        seac_value_loss = ((importance * adv.pow(2)).mean(-1) * off).sum(-1)
        seac_policy_loss = ((-importance * logp * adv.detach()).mean(-1) * off).sum(-1)

        loss = (
                policy_loss
                + value_loss_coef * value_loss
                - entropy_coef * dist_entropy
                + seac_coef * seac_policy_loss
                + seac_coef * value_loss_coef * seac_value_loss
        ).sum()

        self.optimizer.zero_grad()
        loss.backward()
        self._clip_grad_norm_per_agent(max_grad_norm)
        self.optimizer.step()

        return {
            "policy_loss": policy_loss.detach(),
            "value_loss": value_loss_coef * value_loss.detach(),
            "dist_entropy": entropy_coef * dist_entropy.detach(),
            "importance_sampling": (importance.mean(-1) * off).sum(-1) / max(N - 1, 1),
            "seac_policy_loss": seac_coef * seac_policy_loss.detach(),
            "seac_value_loss": seac_coef * value_loss_coef * seac_value_loss.detach(),
        }

    @torch.no_grad()
    def _clip_grad_norm_per_agent(self, max_norm):
        """Same as nn.utils.clip_grad_norm_ applied to each agent's parameters separately."""
        grads = [p.grad for p in self.model.parameters()]
        sq = sum(g.pow(2).flatten(1).sum(1) for g in grads)              # [N]
        coef = (max_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(coef.view(-1, *([1] * (g.dim() - 1))))
