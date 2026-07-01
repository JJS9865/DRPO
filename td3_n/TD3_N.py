"""
TD3+N with DRPO actor geometry (Phase C online experiment).

Actor update variants (--actor_update):
  drpo         : Full DRPO geometry — δ̂_rel = gate * sqrt(r²/T) * M⁻¹µ
  norm_matched : Same gate+norm as drpo but µ direction — geometry-controlled comparison (Variant 6)
  mean_iso     : gate * sqrt(r²/T) * µ — algorithmic isotropic comparison (Variant 2)
  td3n         : Standard TD3+N actor loss (-mean_j Q_j(s, π(s)))
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import compute_effective_rank, compute_pairwise_cosine

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))


class CriticNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=1))


class TD3_N(object):
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        # TD3 params
        N=10,
        discount=0.99,
        tau=0.005,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_freq=2,
        # DRPO geometry params
        actor_update="drpo",
        lambda_rel=0.1,
        eps_q=0.01,
        tau_collapse=0.05,
        min_ema_steps=1000,
        rho=0.5,
        eta=0.1,
        jitter=1e-8,
        ema_decay=0.99,
        p_bootstrap=0.8,
    ):
        # Actor
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)

        # N independent critics + their targets
        self.critics = [CriticNet(state_dim, action_dim).to(device) for _ in range(N)]
        self.critic_targets = [copy.deepcopy(c) for c in self.critics]
        self.critic_optimizers = [
            torch.optim.Adam(c.parameters(), lr=3e-4) for c in self.critics
        ]

        self.max_action = max_action
        self.action_dim = action_dim
        self.N = N
        self.discount = discount
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq

        self.actor_update = actor_update
        self.lambda_rel = lambda_rel
        self.eps_q = eps_q
        self.tau_collapse = tau_collapse
        self.min_ema_steps = min_ema_steps
        self.rho = rho
        self.eta = eta
        self.jitter = jitter
        self.ema_decay = ema_decay
        self.p_bootstrap = p_bootstrap

        # DRPO running state
        self.q_bar = 0.0
        self.ema_steps = 0
        self.total_it = 0

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def _compute_actor_delta(self, state):
        """
        Compute the actor displacement delta for the current batch of states.

        Returns
        -------
        a_old   : [batch, d]  detached actor output (no grad through actor params)
        delta   : [batch, d]  displacement to apply (variant-dependent)
        log     : dict        diagnostic scalars for this update step
        """
        d = self.action_dim
        batch_size = state.shape[0]

        # Detach from actor graph; attach grad to action for critic backprop
        a_leaf = self.actor(state).detach().requires_grad_(True)

        # Ensemble gradients ∇_a Q_j(s, a) for each critic
        grads = torch.stack(
            [
                torch.autograd.grad(
                    self.critics[j](state, a_leaf).sum(),
                    a_leaf,
                    retain_graph=True,
                    create_graph=False,
                )[0]
                for j in range(self.N)
            ],
            dim=0,
        )  # [N, batch, d]

        mu = grads.mean(dim=0)  # [batch, d]
        grads_c = grads - mu.unsqueeze(0)
        Sigma_hat = torch.einsum("nbd,nbe->bde", grads_c, grads_c) / (self.N - 1)  # [batch, d, d]

        q = Sigma_hat.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # [batch]

        # EMA validity (use q_bar from previous step, update after)
        self.ema_steps += 1
        q_bar_prev = self.q_bar
        if self.ema_steps < self.min_ema_steps:
            valid_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        else:
            valid_mask = q > self.tau_collapse * q_bar_prev
        self.q_bar = self.ema_decay * self.q_bar + (1 - self.ema_decay) * q.mean().item()

        # Scale-aware metric M and trust-region radius r²
        q_safe = q + self.eps_q * self.q_bar  # for M only, not validity
        eye = torch.eye(d, device=device, dtype=q.dtype).unsqueeze(0)
        M = Sigma_hat + self.lambda_rel * q_safe.view(-1, 1, 1) * eye
        M_num = M + self.jitter * eye
        r_sq = self.eta ** 2 * q_safe  # [batch]

        M_inv_mu = torch.linalg.solve(M_num, mu.unsqueeze(-1)).squeeze(-1)  # [batch, d]
        T = (mu * M_inv_mu).sum(dim=-1)  # [batch]

        # Practical gate: top-ρ percentile of T among valid states
        T_valid = T[valid_mask]
        if T_valid.numel() > 0:
            threshold = torch.quantile(T_valid, self.rho)
            gate = valid_mask & (T > threshold)
        else:
            gate = torch.zeros(batch_size, dtype=torch.bool, device=device)

        scale = (r_sq / T.clamp(min=1e-8)).sqrt()  # [batch]
        gate_f = gate.float().unsqueeze(-1)  # [batch, 1]

        # DRPO delta: direction = M⁻¹µ, magnitude = sqrt(r²/T)
        delta_drpo = gate_f * scale.unsqueeze(-1) * M_inv_mu  # [batch, d]

        if self.actor_update == "drpo":
            delta = delta_drpo

        elif self.actor_update == "norm_matched":
            # Same gate + per-sample Euclidean norm as delta_drpo, but direction = µ
            # Geometry-controlled direction comparison (Variant 6, §4.3)
            drpo_norm = delta_drpo.norm(dim=-1, keepdim=True)  # [batch, 1]
            mu_norm = mu.norm(dim=-1, keepdim=True).clamp(min=1e-10)
            delta = (drpo_norm / mu_norm) * mu  # same norm, µ direction

        elif self.actor_update == "mean_iso":
            # Same gate + DRPO scale, but direction = µ (not geometry-corrected)
            # Algorithmic isotropic comparison (Variant 2, §4.3)
            delta = gate_f * scale.unsqueeze(-1) * mu

        else:
            # td3n: actor delta not used (handled in train())
            delta = torch.zeros_like(mu)

        # Diagnostics
        a_displaced = a_leaf.detach() + delta_drpo
        eigvals_M = torch.linalg.eigvalsh(M)  # [batch, d], ascending
        lambda_min_M = eigvals_M[..., 0]  # [batch]

        log = {
            "q_mean": q.mean().item(),
            "q_bar": self.q_bar,
            "valid_frac": valid_mask.float().mean().item(),
            "gate_frac": gate.float().mean().item(),
            "T_mean_valid": T[valid_mask].mean().item() if valid_mask.any() else 0.0,
            "clipping_rate": (a_displaced.abs() > self.max_action).float().mean().item(),
            "effective_rank": compute_effective_rank(Sigma_hat),
            "pairwise_cosine": compute_pairwise_cosine(grads),
            "jitter_dominance": (self.jitter / (lambda_min_M + self.jitter)).mean().item(),
        }

        return a_leaf.detach(), delta, log

    def train(self, replay_buffer, batch_size=256):
        self.total_it += 1

        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        with torch.no_grad():
            noise = (
                torch.randn_like(action) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)
            next_action = (
                self.actor_target(next_state) + noise
            ).clamp(-self.max_action, self.max_action)

            # Target Q: min over all N critic targets
            Q_next = torch.stack(
                [self.critic_targets[j](next_state, next_action) for j in range(self.N)],
                dim=0,
            )  # [N, batch, 1]
            target_Q = Q_next.min(dim=0).values
            target_Q = reward + not_done * self.discount * target_Q

        # Critic updates with per-sample bootstrap masking
        critic_loss_sum = 0.0
        for j in range(self.N):
            current_Q = self.critics[j](state, action)
            mask = torch.bernoulli(
                torch.full((batch_size,), self.p_bootstrap, device=device)
            ).bool()
            if mask.sum() == 0:
                continue
            loss_j = F.mse_loss(current_Q[mask], target_Q.detach()[mask])
            self.critic_optimizers[j].zero_grad()
            loss_j.backward()
            self.critic_optimizers[j].step()
            critic_loss_sum += loss_j.item()

        log = {"critic_loss": critic_loss_sum / self.N}

        # Delayed actor + target updates
        if self.total_it % self.policy_freq == 0:

            if self.actor_update == "td3n":
                # Standard TD3+N: gradient ascent on mean Q over ensemble
                a_new = self.actor(state)
                Q_vals = torch.stack(
                    [self.critics[j](state, a_new) for j in range(self.N)], dim=0
                )
                actor_loss = -Q_vals.mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                log["actor_loss"] = actor_loss.item()

            else:
                # DRPO-based actor update (Proposition 1 projection loss)
                a_old, delta, drpo_log = self._compute_actor_delta(state)
                log.update(drpo_log)

                a_target = (a_old + delta).clamp(-self.max_action, self.max_action)
                d_proj = a_target - a_old  # [batch, d]; zero where gate is off

                a_new = self.actor(state)
                actor_loss = -(a_new * d_proj.detach()).sum(dim=-1).mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                log["actor_loss"] = actor_loss.item()

            # Soft target network updates
            for j in range(self.N):
                for p, p_t in zip(
                    self.critics[j].parameters(), self.critic_targets[j].parameters()
                ):
                    p_t.data.copy_(self.tau * p.data + (1 - self.tau) * p_t.data)

            for p, p_t in zip(self.actor.parameters(), self.actor_target.parameters()):
                p_t.data.copy_(self.tau * p.data + (1 - self.tau) * p_t.data)

        return log

    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor")
        torch.save(self.actor_optimizer.state_dict(), filename + "_actor_optimizer")
        for j in range(self.N):
            torch.save(self.critics[j].state_dict(), filename + f"_critic{j}")
            torch.save(
                self.critic_optimizers[j].state_dict(), filename + f"_critic{j}_optimizer"
            )

    def load(self, filename):
        self.actor.load_state_dict(torch.load(filename + "_actor"))
        self.actor_optimizer.load_state_dict(torch.load(filename + "_actor_optimizer"))
        self.actor_target = copy.deepcopy(self.actor)
        for j in range(self.N):
            self.critics[j].load_state_dict(torch.load(filename + f"_critic{j}"))
            self.critic_optimizers[j].load_state_dict(
                torch.load(filename + f"_critic{j}_optimizer")
            )
            self.critic_targets[j] = copy.deepcopy(self.critics[j])
