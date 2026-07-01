"""
Synthetic actor for adaptive-policy test points (Phase A §6).
Simulates the DRPO actor update loop on a frozen critic ensemble.
"""

import torch
import torch.nn as nn

from spg_core import compute_q_bar_ref, compute_spg_quantities

USE_ACTION_CLIPPING = False  # Phase A global setting


class SimpleSyntheticActor(nn.Module):
    def __init__(self, d, d_s, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d), nn.Tanh(),
        )

    def forward(self, s):
        return self.net(s)


def train_synthetic_actor(critics, gt, d, d_s, n_steps=2000, batch_size=256,
                           eta=0.1, rho=0.5, lambda_rel=0.1, eps_q=0.01,
                           tau_collapse=0.05, min_ema_steps=200, lr=1e-3,
                           seed=0, collect_last=500, verbose=False):
    """
    Run the DRPO actor update loop using a frozen critic ensemble.
    Returns (actor, s_adaptive, a_adaptive) for adaptive-policy evaluation.

    Note: q_bar here is the online EMA (algorithm internals), NOT q_bar_ref (fixed calibration).
    """
    torch.manual_seed(seed)
    actor = SimpleSyntheticActor(d, d_s)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)

    q_bar = None
    ema_steps = 0
    collected_states = []
    collected_actions = []

    for step in range(n_steps):
        s = torch.randn(batch_size, d_s)
        a_leaf = actor(s).detach().requires_grad_(True)

        # q_bar_ref for this step: use EMA from previous step (warm-up: compute from batch)
        if q_bar is None:
            q_bar_ref_step = compute_q_bar_ref(critics, s, a_leaf.detach())
        else:
            q_bar_ref_step = q_bar

        quantities = compute_spg_quantities(critics, s, a_leaf, q_bar_ref_step,
                                            lambda_rel=lambda_rel, eps_q=eps_q)
        q = quantities['q']

        ema_steps += 1
        q_bar_prev = q_bar if q_bar is not None else q.mean().item()
        valid_mask = (
            torch.zeros_like(q, dtype=torch.bool)
            if ema_steps < min_ema_steps
            else (q > tau_collapse * q_bar_prev)
        )
        # EMA update after validity check
        if q_bar is None:
            q_bar = q.mean().item()
        else:
            q_bar = 0.99 * q_bar + 0.01 * q.mean().item()

        T = quantities['T']
        T_valid = T[valid_mask]
        if T_valid.numel() > 0:
            threshold = torch.quantile(T_valid, rho)
            gate = valid_mask & (T > threshold)
        else:
            gate = torch.zeros_like(valid_mask)

        r_sq = eta ** 2 * quantities['q_safe']
        scale = (r_sq / T.clamp(min=1e-8)).sqrt()
        delta = gate.float().unsqueeze(-1) * scale.unsqueeze(-1) * quantities['M_inv_mu']

        if USE_ACTION_CLIPPING:
            a_target = (a_leaf.detach() + delta).clamp(-1, 1)
        else:
            a_target = a_leaf.detach() + delta
        d_proj = a_target - a_leaf.detach()

        a_new = actor(s)
        loss = -(a_new * d_proj.detach()).sum(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step >= n_steps - collect_last:
            collected_states.append(s.detach())
            collected_actions.append(actor(s).detach())

        if verbose and step % 500 == 0:
            gate_frac = gate.float().mean().item()
            print(f"  step {step}/{n_steps}: gate_frac={gate_frac:.3f}, q_bar={q_bar:.4f}, loss={loss.item():.4f}")

    s_adaptive = torch.cat(collected_states, dim=0)
    a_adaptive = torch.cat(collected_actions, dim=0)
    return actor, s_adaptive, a_adaptive
