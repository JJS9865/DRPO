"""
Critic MLP ensemble for Phase A synthetic calibration.
Three regimes: high_capacity_well_covered, misspecified, shared_bias.
"""

import torch
import torch.nn as nn

# Regime config
REGIME_N_STATES = {
    'high_capacity_well_covered': 50000,
    'misspecified': 50000,
    'shared_bias': 3000,
}
REGIME_SIGMA_A = {
    'high_capacity_well_covered': 0.5,
    'misspecified': 0.5,
    'shared_bias': 0.05,
}
REGIME_HIDDEN = {
    'high_capacity_well_covered': 256,
    'misspecified': 16,
    'shared_bias': 256,
}
REGIME_BOOTSTRAP = {
    'high_capacity_well_covered': True,
    'misspecified': True,
    'shared_bias': False,  # shared data => shared bias => collapse
}


class CriticMLP(nn.Module):
    def __init__(self, d, d_s, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s + d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


def generate_dataset(gt, regime, seed):
    """
    Generate (s, a, q_target) for one regime.
    q_target = Q*(s, a) -- no label noise (critics approximate Q* directly).
    """
    n_states = REGIME_N_STATES[regime]
    sigma_a = REGIME_SIGMA_A[regime]
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n_states, gt.d_s, generator=g)
    a_star = gt.a_star(s)
    a = a_star + sigma_a * torch.randn(n_states, gt.d, generator=g)
    q = gt.Q_star(s, a)
    return s, a, q


def train_critic_ensemble(gt, regime, N=10, p_bootstrap=0.8, epochs=200,
                          batch_size=1024, seed=0, verbose=False):
    """
    Train N independent critics for a given regime.

    Returns:
        critics: list of N trained CriticMLP
        train_losses: dict {j: list of per-epoch loss}
    """
    s, a, q = generate_dataset(gt, regime, seed)
    n_states = s.shape[0]
    d, d_s = gt.d, gt.d_s
    hidden = REGIME_HIDDEN[regime]
    use_bootstrap = REGIME_BOOTSTRAP[regime]

    critics = []
    train_losses = {}

    for j in range(N):
        torch.manual_seed(seed * 1000 + j)
        net = CriticMLP(d, d_s, hidden=hidden)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)

        # Bootstrap mask: subsample per critic to introduce diversity
        if use_bootstrap:
            mask = torch.bernoulli(torch.full((n_states,), p_bootstrap)).bool()
            if mask.sum() < 10:
                mask = torch.ones(n_states, dtype=torch.bool)
        else:
            mask = torch.ones(n_states, dtype=torch.bool)

        s_j, a_j, q_j = s[mask], a[mask], q[mask]
        n_j = s_j.shape[0]
        losses = []

        for ep in range(epochs):
            perm = torch.randperm(n_j)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n_j, batch_size):
                idx = perm[start:start + batch_size]
                pred = net(s_j[idx], a_j[idx])
                loss = ((pred - q_j[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                n_batches += 1
            losses.append(ep_loss / n_batches)

        critics.append(net)
        train_losses[j] = losses
        if verbose:
            print(f"  Critic {j}: final train loss = {losses[-1]:.6f}")

    return critics, train_losses


def verify_shared_bias_collapse(critics, gt, n_check=500, seed=99):
    """
    Check that shared_bias regime produces collapse: OOD q <= in-dist q while OOD error >> in-dist error.
    Requires spg_core (imported here to avoid circular at module level).
    """
    from spg_core import compute_q_bar_ref, compute_spg_quantities

    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n_check, gt.d_s, generator=g)
    a_star = gt.a_star(s)
    a_indist = a_star + 0.05 * torch.randn(n_check, gt.d, generator=g)
    a_ood = torch.empty(n_check, gt.d).uniform_(-1, 1)

    q_bar_ref = compute_q_bar_ref(critics, s, a_indist)
    q_indist = compute_spg_quantities(critics, s, a_indist, q_bar_ref)['q']
    q_ood = compute_spg_quantities(critics, s, a_ood, q_bar_ref)['q']

    quant_indist = compute_spg_quantities(critics, s, a_indist, q_bar_ref)
    quant_ood = compute_spg_quantities(critics, s, a_ood, q_bar_ref)
    e_indist = (gt.g_star(s, a_indist) - quant_indist['mu']).norm(dim=-1).mean().item()
    e_ood = (gt.g_star(s, a_ood) - quant_ood['mu']).norm(dim=-1).mean().item()

    print(f"shared_bias collapse check:")
    print(f"  q in-dist:  mean={q_indist.mean():.6f}, std={q_indist.std():.6f}")
    print(f"  q OOD:      mean={q_ood.mean():.6f}, std={q_ood.std():.6f}")
    print(f"  |e| in-dist: {e_indist:.4f},  |e| OOD: {e_ood:.4f}")
    print(f"  Intended: q_ood <= q_indist AND |e|_ood >> |e|_indist")

    return dict(q_indist=q_indist.mean().item(), q_ood=q_ood.mean().item(),
                e_indist=e_indist, e_ood=e_ood)
