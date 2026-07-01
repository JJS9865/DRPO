"""
SPG (Stochastic Policy Gradient) core quantities from critic ensemble.
"""

import torch


def compute_q_bar_ref(critics, s_cal, a_cal):
    """
    Compute q_bar reference from calibration split (call exactly once per run).
    Returns a float used as fixed baseline for all subsequent compute_spg_quantities calls.
    """
    a_leaf = a_cal.detach().requires_grad_(True)
    N = len(critics)
    grads = torch.stack([
        torch.autograd.grad(critics[j](s_cal, a_leaf).sum(), a_leaf,
                            retain_graph=True, create_graph=False)[0]
        for j in range(N)
    ], dim=0)  # [N, B, d]
    mu = grads.mean(dim=0)
    grads_c = grads - mu.unsqueeze(0)
    Sigma_hat = torch.einsum('nbd,nbe->bde', grads_c, grads_c) / (N - 1)
    q = Sigma_hat.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    return q.mean().item()


def compute_spg_quantities(critics, s, a, q_bar_ref, lambda_rel=0.1, eps_q=0.01, jitter=1e-8):
    """
    Compute SPG quantities at (s, a).

    Args:
        critics: list of N CriticMLP
        s, a: [B, d_s], [B, d]
        q_bar_ref: float, fixed baseline from calibration split (see compute_q_bar_ref)
        lambda_rel, eps_q: regularization hyperparams
        jitter: small diagonal for M numerical stability

    Returns dict with: mu, Sigma_hat, q, q_safe, M, M_inv_mu, T, grads
    """
    a_leaf = a.detach().requires_grad_(True)
    N = len(critics)
    d = a.shape[-1]
    device = a.device
    dtype = a.dtype

    grads = torch.stack([
        torch.autograd.grad(critics[j](s, a_leaf).sum(), a_leaf,
                            retain_graph=True, create_graph=False)[0]
        for j in range(N)
    ], dim=0)  # [N, B, d]

    mu = grads.mean(dim=0)  # [B, d]
    grads_c = grads - mu.unsqueeze(0)
    Sigma_hat = torch.einsum('nbd,nbe->bde', grads_c, grads_c) / (N - 1)  # [B, d, d]

    q = Sigma_hat.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # [B]
    q_safe = q + eps_q * q_bar_ref

    eye = torch.eye(d, device=device, dtype=dtype).unsqueeze(0)
    M = Sigma_hat + lambda_rel * q_safe.view(-1, 1, 1) * eye
    M_num = M + jitter * eye

    M_inv_mu = torch.linalg.solve(M_num, mu.unsqueeze(-1)).squeeze(-1)  # [B, d]
    T = (mu * M_inv_mu).sum(dim=-1)  # [B]

    return dict(mu=mu, Sigma_hat=Sigma_hat, q=q, q_safe=q_safe,
                M=M, M_inv_mu=M_inv_mu, T=T, grads=grads)


def calibrate_beta(critics, gt, s_cal, a_cal, q_bar_ref,
                   alpha=0.1, lambda_rel=0.1, eps_q=0.01, N_eff=1):
    """
    Oracle beta calibration using true g* (closed-form ground truth).
    Must be called only on calibration split, then held fixed for test/adaptive evaluation.
    """
    quantities = compute_spg_quantities(critics, s_cal, a_cal, q_bar_ref,
                                        lambda_rel=lambda_rel, eps_q=eps_q)
    mu, M = quantities['mu'], quantities['M']
    g_star = gt.g_star(s_cal, a_cal)
    e = g_star - mu  # [B, d]
    M_inv_e = torch.linalg.solve(M, e.unsqueeze(-1)).squeeze(-1)
    r_m = torch.sqrt(N_eff * (e * M_inv_e).sum(dim=-1).clamp(min=0))  # [B]
    beta = torch.quantile(r_m, 1 - alpha).item()
    return beta, r_m


def calibrate_beta_loo(critics, s_cal, a_cal, alpha=0.1, lambda_rel=0.1, eps_q=0.01,
                       N_eff=1, jitter=1e-8):
    """
    LOO-beta: ensemble self-calibration without true g*.
    Uses leave-one-out residuals to estimate beta.

    Note: q_bar computed internally from calibration split (fixed batch => consistent).
    Note: d=16 with N=10 produces rank-deficient LOO covariance (N-2=8 < d=16) — lambda_rel regularization handles this.
    """
    N = len(critics)
    a_leaf = a_cal.detach().requires_grad_(True)
    device = a_cal.device
    dtype = a_cal.dtype
    d = a_cal.shape[-1]

    grads = torch.stack([
        torch.autograd.grad(critics[j](s_cal, a_leaf).sum(), a_leaf,
                            retain_graph=True, create_graph=False)[0]
        for j in range(N)
    ], dim=0)  # [N, B, d]

    residuals = []
    for j in range(N):
        idx = [k for k in range(N) if k != j]
        g_minus_j = grads[idx]  # [N-1, B, d]
        mu_minus_j = g_minus_j.mean(dim=0)  # [B, d]
        gc = g_minus_j - mu_minus_j.unsqueeze(0)
        # N-1 samples => ddof=1 uses N-2
        denom = max(N - 2, 1)
        Sigma_minus_j = torch.einsum('nbd,nbe->bde', gc, gc) / denom
        q_mj = Sigma_minus_j.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        q_bar_mj = q_mj.mean().item()
        q_safe_mj = q_mj + eps_q * q_bar_mj
        eye = torch.eye(d, device=device, dtype=dtype).unsqueeze(0)
        M_minus_j = Sigma_minus_j + lambda_rel * q_safe_mj.view(-1, 1, 1) * eye
        diff = (grads[j] - mu_minus_j).unsqueeze(-1)
        M_inv_diff = torch.linalg.solve(M_minus_j + jitter * eye, diff).squeeze(-1)
        r_j = torch.sqrt(N_eff * ((grads[j] - mu_minus_j) * M_inv_diff).sum(dim=-1).clamp(min=0))
        residuals.append(r_j)

    residuals = torch.stack(residuals, dim=0)  # [N, B]
    beta_loo = torch.quantile(residuals.flatten(), 1 - alpha).item()
    return beta_loo, residuals
