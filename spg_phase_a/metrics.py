"""
Phase A metrics: alignment, coverage, gating, T-score ablation, crosstab.
"""

import numpy as np
import torch
from scipy import stats as scipy_stats

from spg_core import compute_spg_quantities


USE_ACTION_CLIPPING = False  # Phase A global setting (see spec §0.1)
ETA_SWEEP = [0.03, 0.1, 0.3]


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def bootstrap_ci(values, n_boot=2000, ci=0.95, seed=0):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    values = np.asarray(values, dtype=float)
    n = len(values)
    rng = np.random.default_rng(seed)
    boot_means = np.array([values[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo = np.percentile(boot_means, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_means, (1 + ci) / 2 * 100)
    return float(values.mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------
# H1a Alignment
# ---------------------------------------------------------------------------

def alignment_metrics(critics, gt, s, a, k, q_bar_ref, lambda_rel=0.1, eps_q=0.01):
    """
    Measure how well top-k eigenvectors of Sigma_hat explain the true gradient error e.

    R_k(s) = ||P_topk e||^2 / ||e||^2
    R_k_normalized = R_k / (k/d)   -- go criterion: > 1 (better than random)

    Returns dict with per-state tensors and batch-aggregated scalars.
    """
    quantities = compute_spg_quantities(critics, s, a, q_bar_ref,
                                        lambda_rel=lambda_rel, eps_q=eps_q)
    mu, Sigma_hat = quantities['mu'], quantities['Sigma_hat']
    g_star = gt.g_star(s, a)
    e = g_star - mu  # [B, d]
    d = e.shape[-1]

    eigvals, eigvecs = torch.linalg.eigh(Sigma_hat)  # ascending; eigvals[..., -1] = largest
    U_k = eigvecs[..., -k:]  # [B, d, k] top-k eigenvectors

    e_col = e.unsqueeze(-1)
    proj = U_k.transpose(-1, -2) @ e_col  # [B, k, 1]
    proj_norm_sq = (proj ** 2).sum(dim=(-1, -2))  # [B]
    e_norm_sq = (e ** 2).sum(dim=-1).clamp(min=1e-10)
    R_k = proj_norm_sq / e_norm_sq  # [B]

    expected_random = k / d
    R_k_normalized = R_k / expected_random  # [B]

    # Null-space error
    if k < d:
        U_null = eigvecs[..., :-k]
        null_proj = U_null.transpose(-1, -2) @ e_col
        null_error = (null_proj ** 2).sum(dim=(-1, -2))
    else:
        null_error = torch.zeros(e.shape[0], device=e.device)
    null_error_fraction = null_error / e_norm_sq

    # Per-state rank correlation: (u_k^T e)^2 vs eigenvalue
    proj_all = (eigvecs.transpose(-1, -2) @ e_col).squeeze(-1) ** 2  # [B, d]

    # Bootstrap CI on R_k_normalized
    mean_rkn, lo_rkn, hi_rkn = bootstrap_ci(R_k_normalized)

    return dict(
        R_k=R_k, R_k_normalized=R_k_normalized,
        R_k_mean=mean_rkn, R_k_ci=(lo_rkn, hi_rkn),
        null_error=null_error, null_error_fraction=null_error_fraction,
        e=e, eigvals=eigvals, eigvecs=eigvecs, proj_all=proj_all,
        q=quantities['q'],
    )


# ---------------------------------------------------------------------------
# A1 Coverage
# ---------------------------------------------------------------------------

def coverage_test(critics, gt, s_test, a_test, beta, q_bar_ref,
                  lambda_rel=0.1, eps_q=0.01, N_eff=1):
    """
    Fraction of states where true uncertainty r_m(s) <= beta.
    r_m(s) = sqrt(N_eff * e^T M^{-1} e), e = g* - mu.
    """
    quantities = compute_spg_quantities(critics, s_test, a_test, q_bar_ref,
                                        lambda_rel=lambda_rel, eps_q=eps_q)
    mu, M = quantities['mu'], quantities['M']
    g_star = gt.g_star(s_test, a_test)
    e = g_star - mu
    M_inv_e = torch.linalg.solve(M, e.unsqueeze(-1)).squeeze(-1)
    r_m = torch.sqrt(N_eff * (e * M_inv_e).sum(dim=-1).clamp(min=0))
    covered = (r_m <= beta)
    coverage_rate = covered.float().mean().item()
    return coverage_rate, r_m


# ---------------------------------------------------------------------------
# H2 Gating
# ---------------------------------------------------------------------------

def make_matched_random_gate(T, n_accept, seed=0):
    """Random gate with same acceptance count as a specific gate."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(T), generator=g)
    mask = torch.zeros_like(T, dtype=torch.bool)
    n_accept = int(n_accept)
    if n_accept > 0:
        mask[perm[:n_accept]] = True
    return mask


def compute_all_gates(quantities_test, beta_oracle, beta_loo, T_valid_for_quantile,
                      rho=0.5, N_eff=1, seed=0):
    """
    Five gates: no_gate, oracle_beta, loo_beta, percentile, low_T.
    Plus matched random baselines for oracle_beta, loo_beta, percentile.
    """
    T = quantities_test['T']
    gates = {}
    gates['no_gate'] = torch.ones_like(T, dtype=torch.bool)
    gates['oracle_beta'] = (N_eff * T > beta_oracle ** 2)
    gates['loo_beta'] = (N_eff * T > beta_loo ** 2)

    if T_valid_for_quantile.numel() > 0:
        threshold = torch.quantile(T_valid_for_quantile, rho)
        gates['percentile'] = (T > threshold)
    else:
        gates['percentile'] = torch.zeros_like(T, dtype=torch.bool)

    low_T_threshold = torch.quantile(T, 1 - rho)
    gates['low_T'] = (T < low_T_threshold)

    for name in ['oracle_beta', 'loo_beta', 'percentile']:
        n_accept = gates[name].sum().item()
        gates[f'random_matched_{name}'] = make_matched_random_gate(T, n_accept, seed=seed)

    return gates


def evaluate_gate_improvement(gt, s, a, quantities, gate_mask, eta=0.1):
    """
    Measure actual and linear improvement for states passing gate_mask.
    delta = sqrt(r^2 / T) * M^{-1} mu (scale * direction).
    USE_ACTION_CLIPPING=False: unconstrained a + delta.
    """
    mu, M, T = quantities['mu'], quantities['M'], quantities['T']
    q_safe = quantities['q_safe']
    r_sq = eta ** 2 * q_safe
    scale = (r_sq / T.clamp(min=1e-8)).sqrt()
    M_inv_mu = quantities['M_inv_mu']
    delta = scale.unsqueeze(-1) * M_inv_mu  # [B, d]

    g_star = gt.g_star(s, a)
    linear_improve = (g_star * delta).sum(dim=-1)

    a_new = a + delta  # USE_ACTION_CLIPPING=False
    Q_old = gt.Q_star(s, a)
    Q_new = gt.Q_star(s, a_new)
    actual_improve = Q_new - Q_old

    if gate_mask.sum() > 0:
        masked_linear = linear_improve[gate_mask]
        masked_actual = actual_improve[gate_mask]
        pos_rate = (masked_actual > 0).float().mean().item()
        lin_pos_actual_neg = ((masked_linear > 0) & (masked_actual < 0)).float().mean().item()
    else:
        masked_linear = torch.tensor([])
        masked_actual = torch.tensor([])
        pos_rate = float('nan')
        lin_pos_actual_neg = float('nan')

    return dict(
        linear=masked_linear,
        actual=masked_actual,
        pos_rate=pos_rate,
        n_accepted=gate_mask.sum().item(),
        lin_pos_actual_neg_rate=lin_pos_actual_neg,
    )


def eta_sensitivity_sweep(gt, s, a, quantities, gate_mask):
    """Sweep eta in ETA_SWEEP and record pos_rate and lin_pos_actual_neg_rate."""
    return {eta: evaluate_gate_improvement(gt, s, a, quantities, gate_mask, eta=eta)
            for eta in ETA_SWEEP}


# ---------------------------------------------------------------------------
# 5.4 LOO-β validation
# ---------------------------------------------------------------------------

def validate_loo_beta(beta_oracle_list, beta_loo_list):
    corr, _ = scipy_stats.pearsonr(beta_oracle_list, beta_loo_list)
    bias = float(np.mean(np.array(beta_loo_list) - np.array(beta_oracle_list)))
    return dict(correlation=float(corr), bias=bias)


# ---------------------------------------------------------------------------
# 5.5 T-score ablation
# ---------------------------------------------------------------------------

def t_score_ablation(quantities):
    mu, M, T_combined = quantities['mu'], quantities['M'], quantities['T']
    M_trace = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    T_inv_uncertainty = 1.0 / M_trace.clamp(min=1e-8)
    T_raw_signal = (mu ** 2).sum(dim=-1)
    return dict(combined=T_combined, inv_uncertainty=T_inv_uncertainty,
                raw_signal=T_raw_signal)


def state_overlap_rate(gate_a, gate_b):
    intersection = (gate_a & gate_b).sum().item()
    union = (gate_a | gate_b).sum().item()
    return intersection / max(union, 1)


# ---------------------------------------------------------------------------
# 5.6 Collapse × Alignment crosstab
# ---------------------------------------------------------------------------

def collapse_alignment_crosstab(q_values, R_k_normalized, tau_collapse, q_bar):
    is_collapsed = q_values < tau_collapse * q_bar
    is_low_alignment = R_k_normalized < 1.0
    return {
        'collapsed_low_align': (is_collapsed & is_low_alignment).float().mean().item(),
        'collapsed_high_align': (is_collapsed & ~is_low_alignment).float().mean().item(),
        'not_collapsed_low_align': (~is_collapsed & is_low_alignment).float().mean().item(),
        'not_collapsed_high_align': (~is_collapsed & ~is_low_alignment).float().mean().item(),
    }


# ---------------------------------------------------------------------------
# 5.7 Scale invariance
# ---------------------------------------------------------------------------

def scale_invariance_test(critics_per_scale, gt, s, a, scale_factors=None):
    """
    Each entry in critics_per_scale[scale] is a critic ensemble trained on scale*Q*.
    q_bar_ref is computed per scale (different gradient magnitudes => different q scale).
    """
    from spg_core import compute_q_bar_ref
    if scale_factors is None:
        scale_factors = [0.1, 1.0, 10.0]
    results = {}
    for scale in scale_factors:
        c = critics_per_scale[scale]
        qbr = compute_q_bar_ref(c, s, a)
        quantities = compute_spg_quantities(c, s, a, qbr)
        direction = quantities['M_inv_mu']
        norms = direction.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        results[scale] = direction / norms
    base_dir = results[scale_factors[0]]
    for scale in scale_factors[1:]:
        cos_sim = (base_dir * results[scale]).sum(dim=-1)
        results[f'cos_sim_vs_base_{scale}'] = cos_sim
    return results


# ---------------------------------------------------------------------------
# 5.8 Random rotation control
# ---------------------------------------------------------------------------

def random_rotation_control(quantities, d, seed=0):
    """
    Rotate M only (not mu) and recompute T. T_rot should differ from T if M structure is informative.
    """
    g = torch.Generator().manual_seed(seed)
    R, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    M_rot = R @ quantities['M'] @ R.transpose(-1, -2)
    mu = quantities['mu']
    device, dtype = mu.device, mu.dtype
    eye = torch.eye(d, device=device, dtype=dtype).unsqueeze(0)
    M_inv_mu_rot = torch.linalg.solve(M_rot + 1e-8 * eye, mu.unsqueeze(-1)).squeeze(-1)
    T_rot = (mu * M_inv_mu_rot).sum(dim=-1)
    return T_rot


# ---------------------------------------------------------------------------
# Go / No-Go
# ---------------------------------------------------------------------------

def auto_go_no_go(aggregated_results, alpha=0.1, coverage_tolerance=0.05):
    checks = {}

    for regime in ['high_capacity_well_covered', 'misspecified']:
        for d in [4, 8, 16]:
            r = aggregated_results.get(regime, {}).get(d, {}).get('alignment', {}).get('in_dist')
            if r is None:
                continue
            checks[f'H1a_{regime}_d{d}'] = r['R_k_ci'][0] > 1.0

    target_cov = 1 - alpha
    for regime in ['high_capacity_well_covered', 'misspecified']:
        for d in [4, 8, 16]:
            cov = aggregated_results.get(regime, {}).get(d, {}).get('coverage', {}).get('marginal', {}).get('in_dist')
            if cov is None:
                continue
            checks[f'A1_{regime}_d{d}'] = cov >= target_cov - coverage_tolerance

    for d in [4, 8, 16]:
        cov = aggregated_results.get('shared_bias', {}).get(d, {}).get('coverage', {}).get('marginal', {}).get('in_dist')
        if cov is None:
            continue
        checks[f'A1_shared_bias_d{d}_FAILURE_EXPECTED'] = cov >= target_cov - coverage_tolerance

    for regime in ['high_capacity_well_covered', 'misspecified']:
        for d in [4, 8, 16]:
            g = aggregated_results.get(regime, {}).get(d, {}).get('gating')
            n_test = aggregated_results.get(regime, {}).get(d, {}).get('n_test', 1)
            if g is None:
                continue
            checks[f'H2_oracle_{regime}_d{d}'] = (
                g['oracle_beta']['pos_rate'] > g['random_matched_oracle_beta']['pos_rate']
            )
            pct_accepted = g['percentile']['n_accepted'] / n_test
            checks[f'H2_percentile_{regime}_d{d}'] = (
                pct_accepted >= 0.2 and
                g['percentile']['pos_rate'] > g['random_matched_percentile']['pos_rate']
            )

    overall_go = all(v for k, v in checks.items() if 'FAILURE_EXPECTED' not in k)
    return checks, overall_go


def summarize_go_no_go(checks):
    core_keys = [
        k for k in checks
        if ('H1a_' in k or 'A1_' in k or 'H2_' in k)
        and 'd16' not in k
        and 'FAILURE_EXPECTED' not in k
    ]
    diagnostic_keys = [k for k in checks if k not in core_keys]
    core_go = all(checks[k] for k in core_keys)
    diag_rate = (sum(checks[k] for k in diagnostic_keys) / max(len(diagnostic_keys), 1))

    print("\n=== Core GO Checks ===")
    for k in sorted(core_keys):
        print(f"  {'PASS' if checks[k] else 'FAIL'}  {k}")
    print(f"\nCore GO: {'GO' if core_go else 'NO-GO'}")

    print("\n=== Diagnostic Checks ===")
    for k in sorted(diagnostic_keys):
        print(f"  {'PASS' if checks[k] else 'FAIL'}  {k}")
    print(f"Diagnostic pass rate: {diag_rate:.1%}")

    return dict(core_go=core_go, diagnostic_pass_rate=diag_rate,
                core_keys=core_keys, diagnostic_keys=diagnostic_keys)
