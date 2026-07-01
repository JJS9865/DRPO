# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project on **Directional Robust Policy Optimization (DRPO)** — a novel actor-critic RL algorithm that uses Q-ensemble action-gradient covariance as a directional uncertainty metric for robust actor updates. The core idea: existing methods address Q-estimation uncertainty at the value-target level (scalar pessimism), but actor updates still use isotropic metrics. DRPO formalizes a robust optimization problem in action space using the gradient covariance ellipsoid $M = \hat\Sigma + \lambda_\text{rel} q_\text{safe} I$ as both the uncertainty set and trust region.

The repository currently contains only research design documents. **No code has been written yet.** Phase A implementation is the immediate next step.

## Research Documents

- `DRPO_v2.md` — Authoritative research proposal (v2 supersedes v1). Covers theory, algorithm, ablation design, go/no-go criteria, and experiment plan.
- `DRPO_Phase_A_Implementation.md` — Detailed implementation spec for Phase A (synthetic calibration). **This spec takes precedence over the research proposal for implementation details.**
- `DRPO_Phase_A_Implementation_Additional_Notes.md` — Addendum to the Phase A spec (minibatch training, OOD split additions, device handling, go/no-go two-tier split). Apply these in conjunction with the main spec.

## Phase A: What to Build

Phase A is a **pure synthetic numerical experiment** — no RL environments, gym, or MuJoCo required. Dependencies: PyTorch, NumPy, SciPy.

### Planned file structure (`spg_phase_a/`)

```
ground_truth.py       # BanditGroundTruth, closed-form Q*, g*, sanity check
critics.py             # CriticMLP, generate_dataset, train_critic_ensemble (minibatch)
spg_core.py            # compute_q_bar_ref, compute_spg_quantities, calibrate_beta, calibrate_beta_loo
metrics.py             # alignment_metrics, coverage_test, gating evaluation, T-score ablation, crosstab
synthetic_actor.py     # SimpleSyntheticActor, train_synthetic_actor
run_pilot.py           # §7.1 pilot execution
run_confirmatory.py    # §7.2 confirmatory execution
analyze_results.py     # aggregation, bootstrap CI, go/no-go, plots
results/pilot/
results/confirmatory/
```

### Mandated implementation order

1. `ground_truth.py` + `test_g_star_matches_autograd()` — **must pass before proceeding**
2. `critics.py` skeleton, train one ensemble at d=8 regime `high_capacity_well_covered`
3. `spg_core.py` (`compute_q_bar_ref`, `compute_spg_quantities`)
4. `metrics.py` alignment + coverage functions
5. `calibrate_beta` + `calibrate_beta_loo`
6. Gate comparison logic + `evaluate_gate_improvement`
7. `synthetic_actor.py`
8. **Smoke test** (d=4, `high_capacity_well_covered`, N=10, seed=0) — must pass all checks listed in Additional Notes §7 before running pilot
9. Pilot (d=8, 2 seeds) → report results → confirm k/η/τ_collapse
10. Confirmatory full matrix

## Core Algorithm (DRPO)

The central quantity computed from a critic ensemble:

```python
# grads: [N, batch, d] — autograd of each Q_j w.r.t. action
mu = grads.mean(dim=0)                                      # mean gradient
Sigma_hat = einsum('nbd,nbe->bde', grads-mu, grads-mu) / (N-1)
q = Sigma_hat.diagonal(dim1=-2, dim2=-1).mean(dim=-1)       # scalar uncertainty
M = Sigma_hat + lambda_rel * q_safe.view(-1,1,1) * eye      # metric (PD by construction)
M_inv_mu = solve(M + jitter*eye, mu.unsqueeze(-1)).squeeze(-1)
T = (mu * M_inv_mu).sum(dim=-1)                             # signal-to-disagreement score
```

EMA validity (near-collapse detection): `valid_mask = (q > tau_collapse * q_bar_prev)`, updated *after* the check. `q_safe = q + eps_q * q_bar` is used only in M, not in validity.

Practical gate (default): top-ρ percentile of T among valid states.

Actor target: `a_target = a_old + sqrt(r²/T) * M_inv_mu` (gated), actor loss = `-(a_new * d_proj.detach()).sum(-1).mean()`.

## Critical Implementation Rules

**`q_bar_ref` must be fixed**: Compute once from the calibration split with `compute_q_bar_ref`; pass the same scalar to every subsequent `compute_spg_quantities` call (test, OOD, adaptive). The EMA `q_bar` inside `train_synthetic_actor` is a separate quantity for the online algorithm simulation.

**Regime naming**: Use `'high_capacity_well_covered'`, `'misspecified'`, `'shared_bias'` — never `'well_specified'`.

**`USE_ACTION_CLIPPING = False`** globally in Phase A (Theorems 1/2 assume unconstrained setting).

**Random rotation control** (§5.8): rotate only M, keep µ fixed. If µ is also rotated, T is preserved and the control is meaningless.

**Gate random baselines**: each gate (oracle, LOO, percentile) must be compared to its own matched-count random baseline (`random_matched_*`). Do not reuse a single random gate across gates with different acceptance counts.

**A1 coverage vs. H2 gating**: these are separate checks. A1 checks `coverage_rate ≈ 1-alpha` (fraction of states where r_m ≤ β). H2 checks `pos_rate(gate) > pos_rate(matched_random)`. Do not conflate.

**`torch.eye` device**: always pass `device=tensor.device` (and `dtype` if needed).

**Minibatch training**: critic training must use minibatches (batch_size=1024), not full-batch epochs.

**Shared-bias regime**: use `n_states = 2000–5000` (not 50,000), `sigma_a = 0.05`, no bootstrap mask. Verify collapse pattern with `verify_shared_bias_collapse` before pilot.

## Go/No-Go Criteria (Phase A)

**Core GO** (determines whether to proceed to Phase B):
- H1a: `R_k/(k/d)` bootstrap 95% CI lower bound > 1 at d=4,8, regimes 1 and 2
- A1 coverage: rate ≥ `1-alpha - tolerance` at d=4,8, regimes 1 and 2
- H2: oracle gate `pos_rate > random_matched pos_rate`; percentile gate acceptance ≥ 20% and `pos_rate > matched random`

**Diagnostic** (for limitations/appendix, does not block Phase B):
- d=16 rank-deficiency effects
- LOO-β vs. oracle-β correlation and bias
- shared-bias expected A1 failure
- collapse × alignment crosstab (partial collapse fraction)

`overall_go = all(checks.values())` is too conservative; use `summarize_go_no_go` to split core vs. diagnostic checks (see Additional Notes §4).

## Key Hyperparameters (Phase A defaults)

| Parameter | Default | Role |
|-----------|---------|------|
| `lambda_rel` | 0.1 | M regularization |
| `eps_q` | 0.01 | EMA floor factor for q_safe |
| `tau_collapse` | 0.05 | Near-collapse threshold (pilot: 0.01, 0.05, 0.1) |
| `min_ema_steps` | 200 (synthetic) / 1000 (RL) | EMA warm-up |
| `jitter` | 1e-8 | Numerical solve jitter |
| `rho` | 0.5 | Percentile gate threshold |
| `eta` | sweep {0.03, 0.1, 0.3} | Step size (fix in pilot) |
| `k` | pilot → fix | Top-k subspace for H1a |
| `N` (critics) | 10 | Ensemble size |
| `N_eff` | 1 | Effective sample count for theoretical gate |

## Experiment Phases

- **Phase A (current)**: Synthetic calibration on contextual quadratic bandit. Validates H1a (alignment), A1 (coverage), H2 (gating informativeness). **Core go/no-go for the entire research program.**
- **Phase B (offline)**: D4RL offline RL. Step -1 first: decide no-BC vs. TD3+BC-N base. Main comparison: TD3+BC-N(geometry) vs. TD3+BC-N(mean).
- **Phase C (online, supporting)**: TD3+N (N=10), HalfCheetah/Hopper/Walker2d-v5.
- **Phase D**: High-dimensional envs (Ant d=8, Humanoid d=17, Ledoit-Wolf covariance).
