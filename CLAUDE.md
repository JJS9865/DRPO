# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project on **Directional Robust Policy Optimization (DRPO)** — a novel actor-critic RL algorithm that uses Q-ensemble action-gradient covariance as a directional uncertainty metric for robust actor updates. The core idea: existing methods address Q-estimation uncertainty at the value-target level (scalar pessimism), but actor updates still use isotropic metrics. DRPO formalizes a robust optimization problem in action space using the gradient covariance ellipsoid $M = \hat\Sigma + \lambda_\text{rel} q_\text{safe} I$ as both the uncertainty set and trust region.

The repository contains research design documents **and working experiment code**. Phase A code is fully written and smoke-tested. Phase C online RL code is also complete.

## Research Documents

- `DRPO_v2.md` — Authoritative research proposal (v2 supersedes v1). Covers theory, algorithm, ablation design, go/no-go criteria, and experiment plan.
- `DRPO_Phase_A_Implementation.md` — Detailed implementation spec for Phase A (synthetic calibration). **This spec takes precedence over the research proposal for implementation details.**
- `DRPO_Phase_A_Implementation_Additional_Notes.md` — Addendum to the Phase A spec (minibatch training, OOD split additions, device handling, go/no-go two-tier split). Apply these in conjunction with the main spec.

## Current Status (as of 2026-07-01)

### What is complete

**Phase C online RL code (`td3_n/`)** — ready to run, untested at scale:
- `td3_n/TD3_N.py` — TD3+N with DRPO actor (N=10 critics, 4 variants: drpo/norm_matched/mean_iso/td3n)
- `td3_n/utils.py` — ReplayBuffer, compute_effective_rank, compute_pairwise_cosine
- `td3_n/main.py` — training loop, dual CSV logging (eval + train diagnostics)
- Example: `python td3_n/main.py --env Hopper-v5 --actor_update drpo --seed 0`

**Phase A synthetic calibration code (`spg_phase_a/`)** — fully written and smoke-tested:
- All 7 modules + runner scripts complete (see file structure below)
- `python spg_phase_a/ground_truth.py` → PASS (max diff = 0.00e+00)
- Smoke test (d=4, high_capacity_well_covered, N=10, seed=0) → **ALL CHECKS PASS**
  - R_k_norm 95% CI lower bound = 1.219 > 1.0 (H1a)
  - Coverage = 0.892 (~0.90 target, A1)
  - Oracle pos_rate 0.999 > random 0.995 (H2 direction correct)
  - No NaN in Sigma_hat, T; T not constant; oracle acceptance 92.5% (between 0% and 100%)

### What is next (in order)

1. **Run pilot** — `cd spg_phase_a && python run_pilot.py`
   - d=8, regimes `high_capacity_well_covered` + `shared_bias`, seeds 0 and 1
   - Sweeps k ∈ {1, 2, 2} (d//4=2). Results saved to `results/pilot/`
   - After seeing results: fix k, τ_collapse, η for confirmatory

2. **Human review of pilot results** — check intended patterns:
   - Regime 1: R_k_norm CI lower bound > 1, coverage ~0.90
   - Regime 3 (shared_bias): verify OOD collapse pattern (`verify_shared_bias_collapse`)
   - Pick best k; confirm τ_collapse=0.05 or adjust

3. **Run confirmatory** — `python run_confirmatory.py --k <chosen_k>`
   - Full matrix: d ∈ {4,8,16} × 3 regimes × 5 seeds
   - N sweep: N ∈ {5,10,20} for (d=8, high_capacity_well_covered)
   - Results saved to `results/confirmatory/`

4. **Analyze** — `python analyze_results.py`
   - Prints alignment/coverage/gating table, core GO vs. diagnostic GO
   - Final human decision on Phase B

## Phase A: File Structure (`spg_phase_a/`)

```
ground_truth.py       # BanditGroundTruth, closed-form Q*, g*, test_g_star_matches_autograd
critics.py             # CriticMLP, generate_dataset, train_critic_ensemble (minibatch 1024), verify_shared_bias_collapse
spg_core.py            # compute_q_bar_ref, compute_spg_quantities, calibrate_beta, calibrate_beta_loo
metrics.py             # alignment_metrics, coverage_test, compute_all_gates, evaluate_gate_improvement,
                       # eta_sensitivity_sweep, t_score_ablation, collapse_alignment_crosstab,
                       # random_rotation_control, auto_go_no_go, summarize_go_no_go
synthetic_actor.py     # SimpleSyntheticActor, train_synthetic_actor (online EMA loop)
run_pilot.py           # §7.1 pilot (d=8, 2 seeds, k sweep)
run_confirmatory.py    # §7.2 confirmatory (full matrix; accepts --k, --tau_collapse, --eta flags)
analyze_results.py     # load JSONs → aggregate → print table → core GO / diagnostic GO
results/pilot/         # JSON outputs from run_pilot.py
results/confirmatory/  # JSON outputs from run_confirmatory.py
```

### Implementation notes / deviations from spec

- `run_pilot.py` sweeps k ∈ {1, 2, d//4} within the same run (d=8 → k ∈ {1,2,2}; effectively k ∈ {1,2})
- Confirmatory takes `--k`, `--eta`, `--tau_collapse` as CLI flags so pilot findings flow through without editing code
- `analyze_results.py` handles both pilot and confirmatory output directories
- `USE_ACTION_CLIPPING = False` is defined in both `metrics.py` and `synthetic_actor.py` (spec §0.1)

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
