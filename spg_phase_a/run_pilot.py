"""
Phase A Pilot (§7.1).
d=8, regimes=[high_capacity_well_covered, shared_bias], 2 seeds.

Run:
    cd spg_phase_a
    python run_pilot.py
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from ground_truth import BanditGroundTruth, test_g_star_matches_autograd
from critics import train_critic_ensemble, verify_shared_bias_collapse
from spg_core import compute_q_bar_ref, compute_spg_quantities, calibrate_beta, calibrate_beta_loo
from metrics import (
    alignment_metrics, coverage_test, compute_all_gates, evaluate_gate_improvement,
    eta_sensitivity_sweep, t_score_ablation, state_overlap_rate,
    collapse_alignment_crosstab, random_rotation_control, bootstrap_ci,
)
from synthetic_actor import train_synthetic_actor


# ── Pilot config ────────────────────────────────────────────────────────────
D = 8
REGIMES = ['high_capacity_well_covered', 'shared_bias']
SEEDS = [0, 1]
N = 10
K = 2              # top-k subspace (pilot: sweep k in {1, 2, d//4})
ETA = 0.1
RHO = 0.5
LAMBDA_REL = 0.1
EPS_Q = 0.01
TAU_COLLAPSE = 0.05
MIN_EMA_STEPS = 200
N_CAL = 5000
N_TEST = 5000
CRITIC_EPOCHS = 200
ALPHA = 0.1
OUT_DIR = os.path.join(os.path.dirname(__file__), 'results', 'pilot')
# ────────────────────────────────────────────────────────────────────────────


def generate_test_splits(gt, seed, d, n=N_TEST):
    """Generate in-dist, moderate OOD, strong OOD-A, strong OOD-B test splits."""
    g = torch.Generator().manual_seed(seed + 10000)
    s = torch.randn(n, d, generator=g)
    a_star = gt.a_star(s)
    splits = {
        'in_dist':      a_star + 0.5 * torch.randn(n, d, generator=g),
        'moderate_ood': a_star + 1.5 * torch.randn(n, d, generator=g),
        'strong_ood_a': torch.empty(n, d).uniform_(-1, 1),
        'strong_ood_b': a_star + 3.0 * torch.randn(n, d, generator=g),
    }
    return s, splits


def run_one(d, regime, seed, k, verbose=True):
    print(f"\n{'='*60}")
    print(f"  d={d}, regime={regime}, seed={seed}, k={k}")
    print(f"{'='*60}")

    gt = BanditGroundTruth(d=d, d_s=d, seed=seed)

    # 1. Train critic ensemble
    print("Training critic ensemble...")
    critics, train_losses = train_critic_ensemble(
        gt, regime, N=N, epochs=CRITIC_EPOCHS, seed=seed, verbose=verbose)
    final_losses = {j: train_losses[j][-1] for j in range(N)}
    mean_loss = np.mean(list(final_losses.values()))
    print(f"  Mean final train loss: {mean_loss:.6f}")

    # 2. Calibration split
    g_cal = torch.Generator().manual_seed(seed + 1000)
    s_cal = torch.randn(N_CAL, d, generator=g_cal)
    a_star_cal = gt.a_star(s_cal)
    a_cal = a_star_cal + 0.5 * torch.randn(N_CAL, d, generator=g_cal)

    # 3. q_bar_ref (once, from calibration split)
    q_bar_ref = compute_q_bar_ref(critics, s_cal, a_cal)
    print(f"  q_bar_ref = {q_bar_ref:.6f}")

    # 4. Beta calibration
    beta_oracle, r_m_cal = calibrate_beta(critics, gt, s_cal, a_cal, q_bar_ref,
                                          alpha=ALPHA, lambda_rel=LAMBDA_REL, eps_q=EPS_Q)
    beta_loo, _ = calibrate_beta_loo(critics, s_cal, a_cal, alpha=ALPHA,
                                     lambda_rel=LAMBDA_REL, eps_q=EPS_Q)
    print(f"  beta_oracle={beta_oracle:.4f}, beta_loo={beta_loo:.4f}")
    ratio = beta_loo / (beta_oracle + 1e-10)
    print(f"  LOO/oracle ratio={ratio:.3f} (should be roughly 1x-5x range)")

    # 5. Test splits
    s_test, splits = generate_test_splits(gt, seed, d)

    alignment_results = {}
    coverage_results = {}
    gating_results = {}
    eta_results = {}
    t_ablation_results = {}
    crosstab_results = {}

    for split_name, a_test in splits.items():
        print(f"\n  -- Split: {split_name} --")

        # Alignment (H1a)
        al = alignment_metrics(critics, gt, s_test, a_test, k, q_bar_ref,
                               lambda_rel=LAMBDA_REL, eps_q=EPS_Q)
        mean_rkn, lo_rkn, hi_rkn = bootstrap_ci(al['R_k_normalized'])
        print(f"    R_k_norm: mean={mean_rkn:.3f}, 95%CI=[{lo_rkn:.3f}, {hi_rkn:.3f}]")
        alignment_results[split_name] = {
            'R_k_mean': mean_rkn, 'R_k_ci': [lo_rkn, hi_rkn],
            'null_error_mean': al['null_error_fraction'].mean().item(),
        }

        # Coverage (A1)
        cov_rate, r_m = coverage_test(critics, gt, s_test, a_test, beta_oracle, q_bar_ref,
                                      lambda_rel=LAMBDA_REL, eps_q=EPS_Q, N_eff=1)
        print(f"    Coverage: {cov_rate:.3f} (target ~{1-ALPHA:.1f})")
        coverage_results[split_name] = cov_rate

        # Gates (H2) — only on in-dist split for pilot
        if split_name == 'in_dist':
            quantities_test = compute_spg_quantities(critics, s_test, a_test, q_bar_ref,
                                                     lambda_rel=LAMBDA_REL, eps_q=EPS_Q)
            # T_valid_for_quantile: all T values (pilot: no EMA validity filtering yet)
            T_valid = quantities_test['T']
            gates = compute_all_gates(quantities_test, beta_oracle, beta_loo, T_valid, rho=RHO)

            gating_results[split_name] = {}
            for gate_name, gate_mask in gates.items():
                gi = evaluate_gate_improvement(gt, s_test, a_test, quantities_test, gate_mask, eta=ETA)
                gating_results[split_name][gate_name] = {
                    'pos_rate': gi['pos_rate'],
                    'n_accepted': gi['n_accepted'],
                    'lin_pos_actual_neg_rate': gi['lin_pos_actual_neg_rate'],
                }
                print(f"    Gate {gate_name}: pos_rate={gi['pos_rate']:.3f}, n={gi['n_accepted']}")

            # Eta sweep on oracle gate
            oracle_gate = gates['oracle_beta']
            eta_sweep = eta_sensitivity_sweep(gt, s_test, a_test, quantities_test, oracle_gate)
            eta_results['oracle_beta'] = {eta: {'pos_rate': v['pos_rate'], 'lin_neg_rate': v['lin_pos_actual_neg_rate']}
                                          for eta, v in eta_sweep.items()}
            print(f"    Eta sweep (oracle gate):")
            for eta_val, ev in eta_results['oracle_beta'].items():
                print(f"      eta={eta_val}: pos_rate={ev['pos_rate']:.3f}, lin_neg_rate={ev['lin_neg_rate']:.3f}")

            # T-score ablation
            tabs = t_score_ablation(quantities_test)
            T_combined_gate = quantities_test['T'] > torch.quantile(quantities_test['T'], RHO)
            T_raw_gate = tabs['raw_signal'] > torch.quantile(tabs['raw_signal'], RHO)
            overlap = state_overlap_rate(T_combined_gate, T_raw_gate)
            gi_combined = evaluate_gate_improvement(gt, s_test, a_test, quantities_test, T_combined_gate, eta=ETA)
            gi_raw = evaluate_gate_improvement(gt, s_test, a_test, quantities_test, T_raw_gate, eta=ETA)
            t_ablation_results = {
                'combined_vs_raw_overlap': overlap,
                'combined_pos_rate': gi_combined['pos_rate'],
                'raw_pos_rate': gi_raw['pos_rate'],
            }
            print(f"    T-ablation: overlap={overlap:.3f}, combined_pos={gi_combined['pos_rate']:.3f}, raw_pos={gi_raw['pos_rate']:.3f}")

            # Collapse x Alignment crosstab
            q_vals = quantities_test['q']
            q_bar_cur = q_vals.mean().item()
            crosstab_results = collapse_alignment_crosstab(q_vals, al['R_k_normalized'], TAU_COLLAPSE, q_bar_cur)
            print(f"    Crosstab: {crosstab_results}")

            # Random rotation control
            T_rot = random_rotation_control(quantities_test, d)
            T_orig = quantities_test['T']
            print(f"    Rotation control: T_orig mean={T_orig.mean():.4f}, T_rot mean={T_rot.mean():.4f}")
            print(f"      (should differ; if same, check for bug)")

    # 6. Shared-bias collapse check
    if regime == 'shared_bias':
        verify_shared_bias_collapse(critics, gt)

    # 7. Adaptive actor
    print("\n  Training synthetic actor for adaptive test points...")
    _, s_adap, a_adap = train_synthetic_actor(
        critics, gt, d, d,
        n_steps=1000, batch_size=256, eta=ETA, rho=RHO,
        lambda_rel=LAMBDA_REL, eps_q=EPS_Q,
        tau_collapse=TAU_COLLAPSE, min_ema_steps=MIN_EMA_STEPS,
        seed=seed, collect_last=200, verbose=verbose,
    )
    al_adap = alignment_metrics(critics, gt, s_adap, a_adap, k, q_bar_ref,
                                lambda_rel=LAMBDA_REL, eps_q=EPS_Q)
    cov_adap, _ = coverage_test(critics, gt, s_adap, a_adap, beta_oracle, q_bar_ref,
                                lambda_rel=LAMBDA_REL, eps_q=EPS_Q)
    mean_rkn_adap, lo_adap, hi_adap = bootstrap_ci(al_adap['R_k_normalized'])
    print(f"  Adaptive: R_k_norm={mean_rkn_adap:.3f} [{lo_adap:.3f},{hi_adap:.3f}], cov={cov_adap:.3f}")
    alignment_results['adaptive'] = {'R_k_mean': mean_rkn_adap, 'R_k_ci': [lo_adap, hi_adap]}
    coverage_results['adaptive'] = cov_adap

    result = {
        'd': d, 'regime': regime, 'seed': seed, 'N': N, 'k': k,
        'beta_oracle': beta_oracle, 'beta_loo': beta_loo,
        'q_bar_ref': q_bar_ref,
        'mean_train_loss': mean_loss,
        'alignment': alignment_results,
        'coverage': {'marginal': coverage_results},
        'gating': gating_results.get('in_dist', {}),
        'n_test': N_TEST,
        'eta_sensitivity': eta_results,
        't_score_ablation': t_ablation_results,
        'collapse_alignment_crosstab': crosstab_results,
    }
    return result


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Sanity check first — abort if it fails
    print("Running g_star sanity check...")
    test_g_star_matches_autograd()

    all_results = []
    for regime in REGIMES:
        for seed in SEEDS:
            for k in [1, 2, D // 4]:
                result = run_one(D, regime, seed, k=k)
                all_results.append(result)
                fname = f"pilot_d{D}_{regime}_seed{seed}_k{k}.json"
                with open(os.path.join(OUT_DIR, fname), 'w') as f:
                    # Convert non-serializable to float
                    def convert(obj):
                        if isinstance(obj, (torch.Tensor,)):
                            return obj.tolist()
                        if isinstance(obj, np.floating):
                            return float(obj)
                        return obj
                    json.dump(result, f, indent=2, default=convert)
                print(f"\n  Saved: {fname}")

    print("\n\n=== PILOT SUMMARY ===")
    for r in all_results:
        al = r['alignment'].get('in_dist', {})
        cov = r['coverage']['marginal'].get('in_dist', float('nan'))
        print(f"  {r['regime']:35s} seed={r['seed']} k={r['k']}: "
              f"R_k_norm={al.get('R_k_mean', float('nan')):.3f} "
              f"CI=[{al.get('R_k_ci', [0,0])[0]:.3f},{al.get('R_k_ci', [0,0])[1]:.3f}] "
              f"cov={cov:.3f} "
              f"beta_oracle={r['beta_oracle']:.3f} beta_loo={r['beta_loo']:.3f}")

    print(f"\nPilot complete. Results in: {OUT_DIR}")
    print("Review R_k_ci lower bound > 1.0 for GO on H1a.")
    print("Review coverage in-dist ~ 0.90 for GO on A1.")
    print("Review gate pos_rate > random for GO on H2.")


if __name__ == '__main__':
    main()
