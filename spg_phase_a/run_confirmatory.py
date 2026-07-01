"""
Phase A Confirmatory (§7.2).
Full d × regime × seed matrix.

Run after pilot hyperparameters are confirmed:
    cd spg_phase_a
    python run_confirmatory.py --k 2 --tau_collapse 0.05 --eta 0.1

Override any hyperparameter from pilot results.
"""

import argparse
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
    validate_loo_beta,
)
from synthetic_actor import train_synthetic_actor


CONFIRMATORY_MATRIX = [
    (4, 'high_capacity_well_covered'), (4, 'misspecified'), (4, 'shared_bias'),
    (8, 'high_capacity_well_covered'), (8, 'misspecified'), (8, 'shared_bias'),
    (16, 'high_capacity_well_covered'), (16, 'misspecified'), (16, 'shared_bias'),
]
CONFIRMATORY_SEEDS = list(range(5))
N_ENSEMBLE_SWEEP = [5, 10, 20]  # for one (d=8, regime=high_capacity_well_covered) combo


def generate_test_splits(gt, seed, d, n):
    g = torch.Generator().manual_seed(seed + 10000)
    s = torch.randn(n, d, generator=g)
    a_star = gt.a_star(s)
    return s, {
        'in_dist':      a_star + 0.5 * torch.randn(n, d, generator=g),
        'moderate_ood': a_star + 1.5 * torch.randn(n, d, generator=g),
        'strong_ood_a': torch.empty(n, d).uniform_(-1, 1),
        'strong_ood_b': a_star + 3.0 * torch.randn(n, d, generator=g),
    }


def run_one(d, regime, seed, k, args, N=10):
    gt = BanditGroundTruth(d=d, d_s=d, seed=seed)

    critics, train_losses = train_critic_ensemble(
        gt, regime, N=N, epochs=args.epochs, seed=seed, verbose=False)
    mean_loss = np.mean([train_losses[j][-1] for j in range(N)])

    # Calibration split
    g_cal = torch.Generator().manual_seed(seed + 1000)
    s_cal = torch.randn(args.n_cal, d, generator=g_cal)
    a_cal = gt.a_star(s_cal) + 0.5 * torch.randn(args.n_cal, d, generator=g_cal)

    q_bar_ref = compute_q_bar_ref(critics, s_cal, a_cal)
    beta_oracle, _ = calibrate_beta(critics, gt, s_cal, a_cal, q_bar_ref,
                                    alpha=args.alpha, lambda_rel=args.lambda_rel, eps_q=args.eps_q)
    beta_loo, _ = calibrate_beta_loo(critics, s_cal, a_cal, alpha=args.alpha,
                                     lambda_rel=args.lambda_rel, eps_q=args.eps_q)

    s_test, splits = generate_test_splits(gt, seed, d, args.n_test)

    alignment_results = {}
    coverage_results = {}
    gating_results = {}
    eta_results = {}
    t_ablation_results = {}
    crosstab_results = {}
    rot_control = {}

    for split_name, a_test in splits.items():
        al = alignment_metrics(critics, gt, s_test, a_test, k, q_bar_ref,
                               lambda_rel=args.lambda_rel, eps_q=args.eps_q)
        mean_rkn, lo, hi = bootstrap_ci(al['R_k_normalized'])
        alignment_results[split_name] = {
            'R_k_mean': mean_rkn, 'R_k_ci': [lo, hi],
            'null_error_mean': al['null_error_fraction'].mean().item(),
        }

        cov_rate, _ = coverage_test(critics, gt, s_test, a_test, beta_oracle, q_bar_ref,
                                    lambda_rel=args.lambda_rel, eps_q=args.eps_q, N_eff=1)
        coverage_results[split_name] = cov_rate

        quantities_test = compute_spg_quantities(critics, s_test, a_test, q_bar_ref,
                                                 lambda_rel=args.lambda_rel, eps_q=args.eps_q)
        T_valid = quantities_test['T']
        gates = compute_all_gates(quantities_test, beta_oracle, beta_loo, T_valid, rho=args.rho)

        gating_results[split_name] = {}
        for gate_name, gate_mask in gates.items():
            gi = evaluate_gate_improvement(gt, s_test, a_test, quantities_test, gate_mask, eta=args.eta)
            gating_results[split_name][gate_name] = {
                'pos_rate': gi['pos_rate'],
                'n_accepted': gi['n_accepted'],
                'lin_pos_actual_neg_rate': gi['lin_pos_actual_neg_rate'],
            }

        # Eta sweep on oracle gate (in_dist only)
        if split_name == 'in_dist':
            oracle_gate = gates['oracle_beta']
            eta_sweep = eta_sensitivity_sweep(gt, s_test, a_test, quantities_test, oracle_gate)
            eta_results = {eta: {'pos_rate': v['pos_rate'], 'lin_neg_rate': v['lin_pos_actual_neg_rate']}
                          for eta, v in eta_sweep.items()}

            # T-score ablation
            tabs = t_score_ablation(quantities_test)
            T_comb_gate = quantities_test['T'] > torch.quantile(quantities_test['T'], args.rho)
            T_raw_gate = tabs['raw_signal'] > torch.quantile(tabs['raw_signal'], args.rho)
            gi_comb = evaluate_gate_improvement(gt, s_test, a_test, quantities_test, T_comb_gate, eta=args.eta)
            gi_raw = evaluate_gate_improvement(gt, s_test, a_test, quantities_test, T_raw_gate, eta=args.eta)
            t_ablation_results = {
                'combined_vs_raw_overlap': state_overlap_rate(T_comb_gate, T_raw_gate),
                'combined_pos_rate': gi_comb['pos_rate'],
                'raw_pos_rate': gi_raw['pos_rate'],
            }

            # Crosstab
            q_vals = quantities_test['q']
            q_bar_cur = q_vals.mean().item()
            crosstab_results = collapse_alignment_crosstab(
                q_vals, al['R_k_normalized'], args.tau_collapse, q_bar_cur)

            # Random rotation control
            T_rot = random_rotation_control(quantities_test, d)
            rot_control = {
                'T_orig_mean': quantities_test['T'].mean().item(),
                'T_rot_mean': T_rot.mean().item(),
                'T_orig_std': quantities_test['T'].std().item(),
                'T_rot_std': T_rot.std().item(),
            }

    # Shared-bias collapse check
    sb_collapse = None
    if regime == 'shared_bias':
        sb_collapse = verify_shared_bias_collapse(critics, gt)

    # Adaptive actor
    _, s_adap, a_adap = train_synthetic_actor(
        critics, gt, d, d,
        n_steps=args.actor_steps, batch_size=256, eta=args.eta, rho=args.rho,
        lambda_rel=args.lambda_rel, eps_q=args.eps_q,
        tau_collapse=args.tau_collapse, min_ema_steps=args.min_ema_steps,
        seed=seed, collect_last=500, verbose=False,
    )
    al_adap = alignment_metrics(critics, gt, s_adap, a_adap, k, q_bar_ref,
                                lambda_rel=args.lambda_rel, eps_q=args.eps_q)
    cov_adap, _ = coverage_test(critics, gt, s_adap, a_adap, beta_oracle, q_bar_ref,
                                lambda_rel=args.lambda_rel, eps_q=args.eps_q)
    mean_rkn_adap, lo_adap, hi_adap = bootstrap_ci(al_adap['R_k_normalized'])
    alignment_results['adaptive'] = {
        'R_k_mean': mean_rkn_adap, 'R_k_ci': [lo_adap, hi_adap],
        'null_error_mean': al_adap['null_error_fraction'].mean().item(),
    }
    coverage_results['adaptive'] = cov_adap

    return {
        'd': d, 'regime': regime, 'seed': seed, 'N': N, 'k': k,
        'beta_oracle': beta_oracle, 'beta_loo': beta_loo, 'q_bar_ref': q_bar_ref,
        'mean_train_loss': mean_loss,
        'alignment': alignment_results,
        'coverage': {'marginal': coverage_results},
        'gating': gating_results,
        'n_test': args.n_test,
        'eta_sensitivity': {str(k2): v for k2, v in eta_results.items()},
        't_score_ablation': t_ablation_results,
        'collapse_alignment_crosstab': crosstab_results,
        'rotation_control': rot_control,
        'shared_bias_collapse': sb_collapse,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--eta', type=float, default=0.1)
    parser.add_argument('--rho', type=float, default=0.5)
    parser.add_argument('--lambda_rel', type=float, default=0.1)
    parser.add_argument('--eps_q', type=float, default=0.01)
    parser.add_argument('--tau_collapse', type=float, default=0.05)
    parser.add_argument('--min_ema_steps', type=int, default=200)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--n_cal', type=int, default=5000)
    parser.add_argument('--n_test', type=int, default=5000)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--actor_steps', type=int, default=2000)
    parser.add_argument('--out_dir', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'results', 'confirmatory'))
    # Subset flags for partial runs
    parser.add_argument('--d_only', type=int, nargs='+', default=None)
    parser.add_argument('--regime_only', type=str, nargs='+', default=None)
    parser.add_argument('--seed_only', type=int, nargs='+', default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("g_star sanity check...")
    test_g_star_matches_autograd()

    matrix = CONFIRMATORY_MATRIX
    if args.d_only:
        matrix = [(d, r) for d, r in matrix if d in args.d_only]
    if args.regime_only:
        matrix = [(d, r) for d, r in matrix if r in args.regime_only]
    seeds = args.seed_only if args.seed_only else CONFIRMATORY_SEEDS

    beta_oracle_all, beta_loo_all = [], []

    for d, regime in matrix:
        for seed in seeds:
            print(f"\n[{regime} d={d} seed={seed}]")
            try:
                result = run_one(d, regime, seed, k=args.k, args=args, N=10)
                beta_oracle_all.append(result['beta_oracle'])
                beta_loo_all.append(result['beta_loo'])

                fname = f"conf_d{d}_{regime}_seed{seed}.json"
                fpath = os.path.join(args.out_dir, fname)
                with open(fpath, 'w') as f:
                    def convert(obj):
                        if isinstance(obj, torch.Tensor):
                            return obj.tolist()
                        if isinstance(obj, np.floating):
                            return float(obj)
                        return obj
                    json.dump(result, f, indent=2, default=convert)
                print(f"  Saved: {fpath}")
            except Exception as exc:
                print(f"  ERROR: {exc}")
                import traceback; traceback.print_exc()

    # LOO-beta validation across all results
    if len(beta_oracle_all) >= 2:
        from metrics import validate_loo_beta
        loo_val = validate_loo_beta(beta_oracle_all, beta_loo_all)
        print(f"\nLOO-beta validation: corr={loo_val['correlation']:.3f}, bias={loo_val['bias']:.4f}")

    # Ensemble size sweep (d=8, high_capacity_well_covered, seed=0)
    print("\n=== N sweep (d=8, high_capacity_well_covered, seed=0) ===")
    for N_val in N_ENSEMBLE_SWEEP:
        try:
            result_n = run_one(8, 'high_capacity_well_covered', 0, k=args.k, args=args, N=N_val)
            fname = f"conf_d8_high_capacity_well_covered_seed0_N{N_val}.json"
            with open(os.path.join(args.out_dir, fname), 'w') as f:
                json.dump(result_n, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
            print(f"  N={N_val}: beta_oracle={result_n['beta_oracle']:.4f}, beta_loo={result_n['beta_loo']:.4f}")
        except Exception as exc:
            print(f"  N={N_val} ERROR: {exc}")

    print(f"\nConfirmatory complete. Results in: {args.out_dir}")
    print("Run analyze_results.py next.")


if __name__ == '__main__':
    main()
