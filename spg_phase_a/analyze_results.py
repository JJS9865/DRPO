"""
Aggregate confirmatory results, compute bootstrap CIs, print Go/No-Go table.

Run:
    cd spg_phase_a
    python analyze_results.py --results_dir results/confirmatory
    python analyze_results.py --results_dir results/pilot
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from metrics import auto_go_no_go, summarize_go_no_go, bootstrap_ci


def load_results(results_dir):
    results = []
    for fname in sorted(os.listdir(results_dir)):
        if fname.endswith('.json'):
            with open(os.path.join(results_dir, fname)) as f:
                results.append(json.load(f))
    return results


def aggregate(results):
    """
    Aggregate per-seed results into regime × d structure.
    Returns: aggregated[regime][d] = {alignment, coverage, gating, n_test, ...}
    """
    # Group by (regime, d)
    groups = defaultdict(list)
    for r in results:
        groups[(r['regime'], r['d'])].append(r)

    aggregated = defaultdict(lambda: defaultdict(dict))

    for (regime, d), runs in groups.items():
        # Alignment
        for split in ['in_dist', 'moderate_ood', 'strong_ood_a', 'strong_ood_b', 'adaptive']:
            rkn_means = [r['alignment'].get(split, {}).get('R_k_mean', np.nan) for r in runs]
            rkn_means = [v for v in rkn_means if not np.isnan(v)]
            if not rkn_means:
                continue
            mean_rkn, lo_rkn, hi_rkn = bootstrap_ci(np.array(rkn_means), n_boot=500)
            null_errors = [r['alignment'].get(split, {}).get('null_error_mean', np.nan) for r in runs]
            null_errors = [v for v in null_errors if not np.isnan(v)]
            aggregated[regime][d].setdefault('alignment', {})[split] = {
                'R_k_mean': mean_rkn,
                'R_k_ci': [lo_rkn, hi_rkn],
                'null_error_mean': float(np.nanmean(null_errors)) if null_errors else np.nan,
            }

        # Coverage
        for split in ['in_dist', 'moderate_ood', 'strong_ood_a', 'strong_ood_b', 'adaptive']:
            covs = [r['coverage'].get('marginal', {}).get(split, np.nan) for r in runs]
            covs_adap = [r['coverage'].get('marginal', {}).get('adaptive', np.nan) for r in runs]
            covs_all = [r['coverage']['marginal'].get(split, r['coverage'].get('marginal', {}).get('adaptive', np.nan)) for r in runs]
            vals = [r['coverage']['marginal'].get(split, np.nan) for r in runs]
            vals = [v for v in vals if not np.isnan(v)]
            # also check top-level adaptive
            if not vals:
                vals_alt = [r['coverage'].get('marginal', {}).get('adaptive', np.nan) for r in runs if split == 'adaptive']
                vals = [v for v in vals_alt if not np.isnan(v)]
            aggregated[regime][d].setdefault('coverage', {}).setdefault('marginal', {})[split] = (
                float(np.nanmean(vals)) if vals else np.nan
            )

        # Gating (in_dist)
        gate_names_seen = set()
        for r in runs:
            g_r = r.get('gating', {})
            if isinstance(g_r, dict):
                # may be nested by split or flat
                inner = g_r.get('in_dist', g_r)
                gate_names_seen.update(inner.keys())

        gate_agg = {}
        for gname in gate_names_seen:
            pos_rates = []
            n_accepted_list = []
            for r in runs:
                g_r = r.get('gating', {})
                inner = g_r.get('in_dist', g_r) if isinstance(g_r, dict) else {}
                entry = inner.get(gname, {})
                pr = entry.get('pos_rate', np.nan)
                na = entry.get('n_accepted', np.nan)
                if not np.isnan(pr):
                    pos_rates.append(pr)
                if not np.isnan(na):
                    n_accepted_list.append(na)
            gate_agg[gname] = {
                'pos_rate': float(np.nanmean(pos_rates)) if pos_rates else np.nan,
                'n_accepted': float(np.nanmean(n_accepted_list)) if n_accepted_list else 0,
            }
        aggregated[regime][d]['gating'] = gate_agg
        aggregated[regime][d]['n_test'] = runs[0].get('n_test', 5000)

    return aggregated


def print_summary_table(aggregated):
    regimes = ['high_capacity_well_covered', 'misspecified', 'shared_bias']
    dims = [4, 8, 16]
    splits = ['in_dist', 'moderate_ood', 'strong_ood_a', 'strong_ood_b', 'adaptive']

    print("\n=== ALIGNMENT R_k_norm (mean, [95%CI lower, upper]) ===")
    print(f"{'Regime':<35} {'d':>3}  ", end='')
    for s in splits:
        print(f"  {s[:12]:>12}", end='')
    print()
    for regime in regimes:
        for d in dims:
            al = aggregated.get(regime, {}).get(d, {}).get('alignment', {})
            print(f"{regime:<35} d={d}  ", end='')
            for s in splits:
                entry = al.get(s, {})
                mean = entry.get('R_k_mean', float('nan'))
                ci = entry.get('R_k_ci', [float('nan'), float('nan')])
                print(f"  {mean:5.3f}[{ci[0]:.2f},{ci[1]:.2f}]", end='')
            print()

    print("\n=== COVERAGE RATE (target ~0.90) ===")
    print(f"{'Regime':<35} {'d':>3}  ", end='')
    for s in splits:
        print(f"  {s[:12]:>12}", end='')
    print()
    for regime in regimes:
        for d in dims:
            cov = aggregated.get(regime, {}).get(d, {}).get('coverage', {}).get('marginal', {})
            print(f"{regime:<35} d={d}  ", end='')
            for s in splits:
                val = cov.get(s, float('nan'))
                print(f"  {val:12.3f}", end='')
            print()

    print("\n=== GATING pos_rate (in_dist, oracle vs random) ===")
    for regime in regimes:
        for d in dims:
            g = aggregated.get(regime, {}).get(d, {}).get('gating', {})
            oracle_pr = g.get('oracle_beta', {}).get('pos_rate', float('nan'))
            rand_pr = g.get('random_matched_oracle_beta', {}).get('pos_rate', float('nan'))
            pct_pr = g.get('percentile', {}).get('pos_rate', float('nan'))
            rand_pct_pr = g.get('random_matched_percentile', {}).get('pos_rate', float('nan'))
            print(f"  {regime:<35} d={d}: oracle={oracle_pr:.3f} vs rand={rand_pr:.3f}, "
                  f"pct={pct_pr:.3f} vs rand_pct={rand_pct_pr:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'results', 'confirmatory'))
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--coverage_tolerance', type=float, default=0.05)
    args = parser.parse_args()

    results = load_results(args.results_dir)
    if not results:
        print(f"No results found in {args.results_dir}")
        return

    print(f"Loaded {len(results)} result files from {args.results_dir}")
    aggregated = aggregate(results)
    print_summary_table(aggregated)

    print("\n=== AUTO GO/NO-GO ===")
    checks, overall_go = auto_go_no_go(aggregated, alpha=args.alpha,
                                       coverage_tolerance=args.coverage_tolerance)
    summary = summarize_go_no_go(checks)

    print(f"\nOverall GO: {overall_go}")
    print(f"Core GO:    {summary['core_go']}")
    print(f"Diagnostic pass rate: {summary['diagnostic_pass_rate']:.1%}")
    print("\nNOTE: Final decision requires human review. "
          "Automatic GO is necessary but not sufficient for Phase B.")


if __name__ == '__main__':
    main()
