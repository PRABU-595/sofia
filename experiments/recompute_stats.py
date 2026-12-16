import argparse
import os
import pandas as pd
from analysis.exclusion_correlation import ExclusionCorrelationAnalysis


def main():
    parser = argparse.ArgumentParser(description="Recompute hardened permutation stats and threshold sensitivity from existing sofia_index.csv")
    parser.add_argument('--sofia-csv', type=str, required=True, help='Path to metrics/sofia_index.csv')
    parser.add_argument('--n-permutations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.sofia_csv)
    out_dir = os.path.dirname(args.sofia_csv)

    analyzer = ExclusionCorrelationAnalysis(n_permutations=args.n_permutations, n_degree_strata=5, seed=args.seed)
    res = analyzer.analyze(df)

    print(f"\n=== Hardened Stats ({args.sofia_csv}, n_perm={args.n_permutations}) ===")
    for k in [
        'n_obs', 'sofia_mean', 'sofia_median', 'sofia_p90',
        'multivariate_coef_exclusion', 'multivariate_partial_r2_exclusion', 'perm_p_value_exclusion',
        'subpop_median_diff', 'subpop_cliffs_delta', 'subpop_perm_p',
        'interaction_coef_excl_x_hom', 'interaction_perm_p',
        'marginal_slope_low_homophily', 'marginal_slope_high_homophily',
    ]:
        print(f"  {k}: {res.get(k)}")

    sens_lines = []
    for thresh in [0.05, 0.10, 0.15]:
        df_t = df[df['jaccard_same'] >= thresh].copy()
        res_t = ExclusionCorrelationAnalysis(n_permutations=args.n_permutations, n_degree_strata=5, seed=args.seed).analyze(df_t)
        line = (
            f"threshold={thresh:.2f} | n={res_t['n_obs']} | mean_sofia={res_t['sofia_mean']:.4f} | "
            f"beta={res_t['multivariate_coef_exclusion']:.4f} | partial_r2={res_t['multivariate_partial_r2_exclusion']:.4f} | "
            f"p_perm={res_t['perm_p_value_exclusion']:.4e} | cliffs_d={res_t['subpop_cliffs_delta']:.4f} | "
            f"subpop_p_perm={res_t['subpop_perm_p']:.4e}"
        )
        sens_lines.append(line)
        print(" ", line)

    with open(os.path.join(out_dir, 'hardened_stats_and_sensitivity.txt'), 'w') as f:
        for k, v in res.items():
            f.write(f"{k}: {v}\n")
        f.write("\n--- Threshold Sensitivity ---\n")
        f.write("\n".join(sens_lines) + "\n")


if __name__ == "__main__":
    main()
