"""Test A (Shift or Noise) from TESTS_PLAN.md.

No training. Re-explains the 3 full and 20 sampled sweep models, saves every
direct in-neighbor's score (also reused by Test C), checks agreement with sweep
CSVs within 0.005, and decomposes gap = shift + noise.
"""
import argparse
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from experiments.common_tests import (
    AGGRESSIVENESS_MAP,
    SWEEP_FANOUTS,
    SWEEP_FULL_SEEDS,
    SWEEP_SAMPLED_SEEDS,
    TOP_K,
    atomic_csv_save,
    atomic_torch_save,
    bootstrap_ci_slope,
    chance_corrected_agreement,
    dataset_hparams,
    explain_cached,
    holm_adjust,
    load_or_cache_subgraphs,
    load_sweep_nodes,
    mean_pairwise_between,
    mean_pairwise_within,
)
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled


def decompose_shift_noise(
    ff_mean: float,
    ss_matrix_20: np.ndarray,
    fs_vec_20: np.ndarray,
    agg_labels_20: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-level shift, noise, and gap for levels 0,1,2,3:
      shift = (FF + SS)/2 - FS
      noise = (FF - SS)/2
      assert shift + noise == FF - FS == gap
    """
    shifts = np.zeros(4, dtype=float)
    noises = np.zeros(4, dtype=float)
    gaps = np.zeros(4, dtype=float)
    for lvl in range(4):
        idx = np.where(agg_labels_20 == lvl)[0]
        assert len(idx) >= 2
        sub_ss = ss_matrix_20[np.ix_(idx, idx)]
        tri_i, tri_j = np.triu_indices(len(idx), k=1)
        ss = float(np.mean(sub_ss[tri_i, tri_j]))
        fs = float(np.mean(fs_vec_20[idx]))
        gap = ff_mean - fs
        shift = 0.5 * (ff_mean + ss) - fs
        noise = 0.5 * (ff_mean - ss)
        assert abs((shift + noise) - gap) < 1e-10, f"Identity violated: {shift} + {noise} != {gap}"
        shifts[lvl] = shift
        noises[lvl] = noise
        gaps[lvl] = gap
    return shifts, noises, gaps


def perm_test_shift_noise_slopes(
    ff_mean: float,
    ss_matrix_20: np.ndarray,
    fs_vec_20: np.ndarray,
    agg_labels_20: np.ndarray,
    seed_labels_20: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
):
    levels = np.array([0.0, 1.0, 2.0, 3.0])
    s_obs, n_obs, g_obs = decompose_shift_noise(ff_mean, ss_matrix_20, fs_vec_20, agg_labels_20)
    slope_shift = float(np.polyfit(levels, s_obs, 1)[0])
    slope_noise = float(np.polyfit(levels, n_obs, 1)[0])

    rng = np.random.default_rng(seed)
    ge_s, ge_n = 0, 0
    for _ in range(n_permutations):
        # Shuffle fan-out labels within each seed. Models that share a seed share
        # their starting weights, so they must never land in the same level.
        perm = np.empty_like(agg_labels_20)
        for g in np.unique(seed_labels_20):
            i = np.flatnonzero(seed_labels_20 == g)
            perm[i] = rng.permutation(agg_labels_20[i])
        sp, np_, _ = decompose_shift_noise(ff_mean, ss_matrix_20, fs_vec_20, perm)
        if float(np.polyfit(levels, sp, 1)[0]) >= slope_shift - 1e-12:
            ge_s += 1
        if float(np.polyfit(levels, np_, 1)[0]) >= slope_noise - 1e-12:
            ge_n += 1

    p_shift = float((ge_s + 1) / (n_permutations + 1))
    p_noise = float((ge_n + 1) / (n_permutations + 1))
    return s_obs, n_obs, g_obs, slope_shift, p_shift, slope_noise, p_noise


def rank_averaged_top_k(score_maps: Sequence[Dict[int, Dict[int, float]]], node_ids: Sequence[int], top_k: int = TOP_K) -> Dict[int, List[int]]:
    """Average per-node descending neighbor ranks across models and take top-k."""
    out: Dict[int, List[int]] = {}
    for v in node_ids:
        nbrs = sorted(score_maps[0][v].keys())
        rsum = np.zeros(len(nbrs), dtype=float)
        for sm in score_maps:
            vals = np.array([sm[v][u] for u in nbrs], dtype=float)
            rsum += rankdata(-vals, method='average')
        order = np.argsort(rsum, kind='mergesort')[:top_k]
        out[v] = [nbrs[int(i)] for i in order]
    return out


def run_unit_tests() -> None:
    print("Running Test A unit tests...")
    ff = 0.6
    rng = np.random.default_rng(0)
    agg = np.repeat([0, 1, 2, 3], 5)
    # Build synthetic symmetric SS matrix and FS vector
    ss_mat = np.eye(20)
    for i in range(20):
        for j in range(i + 1, 20):
            val = 0.55 - 0.05 * abs(agg[i] - agg[j]) + rng.normal(0, 0.01)
            ss_mat[i, j] = ss_mat[j, i] = val
    fs_vec = 0.55 - 0.08 * agg + rng.normal(0, 0.01, size=20)
    s, n, g, sl_s, p_s, sl_n, p_n = perm_test_shift_noise_slopes(ff, ss_mat, fs_vec, agg, np.tile(np.arange(5), 4), n_permutations=500, seed=0)
    assert np.allclose(s + n, g, atol=1e-10)
    assert sl_s > 0.05 and p_s < 0.01
    print("  [PASS] shift + noise == gap identity & permutation test detects shift.")
    print("ALL TEST A UNIT TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SOFIA Test A: Shift or Noise")
    parser.add_argument('--dataset', type=str, default='chameleon', choices=['chameleon', 'tolokers', 'reddit'])
    parser.add_argument('--explainers', type=str, default='saliency,gnnexplainer')
    parser.add_argument('--sweep-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--output-root', type=str, default='outputs/tests/test_a')
    parser.add_argument('--explainer-epochs', type=int, default=100)
    parser.add_argument('--n-permutations', type=int, default=10000)
    parser.add_argument('--max-nodes', type=int, default=None)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--run-unit-tests', action='store_true')
    args = parser.parse_args()
    if args.smoke_test and 'tests_smoke' not in args.output_root:
        parser.error('smoke tests need --output-root outputs/tests_smoke/...')
    if not args.smoke_test and 'tests_smoke' in args.output_root:
        parser.error('full runs cannot use the tests_smoke folder')

    if args.run_unit_tests:
        run_unit_tests()
        return

    ds = args.dataset.lower()
    if args.smoke_test and args.max_nodes is None:
        args.max_nodes = 10
    expl_list = [e.strip().lower() for e in args.explainers.split(',') if e.strip()]
    hp = dataset_hparams(ds)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = os.path.join(args.output_root, ds)
    scores_dir = os.path.join(out_dir, 'scores')
    os.makedirs(scores_dir, exist_ok=True)

    bundle = DatasetLoader(root='./data').load(ds)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    in_c, out_c = data.num_features, int(data.y.max().item()) + 1
    nodes = load_sweep_nodes(args.sweep_root, ds, max_nodes=args.max_nodes)
    subgraphs = load_or_cache_subgraphs(
        args.sweep_root, ds, data.cpu(), nodes, hp['exp_fanout'],
        os.path.join(out_dir, 'subgraphs.pt'), seed=0,
    )

    level_rows, test_rows = [], []
    for exp in expl_list:
        full_top, full_scores = [], []
        deg_map_ref = None
        for s in SWEEP_FULL_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'full_seed_{s}.pt')
            m = GNNFull(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            sc, tk, dm = explain_cached(
                os.path.join(scores_dir, f'full_{s}_{exp}.pt'),
                m, data_x_cpu, subgraphs, nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'A Full-{s} ({exp})',
            )
            full_scores.append(sc); full_top.append(tk)
            if deg_map_ref is None:
                deg_map_ref = dm
            del m

        within_ff = mean_pairwise_within(full_top, nodes, deg_map_ref)
        ff_mean = float(np.mean([within_ff[v] for v in nodes]))

        # Load sweep CSV for exact gap verification (<= 0.005)
        sweep_mdl = pd.read_csv(os.path.join(args.sweep_root, ds, f'explainer_{exp}', 'model_level_summary.csv'))

        samp_top, samp_scores, agg_list, fo_list, seed_list = [], [], [], [], []
        fs_vec = []
        for fo in SWEEP_FANOUTS:
            fl = f'{fo[0]}x{fo[1]}'
            agg_lvl = AGGRESSIVENESS_MAP[fo[0]]
            for s in SWEEP_SAMPLED_SEEDS:
                ckpt = os.path.join(args.sweep_root, ds, 'models', f'sampled_{fl}_seed_{s}.pt')
                m = GNNSampled(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                sc, tk, _ = explain_cached(
                    os.path.join(scores_dir, f'sampled_{fl}_{s}_{exp}.pt'),
                    m, data_x_cpu, subgraphs, nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                    desc=f'A {fl}-{s} ({exp})',
                )
                samp_scores.append(sc); samp_top.append(tk)
                agg_list.append(agg_lvl); fo_list.append(fl); seed_list.append(s)

                fs_node = mean_pairwise_between(full_top, [tk], nodes, deg_map_ref)
                fs_mean = float(np.mean([fs_node[v] for v in nodes]))
                gap_re = ff_mean - fs_mean
                fs_vec.append(fs_mean)

                if not args.smoke_test:
                    ref_row = sweep_mdl[(sweep_mdl['fanout'] == fl) & (sweep_mdl['seed'] == s)]
                    assert len(ref_row) == 1
                    gap_csv = float(ref_row['mean_gap'].iloc[0])
                    if abs(gap_re - gap_csv) > 0.005:
                        raise RuntimeError(
                            f"STOP: Recomputed gap mismatch on {ds}/{exp} {fl} seed={s}: "
                            f"recomputed={gap_re:.5f} vs sweep_csv={gap_csv:.5f} (diff={abs(gap_re - gap_csv):.5f} > 0.005)"
                        )
                del m

        n_m = len(samp_top)
        ss_mat = np.eye(n_m)
        for i in range(n_m):
            for j in range(i + 1, n_m):
                pair_a = [
                    chance_corrected_agreement(samp_top[i][v], samp_top[j][v], d=deg_map_ref[v], k=TOP_K)
                    for v in nodes
                ]
                val = float(np.mean(pair_a))
                ss_mat[i, j] = ss_mat[j, i] = val

        agg_arr = np.asarray(agg_list, dtype=int)
        fs_arr = np.asarray(fs_vec, dtype=float)
        s_obs, n_obs, g_obs, sl_s, p_s, sl_n, p_n = perm_test_shift_noise_slopes(
            ff_mean, ss_mat, fs_arr, agg_arr, np.asarray(seed_list), n_permutations=args.n_permutations, seed=42,
        )
        # Model-level bootstrap CI for shift slope (resample within each level)
        rng_b = np.random.default_rng(0)
        b_slopes = []
        levels = np.array([0.0, 1.0, 2.0, 3.0])
        for _ in range(2000):
            s_b = []
            for lvl in range(4):
                idx = np.where(agg_arr == lvl)[0]
                pick = rng_b.choice(idx, size=len(idx), replace=True)
                pair_vals = [
                    ss_mat[pick[i], pick[j]]
                    for i in range(len(pick))
                    for j in range(i + 1, len(pick))
                    if pick[i] != pick[j]
                ]
                ss_b = float(np.mean(pair_vals)) if pair_vals else float('nan')
                fs_b = float(np.mean(fs_arr[pick]))
                s_b.append(0.5 * (ff_mean + ss_b) - fs_b)
            if not np.any(np.isnan(s_b)):
                b_slopes.append(float(np.polyfit(levels, s_b, 1)[0]))
        ci_lo, ci_hi = np.percentile(b_slopes, [2.5, 97.5])

        for lvl, fo in enumerate(SWEEP_FANOUTS):
            fl = f'{fo[0]}x{fo[1]}'
            idx = np.where(agg_arr == lvl)[0]
            ens_top = rank_averaged_top_k([samp_scores[i] for i in idx], nodes, TOP_K)
            ens_fs = mean_pairwise_between(full_top, [ens_top], nodes, deg_map_ref)
            ens_gap = float(np.mean([within_ff[v] - ens_fs[v] for v in nodes]))
            level_rows.append({
                'dataset': ds, 'explainer': exp, 'fanout': fl, 'aggressiveness': lvl,
                'ff_mean': ff_mean, 'shift': float(s_obs[lvl]), 'noise': float(n_obs[lvl]),
                'gap': float(g_obs[lvl]), 'ensemble_rankavg_gap': ens_gap,
            })

        test_rows.append({
            'dataset': ds, 'explainer': exp, 'n_nodes': len(nodes), 'n_models': n_m,
            'shift_slope': sl_s, 'shift_ci_lo': float(ci_lo), 'shift_ci_hi': float(ci_hi),
            'shift_p_perm_1sided': p_s, 'noise_slope': sl_n, 'noise_p_perm_1sided': p_n,
        })
        print(f"\n[Test A {ds}/{exp}] shift_slope={sl_s:.4f} (95% CI [{ci_lo:.4f}, {ci_hi:.4f}]), p_perm={p_s:.4e} | "
              f"noise_slope={sl_n:.4f}, p_perm={p_n:.4e}")

    atomic_csv_save(pd.DataFrame(level_rows), os.path.join(out_dir, 'test_a_levels.csv'))
    atomic_csv_save(pd.DataFrame(test_rows), os.path.join(out_dir, 'cell_hypothesis_tests.csv'))

    # Update Holm summary across all completed Test A cells
    all_t = []
    for root, _, files in os.walk(args.output_root):
        if 'cell_hypothesis_tests.csv' in files:
            all_t.append(pd.read_csv(os.path.join(root, 'cell_hypothesis_tests.csv')))
    if all_t:
        comb = pd.concat(all_t, ignore_index=True)
        comb['p_holm'] = holm_adjust(comb['shift_p_perm_1sided'].tolist())
        comb['pass_holm_0.05'] = [(not np.isnan(p)) and (p < 0.05) and (s > 0) for p, s in zip(comb['p_holm'], comb['shift_slope'])]
        atomic_csv_save(comb, os.path.join(args.output_root, 'holm_summary.csv'))
        print("\nTEST A HOLM SUMMARY:")
        print(comb.to_string(index=False))


if __name__ == '__main__':
    main()
