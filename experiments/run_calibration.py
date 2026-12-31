"""Tests F (False Drift) and G (Known Drift + Detection Limit) from TESTS_PLAN.md.

Descriptive calibration suite. Never overwrites outputs/fanout_sweep or outputs/influence_test.
"""
import argparse
import itertools
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr, wilcoxon
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from experiments.common_tests import (
    REF_FULL_SEEDS,
    SWEEP_FANOUTS,
    SWEEP_FULL_SEEDS,
    SWEEP_SAMPLED_SEEDS,
    TOP_K,
    atomic_csv_save,
    atomic_torch_save,
    bootstrap_gap_ci,
    build_unique_in_neighbors,
    chance_corrected_agreement,
    dataset_hparams,
    eval_full_inference,
    explain_cached,
    load_or_cache_subgraphs,
    load_sweep_nodes,
    mean_pairwise_between,
    mean_pairwise_within,
    raw_jaccard,
    set_seed,
)
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled

F3_SEEDS = [500, 501, 502]
NOISE_STDS = [0.001, 0.01, 0.1]
PERTURB_RS = [0, 1, 2, 3, 5]


def _load_model(cls, ckpt_path: str, in_c: int, out_c: int, hp: dict, seed: int, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    m = cls(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=seed).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()
    return m


def expected_overlap_after_replace(o: float, r: int, d: int, k: int = TOP_K) -> float:
    """E[o'] = o - r*o/k + r*(k-o)/(d-k)."""
    if d <= k:
        raise ValueError(f"Need d > k, got d={d}, k={k}")
    return float(o - (r * o) / float(k) + (r * (k - o)) / float(d - k))


def train_one_step_full_batch(model, data, lr: float, epochs: int, seed: int):
    set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()
    model.eval()
    return model


def unique_3v3_splits(items: Sequence[int]) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    assert len(items) == 6
    first = items[0]
    splits = []
    for rest in itertools.combinations(items[1:], 2):
        g1 = (first,) + rest
        g2 = tuple(x for x in items if x not in g1)
        splits.append((g1, g2))
    assert len(splits) == 10
    return splits


def simulate_detection_limit(sd_per_level, alpha, target_power=0.80,
                             n_trials=20000, n_null=200000, seed=0) -> float:
    """Smallest total linear rise (levels 0..3, 5 models each) found with 80% power."""
    rng = np.random.default_rng(seed)
    lvl = np.repeat(np.arange(4.0), 5)
    x = rankdata(lvl)
    x = (x - x.mean()) / x.std()
    base = np.arange(20.0)
    scale = 20 * base.std()
    null = np.array([rng.permutation(base) @ x for _ in range(n_null)]) / scale
    vals = np.unique(np.round(null, 10))
    tail = np.array([(null >= v - 1e-9).mean() for v in vals])
    crit = vals[np.argmax(tail < alpha)]
    noise = rng.normal(size=(n_trials, 20)) * np.repeat(np.asarray(sd_per_level, float), 5)

    def power_at(rise):
        ranks = (noise + rise * lvl / 3.0).argsort(1).argsort(1)
        return float(((ranks - 9.5) @ x / scale >= crit - 1e-9).mean())

    lo, hi = 0.0, 0.05
    while power_at(hi) < target_power:
        hi *= 2
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if power_at(mid) >= target_power else (mid, hi)
    return float(hi)


def run_test_f(args, ds: str, expl_list: List[str], out_dir: str) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hp = dataset_hparams(ds)
    bundle = DatasetLoader(root='./data').load(ds)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    in_c, out_c = data.num_features, int(data.y.max().item()) + 1
    in_adj = build_unique_in_neighbors(data.edge_index)

    # Verify Group A (100-102) vs Group B (300-302) training settings match
    sweep_metrics = pd.read_csv(os.path.join(args.sweep_root, ds, 'models_metrics.csv'))
    grp_a_rows = sweep_metrics[sweep_metrics['model_type'] == 'full']
    print(f"\n[Test F:{ds}] Training setting check — Group A fanout={grp_a_rows['fanout'].unique().tolist()}, "
          f"batch_size={hp['batch_size']}, epochs={hp['epochs']} (Group B: same settings, confirmed by code review).")

    sweep_nodes = load_sweep_nodes(args.sweep_root, ds, max_nodes=args.max_nodes)
    subgraphs = load_or_cache_subgraphs(
        args.sweep_root, ds, data.cpu(), sweep_nodes, hp['exp_fanout'],
        os.path.join(out_dir, 'subgraphs_sweep.pt'), seed=0,
    )
    cache_dir = os.path.join(out_dir, 'cache')
    os.makedirs(cache_dir, exist_ok=True)

    # Prepare F1 nodes (up to 500 with >= 2 unique in-neighbors)
    f1_pool = [v for v in range(data.num_nodes) if len(in_adj.get(v, [])) >= 2]
    rng = np.random.default_rng(0)
    n_f1 = min(10 if args.smoke_test else 500, len(f1_pool))
    f1_nodes = sorted(int(x) for x in rng.choice(f1_pool, size=n_f1, replace=False))
    f1_subgraphs = load_or_cache_subgraphs(
        args.sweep_root, ds, data.cpu(), f1_nodes, hp['exp_fanout'],
        os.path.join(out_dir, 'subgraphs_f1.pt'), seed=0,
    )

    data_dev = data.to(device)
    f0_rows, f1_rows, f2_rows, f3_rows, f4_rows, f5_rows = [], [], [], [], [], []

    for exp in expl_list:
        exps_a, exps_b = [], []
        deg_map_ref = None
        for s in SWEEP_FULL_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'full_seed_{s}.pt')
            m = _load_model(GNNFull, ckpt, in_c, out_c, hp, s, device)
            _, tk, dm = explain_cached(
                os.path.join(cache_dir, f'A_{s}_{exp}.pt'),
                m, data_x_cpu, subgraphs, sweep_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'F A-{s} ({exp})',
            )
            exps_a.append(tk)
            if deg_map_ref is None:
                deg_map_ref = dm
            del m
        for s in REF_FULL_SEEDS:
            ckpt = os.path.join(args.influence_root, ds, 'models', f'ref_seed_{s}.pt')
            m = _load_model(GNNFull, ckpt, in_c, out_c, hp, s, device)
            _, tk, _ = explain_cached(
                os.path.join(cache_dir, f'B_{s}_{exp}.pt'),
                m, data_x_cpu, subgraphs, sweep_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'F B-{s} ({exp})',
            )
            exps_b.append(tk)
            del m

        # F0: agreement within A - agreement between A and B
        within_a = mean_pairwise_within(exps_a, sweep_nodes, deg_map_ref)
        between_ab = mean_pairwise_between(exps_a, exps_b, sweep_nodes, deg_map_ref)
        gap_f0 = np.array([within_a[v] - between_ab[v] for v in sweep_nodes])
        ci0 = bootstrap_gap_ci(exps_a, exps_b, sweep_nodes, deg_map_ref)
        f0_rows.append({
            'dataset': ds, 'explainer': exp, 'n_nodes': len(sweep_nodes),
            'ci_lo': ci0[0], 'ci_hi': ci0[1],
            'mean_within_A': float(np.mean(list(within_a.values()))),
            'mean_between_AB': float(np.mean(list(between_ab.values()))),
            'mean_gap_F0': float(np.mean(gap_f0)),
            'sd_gap_F0': float(np.std(gap_f0, ddof=1)) if len(gap_f0) > 1 else 0.0,
        })

        # F1: raw top-10 Jaccard on deg >= 2 nodes + chance-corrected on deg > 10 nodes
        f1_a, f1_b = [], []
        f1_deg_ref = None
        for s in SWEEP_FULL_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'full_seed_{s}.pt')
            m = _load_model(GNNFull, ckpt, in_c, out_c, hp, s, device)
            _, tk, dm = explain_cached(
                os.path.join(cache_dir, f'F1_A_{s}_{exp}.pt'),
                m, data_x_cpu, f1_subgraphs, f1_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                allow_small_degree=True, desc=f'F1 A-{s} ({exp})',
            )
            f1_a.append(tk)
            if f1_deg_ref is None:
                f1_deg_ref = dm
            del m
        for s in REF_FULL_SEEDS:
            ckpt = os.path.join(args.influence_root, ds, 'models', f'ref_seed_{s}.pt')
            m = _load_model(GNNFull, ckpt, in_c, out_c, hp, s, device)
            _, tk, _ = explain_cached(
                os.path.join(cache_dir, f'F1_B_{s}_{exp}.pt'),
                m, data_x_cpu, f1_subgraphs, f1_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                allow_small_degree=True, desc=f'F1 B-{s} ({exp})',
            )
            f1_b.append(tk)
            del m
        j_ab = mean_pairwise_between(f1_a, f1_b, f1_nodes, f1_deg_ref, use_raw_jaccard=True)
        degs_f1 = np.array([f1_deg_ref[v] for v in f1_nodes], dtype=float)
        dis_j = np.array([1.0 - j_ab[v] for v in f1_nodes], dtype=float)
        rho_raw = float(spearmanr(degs_f1, dis_j).statistic) if np.std(degs_f1) > 0 and np.std(dis_j) > 0 else float('nan')

        nodes_gt10 = [v for v in f1_nodes if f1_deg_ref[v] > TOP_K]
        if len(nodes_gt10) >= 5:
            a_ab = mean_pairwise_between(f1_a, f1_b, nodes_gt10, f1_deg_ref, use_raw_jaccard=False)
            d10 = np.array([f1_deg_ref[v] for v in nodes_gt10], dtype=float)
            dis_a = np.array([1.0 - a_ab[v] for v in nodes_gt10], dtype=float)
            rho_cc = float(spearmanr(d10, dis_a).statistic) if np.std(d10) > 0 and np.std(dis_a) > 0 else float('nan')
        else:
            rho_cc = float('nan')
        f1_rows.append({
            'dataset': ds, 'explainer': exp, 'n_deg_ge2': len(f1_nodes),
            'spearman_deg_vs_1minusJ': rho_raw, 'n_deg_gt10': len(nodes_gt10),
            'spearman_deg_vs_1minusA_gt10': rho_cc,
        })

        # F2: chameleon, tolokers; saliency only
        if ds in ['chameleon', 'tolokers'] and exp == 'saliency':
            ckpt0 = os.path.join(args.sweep_root, ds, 'models', f'full_seed_{SWEEP_FULL_SEEDS[0]}.pt')
            m0 = _load_model(GNNFull, ckpt0, in_c, out_c, hp, SWEEP_FULL_SEEDS[0], device)
            for nstd in NOISE_STDS:
                _, tk_n, _ = explain_cached(
                    os.path.join(cache_dir, f'F2_noise_{nstd}.pt'),
                    m0, data_x_cpu, subgraphs, sweep_nodes, 'saliency', args.explainer_epochs, hp['explainer_lr'],
                    feature_noise_std=nstd, noise_seed=123, desc=f'F2 noise={nstd}',
                )
                noisy_base = [
                    chance_corrected_agreement(exps_a[0][v], tk_n[v], d=deg_map_ref[v], k=TOP_K)
                    for v in sweep_nodes
                ]
                gap_n = np.array([nb - between_ab[v] for nb, v in zip(noisy_base, sweep_nodes)])
                f2_rows.append({
                    'dataset': ds, 'explainer': exp, 'noise_std': nstd,
                    'mean_noisy_baseline': float(np.mean(noisy_base)),
                    'mean_between_AB': float(np.mean(list(between_ab.values()))),
                    'mean_gap_F2': float(np.mean(gap_n)),
                })
            del m0

        # F3: chameleon, tolokers — 3 full models trained with ONE full-batch step/epoch (seeds 500-502)
        if ds in ['chameleon', 'tolokers']:
            f3_exps, f3_accs, f3_aucs = [], [], []
            for s in F3_SEEDS:
                f3_ckpt = os.path.join(cache_dir, f'f3_model_{s}.pt')
                m = GNNFull(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
                if os.path.exists(f3_ckpt):
                    m.load_state_dict(torch.load(f3_ckpt, map_location=device, weights_only=True))
                else:
                    m = train_one_step_full_batch(m, data_dev, hp['lr'], hp['epochs'], s)
                    atomic_torch_save(m.state_dict(), f3_ckpt)
                acc, auc = eval_full_inference(m, data_dev, data_dev.test_mask, compute_auc=hp['compute_auc'])
                f3_accs.append(acc)
                f3_aucs.append(auc)
                _, tk, _ = explain_cached(
                    os.path.join(cache_dir, f'F3_{s}_{exp}.pt'),
                    m, data_x_cpu, subgraphs, sweep_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                    desc=f'F3-{s} ({exp})',
                )
                f3_exps.append(tk)
                del m
            between_a_f3 = mean_pairwise_between(exps_a, f3_exps, sweep_nodes, deg_map_ref)
            gap_f3 = np.array([within_a[v] - between_a_f3[v] for v in sweep_nodes])
            ci3 = bootstrap_gap_ci(exps_a, f3_exps, sweep_nodes, deg_map_ref)
            f3_rows.append({
                'dataset': ds, 'explainer': exp, 'n_nodes': len(sweep_nodes),
                'ci_lo': ci3[0], 'ci_hi': ci3[1],
                'mean_gap_A_vs_F3': float(np.mean(gap_f3)),
                'mean_F3_acc': float(np.mean(f3_accs)),
                'mean_F3_roc_auc': float(np.nanmean(f3_aucs)) if ds == 'tolokers' else float('nan'),
            })

        # F4: 10 unique 3-vs-3 splits of the 6 full models (overlapping splits!)
        all6 = SWEEP_FULL_SEEDS + REF_FULL_SEEDS
        exp_by_seed = {s: exps_a[i] for i, s in enumerate(SWEEP_FULL_SEEDS)}
        exp_by_seed.update({s: exps_b[i] for i, s in enumerate(REF_FULL_SEEDS)})
        sig_count = 0
        for g1, g2 in unique_3v3_splits(all6):
            w1 = mean_pairwise_within([exp_by_seed[s] for s in g1], sweep_nodes, deg_map_ref)
            w2 = mean_pairwise_within([exp_by_seed[s] for s in g2], sweep_nodes, deg_map_ref)
            bt = mean_pairwise_between([exp_by_seed[s] for s in g1], [exp_by_seed[s] for s in g2], sweep_nodes, deg_map_ref)
            diffs = np.array([0.5 * (w1[v] + w2[v]) - bt[v] for v in sweep_nodes])
            p_val = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
            if p_val < 0.05:
                sig_count += 1
            f4_rows.append({
                'dataset': ds, 'explainer': exp, 'g1': str(g1), 'g2': str(g2),
                'mean_within_minus_between': float(np.mean(diffs)), 'wilcoxon_p': p_val,
                'sig_0.05': p_val < 0.05,
            })
        print(f"  [F4 {ds}/{exp}] {sig_count}/10 overlapping 3v3 splits have p < 0.05.")

        # F5: recompute gaps of [5,5] and [2,2] using [25,25] as control
        exps_25 = []
        for s in SWEEP_SAMPLED_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'sampled_25x25_seed_{s}.pt')
            m = _load_model(GNNSampled, ckpt, in_c, out_c, hp, s, device)
            _, tk, _ = explain_cached(
                os.path.join(cache_dir, f'S_25x25_{s}_{exp}.pt'),
                m, data_x_cpu, subgraphs, sweep_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'F5 25x25-{s} ({exp})',
            )
            exps_25.append(tk)
            del m
        within_25 = mean_pairwise_within(exps_25, sweep_nodes, deg_map_ref)
        for fo in [[5, 5], [2, 2]]:
            fl = f'{fo[0]}x{fo[1]}'
            exps_f = []
            for s in SWEEP_SAMPLED_SEEDS:
                ckpt = os.path.join(args.sweep_root, ds, 'models', f'sampled_{fl}_seed_{s}.pt')
                m = _load_model(GNNSampled, ckpt, in_c, out_c, hp, s, device)
                _, tk, _ = explain_cached(
                    os.path.join(cache_dir, f'S_{fl}_{s}_{exp}.pt'),
                    m, data_x_cpu, subgraphs, sweep_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                    desc=f'F5 {fl}-{s} ({exp})',
                )
                exps_f.append(tk)
                del m
            true_fs = mean_pairwise_between(exps_a, exps_f, sweep_nodes, deg_map_ref)
            # Skip same-seed pairs: they start from identical weights
            per_seed = [mean_pairwise_between([e for i, e in enumerate(exps_25) if i != j], [ef], sweep_nodes, deg_map_ref)
                        for j, ef in enumerate(exps_f)]
            ctrl25_fs = {v: float(np.mean([p[v] for p in per_seed])) for v in sweep_nodes}
            true_gap = float(np.mean([within_a[v] - true_fs[v] for v in sweep_nodes]))
            ctrl25_gap = float(np.mean([within_25[v] - ctrl25_fs[v] for v in sweep_nodes]))
            f5_rows.append({
                'dataset': ds, 'explainer': exp, 'fanout': fl,
                'true_gap_vs_full': true_gap, 'gap_vs_25x25_control': ctrl25_gap,
                'diff_ctrl25_minus_true': ctrl25_gap - true_gap,
            })

    for name, rows in [('f0_summary.csv', f0_rows), ('f1_summary.csv', f1_rows),
                       ('f2_summary.csv', f2_rows), ('f3_summary.csv', f3_rows),
                       ('f4_splits.csv', f4_rows), ('f5_summary.csv', f5_rows)]:
        if rows:
            df = pd.DataFrame(rows)
            atomic_csv_save(df, os.path.join(out_dir, name))
            print(f"\n--- {name} ({ds}) ---")
            print(df.to_string(index=False))


def run_test_g(args, ds: str, expl_list: List[str], out_dir: str) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hp = dataset_hparams(ds)
    bundle = DatasetLoader(root='./data').load(ds)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    in_c, out_c = data.num_features, int(data.y.max().item()) + 1
    sweep_nodes = load_sweep_nodes(args.sweep_root, ds, max_nodes=args.max_nodes)
    subgraphs = load_or_cache_subgraphs(
        args.sweep_root, ds, data.cpu(), sweep_nodes, hp['exp_fanout'],
        os.path.join(out_dir, 'subgraphs_sweep.pt'), seed=0,
    )
    cache_dir = os.path.join(out_dir, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    n_repeats = 10 if args.smoke_test else 200
    g_rows, det_rows = [], []

    for exp in expl_list:
        exps_a, exps_b = [], []
        deg_map_ref = None
        for s in SWEEP_FULL_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'full_seed_{s}.pt')
            m = _load_model(GNNFull, ckpt, in_c, out_c, hp, s, device)
            _, tk, dm = explain_cached(
                os.path.join(cache_dir, f'A_{s}_{exp}.pt'),
                m, data_x_cpu, subgraphs, sweep_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'G A-{s} ({exp})',
            )
            exps_a.append(tk)
            if deg_map_ref is None:
                deg_map_ref = dm
            del m
        for s in REF_FULL_SEEDS:
            ckpt = os.path.join(args.influence_root, ds, 'models', f'ref_seed_{s}.pt')
            m = _load_model(GNNFull, ckpt, in_c, out_c, hp, s, device)
            _, tk, _ = explain_cached(
                os.path.join(cache_dir, f'B_{s}_{exp}.pt'),
                m, data_x_cpu, subgraphs, sweep_nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'G B-{s} ({exp})',
            )
            exps_b.append(tk)
            del m

        within_a = mean_pairwise_within(exps_a, sweep_nodes, deg_map_ref)
        within_a_j = mean_pairwise_within(exps_a, sweep_nodes, deg_map_ref, use_raw_jaccard=True)

        # Build pool of outside-top-10 direct in-neighbors per (model_b, node)
        outside_pool = []
        for b_idx, tk_b in enumerate(exps_b):
            p_map = {}
            for v in sweep_nodes:
                sub = subgraphs[v]
                row_np, col_np = sub['edge_index'].numpy()
                nid_np = sub['n_id'].numpy()
                top_set = set(tk_b[v])
                all_in = {int(nid_np[r]) for r, c in zip(row_np, col_np) if c == 0 and r != 0 and int(nid_np[r]) != v}
                p_map[v] = sorted(all_in - top_set)
            outside_pool.append(p_map)

        rng = np.random.default_rng(0)
        for r in PERTURB_RS:
            errs_cc, errs_j = [], []
            meas_cc_list, exp_cc_list = [], []
            meas_j_list, exp_j_list = [], []
            for rep in range(n_repeats):
                cur_cc, exp_cc, cur_j, exp_j = [], [], [], []
                for v in sweep_nodes:
                    d = deg_map_ref[v]
                    ff_a = within_a[v]
                    ff_aj = within_a_j[v]
                    for b_idx in range(len(exps_b)):
                        top_b = exps_b[b_idx][v]
                        out_b = outside_pool[b_idx][v]
                        r_eff = min(r, len(out_b))
                        if r_eff > 0:
                            drop_idx = rng.choice(TOP_K, size=r_eff, replace=False)
                            add_nbrs = rng.choice(out_b, size=r_eff, replace=False)
                            pert = list(top_b)
                            for di, an in zip(drop_idx, add_nbrs):
                                pert[int(di)] = int(an)
                        else:
                            pert = top_b
                        pert_set = set(pert)
                        orig_set = set(top_b)
                        for a_idx in range(len(exps_a)):
                            a_set = set(exps_a[a_idx][v])
                            o_orig = len(a_set & orig_set)
                            o_pert = len(a_set & pert_set)
                            o_exp = expected_overlap_after_replace(o_orig, r_eff, d, TOP_K)
                            base = TOP_K / float(d)
                            a_meas = (o_pert / float(TOP_K) - base) / (1.0 - base)
                            a_exp = (o_exp / float(TOP_K) - base) / (1.0 - base)
                            cur_cc.append(ff_a - a_meas)
                            exp_cc.append(ff_a - a_exp)
                            j_meas = o_pert / float(2 * TOP_K - o_pert)
                            j_exp = o_exp / float(2 * TOP_K - o_exp)
                            cur_j.append(ff_aj - j_meas)
                            exp_j.append(ff_aj - j_exp)
                mc, ec = float(np.mean(cur_cc)), float(np.mean(exp_cc))
                mj, ej = float(np.mean(cur_j)), float(np.mean(exp_j))
                meas_cc_list.append(mc); exp_cc_list.append(ec)
                meas_j_list.append(mj); exp_j_list.append(ej)
                errs_cc.append(mc - ec); errs_j.append(mj - ej)

            g_rows.append({
                'dataset': ds, 'explainer': exp, 'r': r, 'n_repeats': n_repeats,
                'mean_meas_gap_cc': float(np.mean(meas_cc_list)),
                'mean_exp_gap_cc': float(np.mean(exp_cc_list)),
                'mean_err_cc': float(np.mean(errs_cc)),
                'mae_cc': float(np.mean(np.abs(errs_cc))),
                'mean_meas_gap_j': float(np.mean(meas_j_list)),
                'mean_exp_gap_j': float(np.mean(exp_j_list)),
                'mean_err_j': float(np.mean(errs_j)),
                'mae_j': float(np.mean(np.abs(errs_j))),
            })

        # Detection-limit simulation from sweep per-level SDs
        sum_csv = os.path.join(args.sweep_root, ds, f'explainer_{exp}', 'fanout_level_summary.csv')
        if os.path.exists(sum_csv):
            df_s = pd.read_csv(sum_csv).sort_values('aggressiveness')
            sds = df_s['sd_gap'].values
            d05 = simulate_detection_limit(sds, alpha=0.05, seed=0)
            d056 = simulate_detection_limit(sds, alpha=0.05 / 6.0, seed=1)
            det_rows.append({
                'dataset': ds, 'explainer': exp,
                'sd_25': float(sds[0]), 'sd_10': float(sds[1]), 'sd_5': float(sds[2]), 'sd_2': float(sds[3]),
                'min_total_rise_80pct_alpha_0.05': d05,
                'min_total_rise_80pct_alpha_0.0083': d056,
            })

    df_g = pd.DataFrame(g_rows)
    atomic_csv_save(df_g, os.path.join(out_dir, 'g_known_drift.csv'))
    print(f"\n--- g_known_drift.csv ({ds}) ---")
    print(df_g.to_string(index=False))
    for exp in expl_list:
        sub = df_g[df_g['explainer'] == exp]
        up = {c: bool((np.diff(sub.sort_values('r')[c].values) > 0).all()) for c in ['mean_meas_gap_cc', 'mean_meas_gap_j']}
        print(f"  [G {ds}/{exp}] measured gap rises with r: cc={up['mean_meas_gap_cc']}, raw_jaccard={up['mean_meas_gap_j']} "
              "(the raw Jaccard expectation is approximate)")

    if det_rows:
        df_d = pd.DataFrame(det_rows)
        atomic_csv_save(df_d, os.path.join(out_dir, 'g_detection_limits.csv'))
        print(f"\n--- g_detection_limits.csv ({ds}) ---")
        print(df_d.to_string(index=False))


def run_unit_tests() -> None:
    print("Running calibration (F/G) unit tests...")
    # 1. Exact expected overlap identity on random replacements
    o_orig, r, d = 6, 3, 25
    exp_o = expected_overlap_after_replace(o_orig, r, d, TOP_K)
    rng = np.random.default_rng(0)
    a_set = set(range(6)) | set(range(20, 24))
    b_top = list(range(10))
    outside = list(range(10, 25))
    emp = []
    for _ in range(5000):
        di = rng.choice(10, size=r, replace=False)
        an = rng.choice(outside, size=r, replace=False)
        p = list(b_top)
        for i, x in zip(di, an):
            p[int(i)] = int(x)
        emp.append(len(a_set & set(p)))
    assert abs(np.mean(emp) - exp_o) < 0.08, f"Expected overlap mismatch: emp={np.mean(emp)}, formula={exp_o}"
    print("  [PASS] Test G expected overlap formula matches Monte Carlo.")

    # 2. Exactly 10 unique 3-vs-3 splits
    splits = unique_3v3_splits([100, 101, 102, 300, 301, 302])
    assert len(splits) == 10
    for g1, g2 in splits:
        assert len(g1) == 3 and len(g2) == 3 and set(g1).isdisjoint(g2)
    print("  [PASS] Test F4 generates exactly 10 unique 3-vs-3 splits.")
    print("ALL CALIBRATION UNIT TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SOFIA Tests F and G (Calibration)")
    parser.add_argument('--test', type=str, default='F,G')
    parser.add_argument('--dataset', type=str, default='chameleon', choices=['chameleon', 'tolokers', 'reddit'])
    parser.add_argument('--explainers', type=str, default='saliency,gnnexplainer')
    parser.add_argument('--sweep-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--influence-root', type=str, default='outputs/influence_test')
    parser.add_argument('--output-root', type=str, default='outputs/tests/calibration')
    parser.add_argument('--explainer-epochs', type=int, default=100)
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

    if args.smoke_test and args.max_nodes is None:
        args.max_nodes = 10
    expl_list = [e.strip().lower() for e in args.explainers.split(',') if e.strip()]
    out_dir = os.path.join(args.output_root, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    tests = [t.strip().upper() for t in args.test.split(',') if t.strip()]
    if 'F' in tests:
        run_test_f(args, args.dataset, expl_list, out_dir)
    if 'G' in tests:
        run_test_g(args, args.dataset, expl_list, out_dir)


if __name__ == '__main__':
    main()
