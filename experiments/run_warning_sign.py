"""Test C (Warning Sign) from TESTS_PLAN.md.

No training. Reuses Test A's cached explanations under outputs/tests/test_a/.
Tests whether disagreement among sampled models 200-202 flags the 20% most
unreliable nodes (measured against full models via held-out sampled models 203-204),
outperforming both node degree and model confidence.
"""
import argparse
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from experiments.common_tests import (
    SWEEP_FULL_SEEDS,
    TOP_K,
    atomic_csv_save,
    dataset_hparams,
    load_or_cache_subgraphs,
    load_sweep_nodes,
    mean_pairwise_between,
    mean_pairwise_within,
)
from models.gnn_sampled import GNNSampled

ALARM_SEEDS = [200, 201, 202]
TARGET_SEEDS = [203, 204]
EVAL_FANOUTS = ['5x5', '2x2']


@torch.no_grad()
def get_node_confidences(
    model: torch.nn.Module,
    data_x_cpu: torch.Tensor,
    subgraphs: Dict[int, Dict[str, torch.Tensor]],
    node_ids: Sequence[int],
) -> Dict[int, float]:
    model.eval()
    device = next(model.parameters()).device
    out: Dict[int, float] = {}
    for v in node_ids:
        sub = subgraphs[int(v)]
        x_sub = data_x_cpu[sub['n_id']].to(device)
        ei_sub = sub['edge_index'].to(device)
        logits = model(x_sub, ei_sub)[0]
        probs = F.softmax(logits, dim=-1)
        out[int(v)] = float(probs.max().item())
    return out


def bootstrap_auc_diff(
    y_by_fo: Dict[str, np.ndarray],
    alarm_by_fo: Dict[str, np.ndarray],
    deg_vec: np.ndarray,
    unconf_by_fo: Dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """
    Average ROC-AUC over [5,5] and [2,2]. In each node bootstrap,
    re-pick the BEST baseline (degree vs 1-confidence) on the bootstrap sample
    and compute alarm_auc - best_baseline_auc.
    """
    fos = list(y_by_fo.keys())
    n_nodes = len(deg_vec)

    def _avg_auc(scores_by_fo, idx=None):
        vals = []
        for fo in fos:
            y = y_by_fo[fo] if idx is None else y_by_fo[fo][idx]
            s = scores_by_fo[fo] if idx is None else scores_by_fo[fo][idx]
            if len(np.unique(y)) < 2:
                return float('nan')
            vals.append(float(roc_auc_score(y, s)))
        return float(np.mean(vals))

    deg_by_fo = {fo: deg_vec for fo in fos}
    auc_alarm = _avg_auc(alarm_by_fo)
    auc_deg = _avg_auc(deg_by_fo)
    auc_unconf = _avg_auc(unconf_by_fo)
    best_base_obs = max(auc_deg, auc_unconf)
    obs_diff = auc_alarm - best_base_obs

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_nodes, size=n_nodes)
        aa = _avg_auc(alarm_by_fo, idx)
        ad = _avg_auc(deg_by_fo, idx)
        au = _avg_auc(unconf_by_fo, idx)
        if not (np.isnan(aa) or np.isnan(ad) or np.isnan(au)):
            diffs.append(aa - max(ad, au))

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        'auc_alarm': auc_alarm,
        'auc_degree': auc_deg,
        'auc_unconfidence': auc_unconf,
        'auc_diff_vs_best_baseline': obs_diff,
        'ci_lo': float(ci_lo),
        'ci_hi': float(ci_hi),
        'pass_ci_gt_0': bool(ci_lo > 0.0),
    }


def run_unit_tests() -> None:
    print("Running Test C unit tests...")
    rng = np.random.default_rng(0)
    n = 200
    y = (np.arange(n) < 40).astype(int)
    alarm = y * 0.8 + rng.normal(0, 0.25, size=n)
    deg = rng.normal(0, 1.0, size=n)
    unconf = rng.normal(0, 1.0, size=n)
    res = bootstrap_auc_diff({'5x5': y, '2x2': y}, {'5x5': alarm, '2x2': alarm}, deg, {'5x5': unconf, '2x2': unconf}, n_boot=200, seed=0)
    assert res['pass_ci_gt_0'] and res['auc_alarm'] > 0.9
    print("  [PASS] Warning-sign bootstrap re-picks best baseline and detects strong alarm.")
    print("ALL TEST C UNIT TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SOFIA Test C: Warning Sign")
    parser.add_argument('--dataset', type=str, default='chameleon', choices=['chameleon', 'tolokers', 'reddit'])
    parser.add_argument('--explainers', type=str, default='saliency,gnnexplainer')
    parser.add_argument('--sweep-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--test-a-root', type=str, default='outputs/tests/test_a')
    parser.add_argument('--output-root', type=str, default='outputs/tests/test_c')
    parser.add_argument('--n-boot', type=int, default=2000)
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
    os.makedirs(out_dir, exist_ok=True)
    scores_dir = os.path.join(args.test_a_root, ds, 'scores')

    bundle = DatasetLoader(root='./data').load(ds)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    in_c, out_c = data.num_features, int(data.y.max().item()) + 1
    nodes = load_sweep_nodes(args.sweep_root, ds, max_nodes=args.max_nodes)
    subgraphs = load_or_cache_subgraphs(
        args.sweep_root, ds, data.cpu(), nodes, hp['exp_fanout'],
        os.path.join(args.test_a_root, ds, 'subgraphs.pt'), seed=0,
    )

    # Precompute mean confidence of sampled models 200-202 at [5,5] and [2,2]
    unconf_by_fo: Dict[str, np.ndarray] = {}
    for fl in EVAL_FANOUTS:
        confs = {v: [] for v in nodes}
        for s in ALARM_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'sampled_{fl}_seed_{s}.pt')
            m = GNNSampled(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            cmap = get_node_confidences(m, data_x_cpu, subgraphs, nodes)
            for v in nodes:
                confs[v].append(cmap[v])
            del m
        unconf_by_fo[fl] = np.array([1.0 - float(np.mean(confs[v])) for v in nodes], dtype=float)

    rows = []
    for exp in expl_list:
        full_top = []
        deg_map = None
        for s in SWEEP_FULL_SEEDS:
            _, tk, dm = torch.load(os.path.join(scores_dir, f'full_{s}_{exp}.pt'), map_location='cpu', weights_only=False)
            full_top.append(tk)
            if deg_map is None:
                deg_map = dm
        deg_vec = np.array([deg_map[v] for v in nodes], dtype=float)
        within_ff = mean_pairwise_within(full_top, nodes, deg_map)

        y_fs_by_fo, y_gap_by_fo, alarm_by_fo = {}, {}, {}
        for fl in EVAL_FANOUTS:
            alarm_top = [
                torch.load(os.path.join(scores_dir, f'sampled_{fl}_{s}_{exp}.pt'), map_location='cpu', weights_only=False)[1]
                for s in ALARM_SEEDS
            ]
            target_top = [
                torch.load(os.path.join(scores_dir, f'sampled_{fl}_{s}_{exp}.pt'), map_location='cpu', weights_only=False)[1]
                for s in TARGET_SEEDS
            ]
            ss_alarm = mean_pairwise_within(alarm_top, nodes, deg_map)
            fs_target = mean_pairwise_between(full_top, target_top, nodes, deg_map)
            alarm_by_fo[fl] = np.array([1.0 - ss_alarm[v] for v in nodes], dtype=float)
            fs_vec = np.array([fs_target[v] for v in nodes], dtype=float)
            gap_vec = np.array([within_ff[v] - fs_target[v] for v in nodes], dtype=float)

            # Bottom 20% lowest FS agreement (highest gap) = unreliable
            thr_fs = np.percentile(fs_vec, 20)
            y_fs_by_fo[fl] = (fs_vec <= thr_fs).astype(int)
            thr_gap = np.percentile(gap_vec, 80)
            y_gap_by_fo[fl] = (gap_vec >= thr_gap).astype(int)

        res_fs = bootstrap_auc_diff(y_fs_by_fo, alarm_by_fo, deg_vec, unconf_by_fo, n_boot=args.n_boot, seed=0)
        res_gap = bootstrap_auc_diff(y_gap_by_fo, alarm_by_fo, deg_vec, unconf_by_fo, n_boot=args.n_boot, seed=1)
        rows.append({'dataset': ds, 'explainer': exp, 'target': 'low_FS_20pct', 'n_nodes': len(nodes), **res_fs})
        rows.append({'dataset': ds, 'explainer': exp, 'target': 'high_gap_20pct', 'n_nodes': len(nodes), **res_gap})
        print(f"[Test C {ds}/{exp}] low_FS: AUC_alarm={res_fs['auc_alarm']:.3f}, deg={res_fs['auc_degree']:.3f}, "
              f"unconf={res_fs['auc_unconfidence']:.3f}, diff={res_fs['auc_diff_vs_best_baseline']:.3f} "
              f"[{res_fs['ci_lo']:.3f}, {res_fs['ci_hi']:.3f}] pass={res_fs['pass_ci_gt_0']}")
        print(f"[Test C {ds}/{exp}] high_gap: AUC_alarm={res_gap['auc_alarm']:.3f}, deg={res_gap['auc_degree']:.3f}, "
              f"unconf={res_gap['auc_unconfidence']:.3f}, diff={res_gap['auc_diff_vs_best_baseline']:.3f} "
              f"[{res_gap['ci_lo']:.3f}, {res_gap['ci_hi']:.3f}] pass={res_gap['pass_ci_gt_0']}")

    atomic_csv_save(pd.DataFrame(rows), os.path.join(out_dir, 'test_c_results.csv'))


if __name__ == '__main__':
    main()
