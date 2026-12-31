"""Test B (Short Full-Neighborhood Repair) from TESTS_PLAN.md.

Starts from saved [5,5] and [2,2] sweep models (seeds 200-204). Runs two arms
from identical starting weights for 10 extra epochs:
  - REPAIR: full neighborhood (reddit: train_exact_full)
  - CONTROL: original fan-out
Same lr, batch_size, fresh Adam, random seed = seed + 400.
Evaluates at epochs 0, 2, 5, 10.
"""
import argparse
import copy
import os
import sys
import time
from typing import List

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from experiments.common_tests import (
    SWEEP_FULL_SEEDS,
    SWEEP_SAMPLED_SEEDS,
    atomic_csv_save,
    atomic_torch_save,
    bootstrap_ci_mean_diff,
    dataset_hparams,
    eval_full_inference,
    explain_cached,
    holm_adjust,
    load_or_cache_subgraphs,
    load_sweep_nodes,
    mean_pairwise_between,
    mean_pairwise_within,
    set_seed,
)
from models.exact_full import ExactFullSAGE, train_exact_full
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled
from models.train import train_sampled

REPAIR_FANOUTS = [[5, 5], [2, 2]]
CHECKPOINTS = [0, 2, 5, 10]


def stratified_perm_test_repair(
    df_models: pd.DataFrame,
    n_permutations: int = 10000,
    seed: int = 42,
):
    """Primary: mean gap REPAIR < CONTROL (i.e. CONTROL - REPAIR > 0), shuffling arms within each fanout."""
    fos = sorted(df_models['fanout'].unique())
    by_fo = {}
    for fo in fos:
        sub = df_models[df_models['fanout'] == fo]
        r_vals = sub[sub['arm'] == 'REPAIR']['mean_gap'].values
        c_vals = sub[sub['arm'] == 'CONTROL']['mean_gap'].values
        by_fo[fo] = (r_vals, c_vals)

    obs = float(np.mean([np.mean(c) - np.mean(r) for r, c in by_fo.values()]))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_permutations):
        diffs = []
        for r, c in by_fo.values():
            pooled = np.concatenate([r, c])
            perm = rng.permutation(pooled)
            nr = len(r)
            diffs.append(float(np.mean(perm[nr:]) - np.mean(perm[:nr])))
        if float(np.mean(diffs)) >= obs - 1e-12:
            ge += 1
    p_perm = float((ge + 1) / (n_permutations + 1))
    return obs, p_perm


def run_unit_tests() -> None:
    print("Running Test B unit tests...")
    rng = np.random.default_rng(0)
    rows = []
    for fo in ['5x5', '2x2']:
        for s in range(5):
            rows.append({'fanout': fo, 'arm': 'REPAIR', 'seed': s, 'mean_gap': 0.05 + rng.normal(0, 0.01)})
            rows.append({'fanout': fo, 'arm': 'CONTROL', 'seed': s, 'mean_gap': 0.15 + rng.normal(0, 0.01)})
    diff, p = stratified_perm_test_repair(pd.DataFrame(rows), n_permutations=1000, seed=0)
    assert diff > 0.08 and p < 0.01
    print("  [PASS] Stratified arm permutation test detects repair effect.")
    print("ALL TEST B UNIT TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SOFIA Test B: Short Full-Neighborhood Repair")
    parser.add_argument('--dataset', type=str, default='chameleon', choices=['chameleon', 'tolokers', 'reddit'])
    parser.add_argument('--explainers', type=str, default='saliency,gnnexplainer')
    parser.add_argument('--sweep-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--output-root', type=str, default='outputs/tests/test_b')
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
    cache_dir = os.path.join(out_dir, 'cache')
    os.makedirs(cache_dir, exist_ok=True)

    bundle = DatasetLoader(root='./data').load(ds)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    in_c, out_c = data.num_features, int(data.y.max().item()) + 1
    nodes = load_sweep_nodes(args.sweep_root, ds, max_nodes=args.max_nodes)
    subgraphs = load_or_cache_subgraphs(
        args.sweep_root, ds, data.cpu(), nodes, hp['exp_fanout'],
        os.path.join(out_dir, 'subgraphs.pt'), seed=0,
    )
    data_dev = data.to(device)
    exact = ExactFullSAGE(data_dev.x, data_dev.edge_index) if hp['is_reddit'] else None

    # Load & explain sweep full models 100-102
    full_top = {e: [] for e in expl_list}
    within_ff = {e: None for e in expl_list}
    deg_map_ref = None
    for exp in expl_list:
        for s in SWEEP_FULL_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'full_seed_{s}.pt')
            m = GNNFull(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            _, tk, dm = explain_cached(
                os.path.join(cache_dir, f'full_{s}_{exp}.pt'),
                m, data_x_cpu, subgraphs, nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'B Full-{s} ({exp})',
            )
            full_top[exp].append(tk)
            if deg_map_ref is None:
                deg_map_ref = dm
            del m
        within_ff[exp] = mean_pairwise_within(full_top[exp], nodes, deg_map_ref)

    seeds = [SWEEP_SAMPLED_SEEDS[0]] if args.smoke_test else SWEEP_SAMPLED_SEEDS
    rows = []

    for fo in REPAIR_FANOUTS:
        fl = f'{fo[0]}x{fo[1]}'
        for s in seeds:
            base_ckpt = os.path.join(args.sweep_root, ds, 'models', f'sampled_{fl}_seed_{s}.pt')
            base_state = torch.load(base_ckpt, map_location=device, weights_only=True)

            for arm in ['REPAIR', 'CONTROL']:
                model = GNNSampled(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
                model.load_state_dict(copy.deepcopy(base_state))
                opt = torch.optim.Adam(model.parameters(), lr=hp['lr'])
                arm_seed = s + 400
                cur_ep = 0
                total_time = 0.0

                # Reddit skips the descriptive epoch 2 and 5 explanations
                explain_at = [0, 10] if hp['is_reddit'] else CHECKPOINTS
                for target_ep in CHECKPOINTS:
                    delta_ep = target_ep - cur_ep
                    if delta_ep > 0:
                        ckpt_ep = os.path.join(cache_dir, f'model_{fl}_{arm}_{s}_ep{target_ep}.pt')
                        t0 = time.time()
                        if os.path.exists(ckpt_ep):
                            saved = torch.load(ckpt_ep, map_location=device, weights_only=False)
                            model.load_state_dict(saved['model'])
                            opt.load_state_dict(saved['opt'])
                            total_time += saved['sec']
                        else:
                            set_seed(arm_seed + cur_ep)
                            if arm == 'REPAIR':
                                if hp['is_reddit']:
                                    model = train_exact_full(model, exact, data_dev.y, data_dev.train_mask, opt, hp['batch_size'], delta_ep)
                                else:
                                    model = train_sampled(model, data_dev, opt, fanout=[-1, -1], batch_size=hp['batch_size'], epochs=delta_ep)
                            else:
                                model = train_sampled(model, data_dev, opt, fanout=fo, batch_size=hp['batch_size'], epochs=delta_ep)
                            sec = time.time() - t0
                            total_time += sec
                            atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sec': sec}, ckpt_ep)
                        cur_ep = target_ep

                    if target_ep not in explain_at:
                        continue
                    acc, auc = eval_full_inference(model, data_dev, data_dev.test_mask, exact=exact, compute_auc=hp['compute_auc'])
                    for exp in expl_list:
                        exp_model = GNNSampled(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
                        exp_model.load_state_dict(copy.deepcopy(model.state_dict()))
                        exp_model.eval()
                        _, tk, _ = explain_cached(
                            os.path.join(cache_dir, f'exp_{fl}_{arm}_{s}_ep{target_ep}_{exp}.pt'),
                            exp_model, data_x_cpu, subgraphs, nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                            desc=f'B {fl} {arm} {s} ep{target_ep} ({exp})',
                        )
                        del exp_model
                        fs = mean_pairwise_between(full_top[exp], [tk], nodes, deg_map_ref)
                        mean_gap = float(np.mean([within_ff[exp][v] - fs[v] for v in nodes]))
                        rows.append({
                            'dataset': ds, 'explainer': exp, 'fanout': fl, 'arm': arm,
                            'seed': s, 'epoch': target_ep, 'mean_gap': mean_gap,
                            'full_inf_acc': acc, 'full_inf_roc_auc': auc,
                            'train_time_sec': total_time,
                        })
                del model

    df_all = pd.DataFrame(rows)
    atomic_csv_save(df_all, os.path.join(out_dir, 'test_b_all_checkpoints.csv'))

    test_rows = []
    for exp in expl_list:
        sub10 = df_all[(df_all['explainer'] == exp) & (df_all['epoch'] == 10)]
        if len(seeds) >= 2:
            diff_obs, p_perm = stratified_perm_test_repair(sub10, n_permutations=args.n_permutations, seed=42)
            r_vals = sub10[sub10['arm'] == 'REPAIR'].sort_values(['fanout', 'seed'])['mean_gap'].values
            c_vals = sub10[sub10['arm'] == 'CONTROL'].sort_values(['fanout', 'seed'])['mean_gap'].values
            _, ci_lo, ci_hi = bootstrap_ci_mean_diff(c_vals, r_vals, n_boot=2000, seed=0, paired=True)
        else:
            diff_obs, p_perm, ci_lo, ci_hi = float('nan'), float('nan'), float('nan'), float('nan')

        ep0 = df_all[(df_all['explainer'] == exp) & (df_all['epoch'] == 0) & (df_all['arm'] == 'REPAIR')]['mean_gap'].mean()
        r10 = sub10[sub10['arm'] == 'REPAIR']['mean_gap'].mean()
        c10 = sub10[sub10['arm'] == 'CONTROL']['mean_gap'].mean()
        share_removed = float((ep0 - r10) / ep0) if ep0 > 1e-8 else float('nan')

        test_rows.append({
            'dataset': ds, 'explainer': exp, 'n_nodes': len(nodes),
            'mean_gap_ep0': float(ep0), 'mean_gap_repair_ep10': float(r10),
            'mean_gap_control_ep10': float(c10), 'control_minus_repair': diff_obs,
            'ci_lo': ci_lo, 'ci_hi': ci_hi, 'p_perm_1sided': p_perm,
            'share_initial_gap_removed': share_removed,
        })
        print(f"[Test B {ds}/{exp}] ep0={ep0:.4f} -> REPAIR={r10:.4f} vs CONTROL={c10:.4f} | "
              f"diff={diff_obs:.4f} [{ci_lo:.4f}, {ci_hi:.4f}], p_perm={p_perm:.4e}, removed={share_removed:.1%}")

    atomic_csv_save(pd.DataFrame(test_rows), os.path.join(out_dir, 'cell_hypothesis_tests.csv'))

    all_t = []
    for root, _, files in os.walk(args.output_root):
        if 'cell_hypothesis_tests.csv' in files:
            all_t.append(pd.read_csv(os.path.join(root, 'cell_hypothesis_tests.csv')))
    if all_t:
        comb = pd.concat(all_t, ignore_index=True)
        comb['p_holm'] = holm_adjust(comb['p_perm_1sided'].tolist())
        comb['pass_holm_0.05'] = [(not np.isnan(p)) and (p < 0.05) and (d > 0) for p, d in zip(comb['p_holm'], comb['control_minus_repair'])]
        atomic_csv_save(comb, os.path.join(args.output_root, 'holm_summary.csv'))
        print("\nTEST B HOLM SUMMARY:")
        print(comb.to_string(index=False))


if __name__ == '__main__':
    main()
