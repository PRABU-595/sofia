"""Test D (Generality: D1 GAT & D3 Edge Dropping) from TESTS_PLAN.md.

Datasets: chameleon, tolokers.
8 partial models per level (seeds 200-207).
D1: 2-layer GAT, hidden 64, 1 head, add_self_loops=False, linear skip connection.
D3: GraphSAGE with full neighborhood per batch + edge keep probability q in [0.75, 0.50, 0.25, 0.10].
"""
import argparse
import os
import sys
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GATConv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from experiments.common_tests import (
    SWEEP_FANOUTS,
    SWEEP_FULL_SEEDS,
    atomic_csv_save,
    atomic_torch_save,
    bootstrap_ci_mean_diff,
    build_unique_in_neighbors,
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
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled
from models.train import train_sampled

PARTIAL_SEEDS = list(range(200, 208))  # 8 seeds: 200..207
DROP_QS = [0.75, 0.50, 0.25, 0.10]


class SkipGAT2Layer(torch.nn.Module):
    """2-layer GAT, hidden 64, 1 head, add_self_loops=False, linear skip from each layer's input."""
    def __init__(self, in_c: int, hidden_c: int, out_c: int, dropout: float = 0.5, seed: int = 42):
        super().__init__()
        set_seed(seed)
        self.gat1 = GATConv(in_c, hidden_c, heads=1, concat=False, add_self_loops=False)
        self.skip1 = torch.nn.Linear(in_c, hidden_c)
        self.gat2 = GATConv(hidden_c, out_c, heads=1, concat=False, add_self_loops=False)
        self.skip2 = torch.nn.Linear(hidden_c, out_c)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.gat1(x, edge_index) + self.skip1(x)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        out = self.gat2(h, edge_index) + self.skip2(h)
        return out


def train_edge_drop_sage(model, data, opt, keep_q: float, batch_size: int, epochs: int, seed: int):
    set_seed(seed)
    device = next(model.parameters()).device
    loader = NeighborLoader(
        data, num_neighbors=[-1, -1], batch_size=batch_size,
        input_nodes=data.train_mask, shuffle=True, num_workers=0,
    )
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(device)
            n_e = batch.edge_index.size(1)
            if n_e > 0:
                mask = torch.rand(n_e, device=device) < keep_q
                ei = batch.edge_index[:, mask]
            else:
                ei = batch.edge_index
            opt.zero_grad()
            out = model(batch.x, ei)
            bs = batch.batch_size
            loss = F.cross_entropy(out[:bs], batch.y[:bs])
            loss.backward()
            opt.step()
    model.eval()
    return model


def one_sided_spearman_perm(agg: np.ndarray, vals: np.ndarray, n_perm: int = 10000, seed: int = 42):
    rho_obs = float(spearmanr(agg, vals).statistic)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        if float(spearmanr(rng.permutation(agg), vals).statistic) >= rho_obs - 1e-12:
            ge += 1
    return rho_obs, float((ge + 1) / (n_perm + 1))


def run_unit_tests() -> None:
    print("Running Test D unit tests...")
    m = SkipGAT2Layer(8, 64, 3, dropout=0.5, seed=0)
    x = torch.randn(10, 8)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    out = m(x, ei)
    assert out.shape == (10, 3) and m.gat1.add_self_loops is False and m.gat2.add_self_loops is False
    print("  [PASS] SkipGAT2Layer shape & add_self_loops=False verified.")
    print("ALL TEST D UNIT TESTS PASSED!")


def run_setting(args, ds: str, setting: str, expl_list: List[str], out_dir: str) -> None:
    hp = dataset_hparams(ds)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = DatasetLoader(root='./data').load(ds)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    in_c, out_c = data.num_features, int(data.y.max().item()) + 1
    in_adj = build_unique_in_neighbors(data.edge_index)
    data_dev = data.to(device)
    majority_acc = float(torch.bincount(data.y[data.test_mask].cpu()).max().item() / int(data.test_mask.sum().item()))

    cache_dir = os.path.join(out_dir, setting, 'cache', ds)
    os.makedirs(cache_dir, exist_ok=True)
    seeds = [PARTIAL_SEEDS[0]] if args.smoke_test else PARTIAL_SEEDS

    # Full models & node selection
    full_models, full_accs, full_aucs = [], [], []
    all_correct = torch.ones(data.num_nodes, dtype=torch.bool)
    uninformative = False

    if setting == 'D1_GAT':
        for s in SWEEP_FULL_SEEDS:
            ckpt = os.path.join(cache_dir, f'full_gat_{s}.pt')
            m = SkipGAT2Layer(in_c, hp['hidden_dim'], out_c, dropout=hp['dropout'], seed=s).to(device)
            if os.path.exists(ckpt):
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            else:
                set_seed(s)
                opt = torch.optim.Adam(m.parameters(), lr=hp['lr'])
                m = train_sampled(m, data_dev, opt, fanout=[-1, -1], batch_size=hp['batch_size'], epochs=hp['epochs'])
                atomic_torch_save(m.state_dict(), ckpt)
            acc, auc = eval_full_inference(m, data_dev, data_dev.test_mask, compute_auc=hp['compute_auc'])
            full_accs.append(acc); full_aucs.append(auc)
            if acc <= majority_acc or (ds == 'tolokers' and auc < 0.6):
                uninformative = True
            with torch.no_grad():
                all_correct &= (m(data_dev.x, data_dev.edge_index).argmax(dim=-1).cpu() == data.y.cpu())
            full_models.append(m)

        split_mask = (data.train_mask | data.val_mask | data.test_mask).cpu() if ds == 'chameleon' else data.test_mask.cpu()
        deg_t = torch.tensor([len(in_adj.get(i, [])) for i in range(data.num_nodes)])
        elig = (split_mask & (deg_t >= 11) & (deg_t <= 500) & all_correct).nonzero(as_tuple=True)[0].numpy()
        n_sel = min(10 if args.smoke_test else 500, len(elig))
        nodes = np.sort(np.random.default_rng(0).choice(elig, size=n_sel, replace=False)).tolist()
        subgraphs = load_or_cache_subgraphs(args.sweep_root, ds, data.cpu(), nodes, [-1, -1], os.path.join(cache_dir, 'subgraphs.pt'), seed=0)
        levels_spec = [(f'{f[0]}x{f[1]}', lvl, f) for lvl, f in enumerate(SWEEP_FANOUTS)]
    else:  # D3_EDGEDROP
        for s in SWEEP_FULL_SEEDS:
            ckpt = os.path.join(args.sweep_root, ds, 'models', f'full_seed_{s}.pt')
            m = GNNFull(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            acc, auc = eval_full_inference(m, data_dev, data_dev.test_mask, compute_auc=hp['compute_auc'])
            full_accs.append(acc); full_aucs.append(auc)
            if acc <= majority_acc or (ds == 'tolokers' and auc < 0.6):
                uninformative = True
            full_models.append(m)
        nodes = load_sweep_nodes(args.sweep_root, ds, max_nodes=(10 if args.smoke_test else None))
        subgraphs = load_or_cache_subgraphs(args.sweep_root, ds, data.cpu(), nodes, [-1, -1], os.path.join(cache_dir, 'subgraphs.pt'), seed=0)
        levels_spec = [(f'q{q:.2f}', lvl, q) for lvl, q in enumerate(DROP_QS)]

    atomic_csv_save(pd.DataFrame({'node_id': nodes, 'unique_in_degree': [len(in_adj[v]) for v in nodes]}),
                    os.path.join(out_dir, setting, f'{ds}_nodes.csv'))
    data_dev = data_dev.to(device)
    full_top = {e: [] for e in expl_list}
    within_ff = {}
    deg_map_ref = None
    for exp in expl_list:
        for i, s in enumerate(SWEEP_FULL_SEEDS):
            _, tk, dm = explain_cached(
                os.path.join(cache_dir, f'full_{s}_{exp}.pt'),
                full_models[i], data_x_cpu, subgraphs, nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                desc=f'{setting} Full-{s} ({exp})',
            )
            full_top[exp].append(tk)
            if deg_map_ref is None:
                deg_map_ref = dm
        within_ff[exp] = mean_pairwise_within(full_top[exp], nodes, deg_map_ref)
    for m in full_models:
        del m

    mdl_rows = []
    for lvl_label, lvl_idx, lvl_param in levels_spec:
        for s in seeds:
            ckpt = os.path.join(cache_dir, f'partial_{lvl_label}_{s}.pt')
            if setting == 'D1_GAT':
                m = SkipGAT2Layer(in_c, hp['hidden_dim'], out_c, dropout=hp['dropout'], seed=s).to(device)
            else:
                m = GNNSampled(in_c, hp['hidden_dim'], out_c, num_layers=hp['num_layers'], dropout=hp['dropout'], seed=s).to(device)
            if os.path.exists(ckpt):
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            else:
                set_seed(s)
                opt = torch.optim.Adam(m.parameters(), lr=hp['lr'])
                if setting == 'D1_GAT':
                    m = train_sampled(m, data_dev, opt, fanout=lvl_param, batch_size=hp['batch_size'], epochs=hp['epochs'])
                else:
                    m = train_edge_drop_sage(m, data_dev, opt, keep_q=lvl_param, batch_size=hp['batch_size'], epochs=hp['epochs'], seed=s)
                atomic_torch_save(m.state_dict(), ckpt)
            acc, auc = eval_full_inference(m, data_dev, data_dev.test_mask, compute_auc=hp['compute_auc'])
            for exp in expl_list:
                _, tk, _ = explain_cached(
                    os.path.join(cache_dir, f'exp_{lvl_label}_{s}_{exp}.pt'),
                    m, data_x_cpu, subgraphs, nodes, exp, args.explainer_epochs, hp['explainer_lr'],
                    desc=f'{setting} {lvl_label}-{s} ({exp})',
                )
                fs = mean_pairwise_between(full_top[exp], [tk], nodes, deg_map_ref)
                mg = float(np.mean([within_ff[exp][v] - fs[v] for v in nodes]))
                mdl_rows.append({
                    'dataset': ds, 'setting': setting, 'explainer': exp, 'level_label': lvl_label,
                    'aggressiveness': lvl_idx, 'seed': s, 'mean_gap': mg, 'full_inf_acc': acc, 'full_inf_roc_auc': auc,
                })
            del m

    df_m = pd.DataFrame(mdl_rows)
    atomic_csv_save(df_m, os.path.join(out_dir, setting, f'{ds}_model_level.csv'))
    df_sum = df_m.groupby(['dataset', 'setting', 'explainer', 'level_label', 'aggressiveness'], as_index=False).agg(
        n_models=('seed', 'count'), mean_gap=('mean_gap', 'mean'),
        sd_gap=('mean_gap', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        mean_acc=('full_inf_acc', 'mean'), mean_roc_auc=('full_inf_roc_auc', 'mean'),
    ).sort_values(['explainer', 'aggressiveness'])
    atomic_csv_save(df_sum, os.path.join(out_dir, setting, f'{ds}_level_summary.csv'))

    t_rows = []
    for exp in expl_list:
        sub = df_m[df_m['explainer'] == exp]
        if len(sub) >= 4:
            rho, p = one_sided_spearman_perm(sub['aggressiveness'].values, sub['mean_gap'].values, n_perm=args.n_permutations, seed=42)
        else:
            rho, p = float('nan'), float('nan')
        lo_v = sub[sub['aggressiveness'] == 0]['mean_gap'].values
        hi_v = sub[sub['aggressiveness'] == 3]['mean_gap'].values
        rise = bootstrap_ci_mean_diff(hi_v, lo_v) if len(hi_v) > 1 else (float('nan'),) * 3
        t_rows.append({
            'rise': rise[0], 'rise_ci_lo': rise[1], 'rise_ci_hi': rise[2],
            'dataset': ds, 'setting': setting, 'explainer': exp, 'n_nodes': len(nodes),
            'n_models': len(sub), 'full_acc_mean': float(np.mean(full_accs)),
            'full_auc_mean': float(np.nanmean(full_aucs)) if ds == 'tolokers' else float('nan'),
            'majority_acc': majority_acc, 'uninformative': uninformative,
            'rho_obs': rho, 'p_perm_1sided': p,
        })
        print(f"[Test D {setting}/{ds}/{exp}] rho={rho:.4f}, p_perm={p:.4e}, uninformative={uninformative}")
    atomic_csv_save(pd.DataFrame(t_rows), os.path.join(out_dir, setting, f'{ds}_cell_tests.csv'))


def main() -> None:
    parser = argparse.ArgumentParser(description="SOFIA Test D: Generality (D1 GAT, D3 Edge Drop)")
    parser.add_argument('--dataset', type=str, default='chameleon', choices=['chameleon', 'tolokers'])
    parser.add_argument('--settings', type=str, default='D1_GAT,D3_EDGEDROP')
    parser.add_argument('--explainers', type=str, default='saliency,gnnexplainer')
    parser.add_argument('--sweep-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--output-root', type=str, default='outputs/tests/test_d')
    parser.add_argument('--explainer-epochs', type=int, default=100)
    parser.add_argument('--n-permutations', type=int, default=10000)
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

    expl_list = [e.strip().lower() for e in args.explainers.split(',') if e.strip()]
    for st in [s.strip() for s in args.settings.split(',') if s.strip()]:
        run_setting(args, args.dataset.lower(), st, expl_list, args.output_root)

    # Update Holm across all completed Test D cells (separately per setting or over 8 cells)
    all_t = []
    for root, _, files in os.walk(args.output_root):
        for fn in files:
            if fn.endswith('_cell_tests.csv'):
                all_t.append(pd.read_csv(os.path.join(root, fn)))
    if all_t:
        comb = pd.concat(all_t, ignore_index=True)
        comb['p_holm'] = holm_adjust(comb['p_perm_1sided'].tolist())
        comb['pass_holm_0.05'] = [
            (not u) and (not np.isnan(p)) and (p < 0.05) and (r > 0)
            for u, p, r in zip(comb['uninformative'], comb['p_holm'], comb['rho_obs'])
        ]
        atomic_csv_save(comb, os.path.join(args.output_root, 'holm_summary.csv'))
        print("\nTEST D HOLM SUMMARY (over all present cells, target 8):")
        print(comb.to_string(index=False))


if __name__ == '__main__':
    main()
