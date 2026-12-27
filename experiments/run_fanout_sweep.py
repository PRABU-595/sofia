import argparse
import csv
import itertools
import json
import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from explainers.gnn_explainer import get_gnn_explainer
from explainers.saliency_explainer import get_saliency_explainer
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled
from models.train import _is_full_neighborhood, train_full, train_sampled
from models.exact_full import ExactFullSAGE, predict_exact_full, train_exact_full

DEFAULT_CONFIGS = {
    'chameleon': 'configs/chameleon_aggressive.yaml',
    'tolokers': 'configs/tolokers_aggressive.yaml',
    'reddit': 'configs/reddit_aggressive.yaml',
}

DEFAULT_FULL_SEEDS = [100, 101, 102]
DEFAULT_SAMPLED_SEEDS = [200, 201, 202, 203, 204]
DEFAULT_FANOUTS = [[25, 25], [10, 10], [5, 5], [2, 2]]
AGGRESSIVENESS_MAP = {
    25: 0,
    10: 1,
    5: 2,
    2: 3,
}
TOP_K = 10
MIN_IN_DEGREE = 11
MAX_IN_DEGREE = 500


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(config_path: str) -> dict:
    with open('configs/base.yaml', 'r') as f:
        config = yaml.safe_load(f)
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            override = yaml.safe_load(f) or {}
        config = deep_update(config, override)
    return config


def build_unique_in_neighbors(edge_index: torch.Tensor, num_nodes: int) -> Dict[int, Set[int]]:
    """Map each node v to its set of unique direct in-neighbors (excluding self-loops)."""
    row, col = edge_index.cpu().numpy()
    in_adj: Dict[int, Set[int]] = defaultdict(set)
    for src, dst in zip(row, col):
        s = int(src)
        d = int(dst)
        if s != d:
            in_adj[d].add(s)
    # Ensure every node key exists if needed via .get()
    return in_adj


def evaluate_predictions(
    model: torch.nn.Module,
    data,
    mask: torch.Tensor,
    num_neighbors: List[int],
    batch_size: int = 512,
    compute_auc: bool = False,
) -> Tuple[torch.Tensor, float, float]:
    """Return full-node predicted class indices, test accuracy, and optional test ROC-AUC."""
    model.eval()
    device = next(model.parameters()).device
    preds = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    probs_pos = torch.zeros(data.num_nodes, dtype=torch.float32, device=device) if compute_auc else None

    if _is_full_neighborhood(num_neighbors):
        try:
            with torch.no_grad():
                logits = model(data.x, data.edge_index)
                probs = F.softmax(logits, dim=-1)
                preds = logits.argmax(dim=-1)
                if compute_auc:
                    if probs.shape[-1] == 2:
                        probs_pos = probs[:, 1]
                    else:
                        probs_pos = None
                y_true = data.y[mask].cpu().numpy()
                y_pred = preds[mask].cpu().numpy()
                acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else float('nan')
                auc = float('nan')
                if compute_auc and probs_pos is not None and len(np.unique(y_true)) == 2:
                    auc = float(roc_auc_score(y_true, probs_pos[mask].cpu().numpy()))
                return preds.cpu(), acc, auc
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index)
            bs = batch.batch_size
            n_ids = batch.n_id[:bs]
            preds[n_ids] = logits[:bs].argmax(dim=-1)
            if compute_auc and logits.shape[-1] == 2:
                probs_pos[n_ids] = F.softmax(logits[:bs], dim=-1)[:, 1]

    y_true = data.y[mask].cpu().numpy()
    y_pred = preds[mask].cpu().numpy()
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else float('nan')
    auc = float('nan')
    if compute_auc and probs_pos is not None and len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, probs_pos[mask].cpu().numpy()))
    return preds.cpu(), acc, auc


def cache_explanation_subgraphs(
    data,
    node_ids: Sequence[int],
    exp_fanout: List[int],
    cache_path: str,
    seed: int = 0,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Cache ONE 2-hop explanation subgraph structure (n_id, edge_index) per node on CPU
    and reuse it identically across all models and both explainers.
    Storing only n_id and edge_index avoids duplicating large feature matrices (e.g. Reddit) in RAM.
    """
    if os.path.exists(cache_path):
        print(f"Loading cached explanation subgraphs from {cache_path}...")
        return torch.load(cache_path, map_location='cpu')

    set_seed(seed)
    cpu_data = data.cpu() if data.x.is_cuda else data
    loader = NeighborLoader(
        cpu_data,
        num_neighbors=exp_fanout,
        batch_size=1,
        input_nodes=torch.tensor(list(node_ids), dtype=torch.long),
        shuffle=False,
        num_workers=0,
    )

    subgraphs: Dict[int, Dict[str, torch.Tensor]] = {}
    for batch in tqdm(loader, desc="Caching explanation subgraphs", leave=False):
        nid = int(batch.n_id[0].item())
        subgraphs[nid] = {
            'n_id': batch.n_id.cpu().contiguous(),
            'edge_index': batch.edge_index.cpu().contiguous(),
        }

    torch.save(subgraphs, cache_path)
    print(f"Cached {len(subgraphs)} explanation subgraphs -> {cache_path}")
    return subgraphs


class _LogSoftmaxWrapper(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.base_model(x, edge_index), dim=-1)


def explain_with_cached_subgraphs(
    model: torch.nn.Module,
    data_x_cpu: torch.Tensor,
    subgraphs: Dict[int, Dict[str, torch.Tensor]],
    node_ids: Sequence[int],
    explainer_type: str,
    explainer_epochs: int,
    explainer_lr: float,
    top_k: int = TOP_K,
    explainer_seed_base: int = 100000,
    desc: str = "Explaining",
) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    """
    Generate top-k direct in-neighbor explanations on the cached subgraph for each node.
    Resets RNG seed per node so every model sees identical explainer initialization.
    Returns (top_k_dict, available_in_degree_dict).
    """
    model.eval()
    device = next(model.parameters()).device
    wrapped = _LogSoftmaxWrapper(model)

    if explainer_type == 'saliency':
        explainer = get_saliency_explainer(wrapped)
    elif explainer_type == 'gnnexplainer':
        explainer = get_gnn_explainer(wrapped, epochs=explainer_epochs, lr=explainer_lr)
    else:
        raise ValueError(f"Unknown explainer type: {explainer_type}")

    top_k_map: Dict[int, List[int]] = {}
    avail_deg_map: Dict[int, int] = {}

    for nid in tqdm(node_ids, desc=desc, leave=False):
        nid_int = int(nid)
        sub = subgraphs[nid_int]
        n_id = sub['n_id']
        edge_index_cpu = sub['edge_index']

        # Identify unique direct in-neighbors of focal node (local index 0) in cached subgraph
        row_np, col_np = edge_index_cpu.numpy()
        n_id_np = n_id.numpy()
        direct_in_neighbors: Set[int] = set()
        for r_loc, c_loc in zip(row_np, col_np):
            if c_loc == 0 and r_loc != 0:
                src_orig = int(n_id_np[r_loc])
                if src_orig != nid_int:
                    direct_in_neighbors.add(src_orig)
        d_avail = len(direct_in_neighbors)
        if d_avail <= top_k:
            raise RuntimeError(
                f"Node {nid_int} has only {d_avail} direct in-neighbors in cached subgraph; "
                f"requires > {top_k} for chance-corrected agreement."
            )

        x_sub = data_x_cpu[n_id].to(device)
        edge_index_sub = edge_index_cpu.to(device)

        # Reset explainer seed per node
        set_seed(explainer_seed_base + nid_int)
        explanation = explainer(x_sub, edge_index_sub, index=0)
        edge_mask = explanation.edge_mask.detach().cpu()

        sorted_edges = torch.argsort(edge_mask, descending=True).numpy()
        top_neighbors: List[int] = []
        seen: Set[int] = set()
        for e_idx in sorted_edges:
            r_loc = int(row_np[e_idx])
            c_loc = int(col_np[e_idx])
            if c_loc == 0 and r_loc != 0:
                src_orig = int(n_id_np[r_loc])
                if src_orig != nid_int and src_orig not in seen:
                    seen.add(src_orig)
                    top_neighbors.append(src_orig)
                    if len(top_neighbors) == top_k:
                        break

        if len(top_neighbors) != top_k:
            raise RuntimeError(
                f"Node {nid_int} yielded {len(top_neighbors)} top neighbors instead of {top_k} "
                f"(available direct in-neighbors={d_avail})."
            )

        top_k_map[nid_int] = top_neighbors
        avail_deg_map[nid_int] = d_avail

    return top_k_map, avail_deg_map


def chance_corrected_agreement(set_a: Sequence[int], set_b: Sequence[int], d: int, k: int = TOP_K) -> float:
    """Compute A = (o/k - k/d) / (1 - k/d) for two size-k sets drawn from d in-neighbors."""
    if d <= k:
        raise ValueError(f"Chance-corrected agreement undefined for d={d} <= k={k}")
    o = len(set(set_a) & set(set_b))
    baseline = k / float(d)
    return float((o / float(k) - baseline) / (1.0 - baseline))


def jaccard_fixed_k(set_a: Sequence[int], set_b: Sequence[int], k: int = TOP_K) -> float:
    """Compute Jaccard similarity for two sets of size k."""
    o = len(set(set_a) & set(set_b))
    return float(o / float(2 * k - o))


def one_sided_spearman_perm_test(
    aggressiveness: np.ndarray,
    values: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    One-sided permutation test for H: Spearman(aggressiveness, values) > 0.
    Unit of analysis is the trained model (e.g., 20 models across 4 fan-out levels).
    Shuffles fan-out aggressiveness labels across models.
    """
    agg = np.asarray(aggressiveness, dtype=float)
    vals = np.asarray(values, dtype=float)
    if len(vals) < 4 or np.std(agg) == 0 or np.std(vals) == 0:
        return float('nan'), float('nan')

    rho_obs = float(spearmanr(agg, vals).statistic)
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_permutations):
        perm_agg = rng.permutation(agg)
        rho_null = float(spearmanr(perm_agg, vals).statistic)
        if rho_null >= rho_obs - 1e-12:
            ge_count += 1
    p_perm = float((ge_count + 1) / (n_permutations + 1))
    return rho_obs, p_perm


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: (np.isnan(kv[1]), kv[1]))
    adjusted = [float('nan')] * m
    running_max = 0.0
    valid_count = sum(1 for _, p in indexed if not np.isnan(p))
    rank = 0
    for orig_idx, p in indexed:
        if np.isnan(p):
            adjusted[orig_idx] = float('nan')
            continue
        adj = min(1.0, (valid_count - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
        rank += 1
    return adjusted


def parse_fanout_list(raw: str) -> List[List[int]]:
    fanouts: List[List[int]] = []
    for part in raw.split(','):
        part = part.strip()
        if not part:
            continue
        if 'x' in part:
            vals = [int(x) for x in part.split('x')]
        else:
            vals = [int(x) for x in part.split('-')]
        if len(vals) != 2:
            raise ValueError(f"Expected 2-layer fanout like 25x25 or 25-25, got '{part}'")
        fanouts.append(vals)
    return fanouts


def explain_resumable(cache, *a, **kw):
    """Load finished explanations if this model was already explained."""
    if cache and os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    out = explain_with_cached_subgraphs(*a, **kw)
    if cache:
        torch.save(out, cache + '.tmp')
        os.replace(cache + '.tmp', cache)
    return out


def fanout_label(fanout: List[int]) -> str:
    return f"{fanout[0]}x{fanout[1]}"


def aggressiveness_score(fanout: List[int]) -> int:
    if fanout[0] != fanout[1] or fanout[0] not in AGGRESSIVENESS_MAP:
        raise ValueError(f"Fanout {fanout} not in aggressiveness map {AGGRESSIVENESS_MAP}")
    return AGGRESSIVENESS_MAP[fanout[0]]


def update_holm_summary(output_root: str, alpha: float = 0.05) -> None:
    """Aggregate all cell_hypothesis_tests.csv files and apply Holm correction over the 6 cells."""
    rows = []
    for root, _, files in os.walk(output_root):
        if 'cell_hypothesis_tests.csv' in files:
            df = pd.read_csv(os.path.join(root, 'cell_hypothesis_tests.csv'))
            rows.append(df)
    if not rows:
        return

    combined = pd.concat(rows, ignore_index=True)
    combined['p_holm'] = float('nan')
    combined['pass_holm_0.05'] = False

    for hyp in ['H1', 'H2']:
        mask = combined['hypothesis'] == hyp
        p_vals = combined.loc[mask, 'p_perm_one_sided'].tolist()
        if p_vals:
            p_holm = holm_adjust(p_vals)
            combined.loc[mask, 'p_holm'] = p_holm
            rhos = combined.loc[mask, 'rho_obs'].values
            combined.loc[mask, 'pass_holm_0.05'] = [
                (not np.isnan(ph)) and (ph < alpha) and (not np.isnan(r)) and (r > 0)
                for ph, r in zip(p_holm, rhos)
            ]

    combined = combined.sort_values(['hypothesis', 'dataset', 'explainer']).reset_index(drop=True)
    summary_path = os.path.join(output_root, 'holm_summary.csv')
    combined.to_csv(summary_path, index=False)

    print("\n" + "=" * 90)
    print("HOLM-CORRECTED FAN-OUT SWEEP SUMMARY (alpha = 0.05, one-sided)")
    print("=" * 90)
    print(combined.to_string(index=False))

    expected_datasets = {'chameleon', 'tolokers', 'reddit'}
    expected_explainers = {'saliency', 'gnnexplainer'}
    present_cells = set(zip(combined['dataset'], combined['explainer']))
    all_six_present = all((d, e) in present_cells for d in expected_datasets for e in expected_explainers)

    if all_six_present:
        print("\n--- Final Verdict (requires BOTH explainers on >= 2 of 3 datasets) ---")
        for hyp in ['H1', 'H2']:
            sub = combined[combined['hypothesis'] == hyp]
            datasets_passing_both = []
            for ds in sorted(expected_datasets):
                ds_sub = sub[sub['dataset'] == ds]
                if len(ds_sub) == 2 and bool(ds_sub['pass_holm_0.05'].all()):
                    datasets_passing_both.append(ds)
            verdict = "SUPPORTED" if len(datasets_passing_both) >= 2 else "NOT SUPPORTED"
            print(f"{hyp}: {verdict} (datasets passing both explainers: {datasets_passing_both})")
    else:
        print(f"\nNote: {len(present_cells)}/6 cells present; Holm values above are provisional until all 6 cells finish.")
    print("=" * 90)


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Fan-Out Sweep (pre-specified in FANOUT_PLAN.md)")
    parser.add_argument('--dataset', type=str, required=True, choices=['chameleon', 'tolokers', 'reddit'])
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--explainers', type=str, default='saliency,gnnexplainer')
    parser.add_argument('--fanouts', type=str, default='25x25,10x10,5x5,2x2')
    parser.add_argument('--full-seeds', type=str, default='100,101,102')
    parser.add_argument('--sampled-seeds', type=str, default='200,201,202,203,204')
    parser.add_argument('--max-nodes', type=int, default=None, help='Override max selected nodes (default: 500, reddit 300)')
    parser.add_argument('--epochs', type=int, default=None, help='Override training epochs (same for all models)')
    parser.add_argument('--explainer-epochs', type=int, default=100)
    parser.add_argument('--n-permutations', type=int, default=10000)
    parser.add_argument('--output-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--node-seed', type=int, default=0)
    parser.add_argument('--skip-holm', action='store_true')
    args = parser.parse_args()

    dataset_name = args.dataset.lower()
    config_path = args.config or DEFAULT_CONFIGS[dataset_name]
    config = load_config(config_path)

    explainers = [e.strip().lower() for e in args.explainers.split(',') if e.strip()]
    fanouts = parse_fanout_list(args.fanouts)
    full_seeds = [int(s) for s in args.full_seeds.split(',') if s.strip()]
    sampled_seeds = [int(s) for s in args.sampled_seeds.split(',') if s.strip()]

    if len(full_seeds) < 2:
        raise ValueError("Need at least 2 full-model seeds to compute A_same.")

    max_nodes = args.max_nodes
    if max_nodes is None:
        max_nodes = 300 if dataset_name == 'reddit' else 500

    epochs = args.epochs if args.epochs is not None else int(config['model']['epochs'])
    hidden_dim = int(config['model']['hidden_dim'])
    num_layers = int(config['model']['num_layers'])
    dropout = float(config['model']['dropout'])
    lr = float(config['model']['lr'])
    full_fanout = [500, 500] if dataset_name == 'reddit' else [-1, -1]
    exp_fanout = [500, 500] if dataset_name == 'reddit' else [-1, -1]
    full_batch_size = int(config['model'].get('full_batch_size', config['sampling']['batch_size']))
    sampled_batch_size = int(config['sampling']['batch_size'])
    if dataset_name == 'reddit':
        sampled_batch_size = 256
    full_batch_size = sampled_batch_size
    explainer_lr = float(config['explainer'].get('lr', 0.01))
    compute_auc = (dataset_name == 'tolokers')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Dataset: {dataset_name} | Config: {config_path}")
    print(f"Full fanout: {full_fanout} | Full seeds: {full_seeds} | Sampled fanouts: {fanouts} | Sampled seeds: {sampled_seeds}")
    print(f"Epochs (all models): {epochs} | Explainers: {explainers} (epochs={args.explainer_epochs}) | Max nodes: {max_nodes}")

    ds_dir = os.path.join(args.output_root, dataset_name)
    models_dir = os.path.join(ds_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)

    loader = DatasetLoader(root='./data')
    bundle = loader.load(dataset_name)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    in_channels = data.num_features
    out_channels = int(data.y.max().item()) + 1

    # Unique in-neighbors (no self-loops) on original graph
    in_adj = build_unique_in_neighbors(data.edge_index, data.num_nodes)
    unique_in_deg = np.array([len(in_adj.get(i, set())) for i in range(data.num_nodes)], dtype=int)

    data_dev = data.to(device)
    test_mask_cpu = data.test_mask.cpu()
    if dataset_name == 'chameleon':
        test_mask_cpu = (data.train_mask | data.val_mask | data.test_mask).cpu()

    is_reddit = dataset_name == 'reddit'
    exact = ExactFullSAGE(data_dev.x, data_dev.edge_index) if is_reddit else None

    def exp_cache(label, seed, exp_type):
        return os.path.join(models_dir, f"exp_{label}_{seed}_{exp_type}.pt") if is_reddit else None

    # 1. Train ALL 3 full models fresh
    full_models: Dict[int, GNNFull] = {}
    full_preds: Dict[int, torch.Tensor] = {}
    model_metrics_rows = []

    for seed in full_seeds:
        print(f"\n[Full Model] Training fresh seed={seed} (fanout={full_fanout}, epochs={epochs})...")
        set_seed(seed)
        model = GNNFull(
            in_channels, hidden_dim, out_channels,
            num_layers=num_layers, dropout=dropout, seed=seed,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        # Same batch size, epochs and steps as sampled models: only fan-out differs
        ckpt_path = os.path.join(models_dir, f"full_seed_{seed}.pt")
        if is_reddit:
            if os.path.exists(ckpt_path):
                print(f"  Resuming from {ckpt_path}")
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
            else:
                model = train_exact_full(model, exact, data_dev.y, data_dev.train_mask,
                                         opt, sampled_batch_size, epochs)
            preds = predict_exact_full(model, exact)
            tm = data_dev.test_mask
            acc, auc = float((preds[tm] == data_dev.y[tm]).float().mean()), float('nan')
            preds = preds.cpu()
        else:
            model = train_sampled(
                model, data_dev, opt,
                fanout=full_fanout, batch_size=sampled_batch_size, epochs=epochs,
            )
            preds, acc, auc = evaluate_predictions(
                model, data_dev, data_dev.test_mask,
                num_neighbors=full_fanout, batch_size=full_batch_size,
                compute_auc=compute_auc,
            )
        print(f"  Full seed={seed}: test_acc={acc:.4f}" + (f", test_roc_auc={auc:.4f}" if compute_auc else ""))
        ckpt_path = os.path.join(models_dir, f"full_seed_{seed}.pt")
        torch.save(model.state_dict(), ckpt_path)
        full_models[seed] = model
        full_preds[seed] = preds
        model_metrics_rows.append({
            'dataset': dataset_name,
            'model_type': 'full',
            'fanout': fanout_label(full_fanout),
            'aggressiveness': -1,
            'seed': seed,
            'test_acc': acc,
            'test_roc_auc': auc,
        })

    del exact
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Select nodes: test mask, 11-500 unique in-neighbors (no self-loops), correct in ALL full models
    y_cpu = data.y.cpu()
    all_full_correct = torch.ones(data.num_nodes, dtype=torch.bool)
    for seed in full_seeds:
        all_full_correct &= (full_preds[seed] == y_cpu)

    deg_tensor = torch.from_numpy(unique_in_deg)
    eligible_mask = test_mask_cpu & (deg_tensor >= MIN_IN_DEGREE) & (deg_tensor <= MAX_IN_DEGREE) & all_full_correct
    eligible_ids = eligible_mask.nonzero(as_tuple=True)[0].numpy()
    print(f"\nEligible test nodes (in-deg {MIN_IN_DEGREE}-{MAX_IN_DEGREE}, correct in all {len(full_seeds)} full models): {len(eligible_ids)}")
    if len(eligible_ids) == 0:
        raise RuntimeError(f"Zero eligible nodes found on {dataset_name}.")

    rng = np.random.default_rng(args.node_seed)
    n_select = min(max_nodes, len(eligible_ids))
    selected_nodes = np.sort(rng.choice(eligible_ids, size=n_select, replace=False)).tolist()
    print(f"Selected {len(selected_nodes)} nodes (seed={args.node_seed}) — reused identically across all fanouts and explainers.")

    nodes_csv = os.path.join(ds_dir, 'selected_nodes.csv')
    pd.DataFrame({
        'node_id': selected_nodes,
        'unique_in_degree': [int(unique_in_deg[nid]) for nid in selected_nodes],
        'homophily': [float(bundle.homophily_per_node[nid].item()) for nid in selected_nodes],
    }).to_csv(nodes_csv, index=False)

    # 3. Cache ONE explanation subgraph per selected node on CPU
    subgraph_cache_path = os.path.join(ds_dir, 'explanation_subgraphs.pt')
    subgraphs = cache_explanation_subgraphs(
        data_dev.cpu(), selected_nodes, exp_fanout=exp_fanout,
        cache_path=subgraph_cache_path, seed=args.node_seed,
    )
    # Re-ensure data_dev is on device after .cpu()
    data_dev = data_dev.to(device)

    # 4. Explain full models for each explainer & compute A_same, J_same per node
    full_explanations: Dict[str, Dict[int, Dict[int, List[int]]]] = {e: {} for e in explainers}
    avail_in_deg_ref: Optional[Dict[int, int]] = None
    a_same_map: Dict[str, Dict[int, float]] = {}
    j_same_map: Dict[str, Dict[int, float]] = {}

    full_pairs = list(itertools.combinations(full_seeds, 2))
    for exp_type in explainers:
        print(f"\n[Explaining Full Models] explainer={exp_type} ({len(full_seeds)} models x {len(selected_nodes)} nodes)")
        for seed in full_seeds:
            top_map, d_map = explain_resumable(
                exp_cache('full', seed, exp_type),
                full_models[seed], data_x_cpu, subgraphs, selected_nodes,
                explainer_type=exp_type, explainer_epochs=args.explainer_epochs,
                explainer_lr=explainer_lr, top_k=TOP_K,
                desc=f"Full seed={seed} ({exp_type})",
            )
            full_explanations[exp_type][seed] = top_map
            if avail_in_deg_ref is None:
                avail_in_deg_ref = d_map
            else:
                for nid in selected_nodes:
                    assert avail_in_deg_ref[nid] == d_map[nid], f"Subgraph degree mismatch on node {nid}"

        a_same_map[exp_type] = {}
        j_same_map[exp_type] = {}
        for nid in selected_nodes:
            d = avail_in_deg_ref[nid]
            a_vals = [
                chance_corrected_agreement(
                    full_explanations[exp_type][s1][nid],
                    full_explanations[exp_type][s2][nid],
                    d=d, k=TOP_K,
                )
                for s1, s2 in full_pairs
            ]
            j_vals = [
                jaccard_fixed_k(
                    full_explanations[exp_type][s1][nid],
                    full_explanations[exp_type][s2][nid],
                    k=TOP_K,
                )
                for s1, s2 in full_pairs
            ]
            a_same_map[exp_type][nid] = float(np.mean(a_vals))
            j_same_map[exp_type][nid] = float(np.mean(j_vals))

    # Free full models from GPU after caching their explanations
    for m in full_models.values():
        del m
    full_models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Train ALL sampled models fresh across fanouts & seeds, evaluate & explain both explainers
    raw_rows: Dict[str, List[dict]] = {e: [] for e in explainers}
    model_rows: Dict[str, List[dict]] = {e: [] for e in explainers}

    for fanout in fanouts:
        f_label = fanout_label(fanout)
        agg_level = aggressiveness_score(fanout)
        for seed in sampled_seeds:
            print(f"\n[Sampled Model] fanout={f_label} (agg={agg_level}), seed={seed}, epochs={epochs}...")
            set_seed(seed)
            model = GNNSampled(
                in_channels, hidden_dim, out_channels,
                num_layers=num_layers, dropout=dropout, seed=seed,
            ).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            ckpt_path = os.path.join(models_dir, f"sampled_{f_label}_seed_{seed}.pt")
            if is_reddit and os.path.exists(ckpt_path):
                print(f"  Resuming from {ckpt_path}")
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
            else:
                model = train_sampled(
                    model, data_dev, opt,
                    fanout=fanout, batch_size=sampled_batch_size, epochs=epochs,
                )
                torch.save(model.state_dict(), ckpt_path)
            _, acc, auc = evaluate_predictions(
                model, data_dev, data_dev.test_mask,
                num_neighbors=fanout, batch_size=sampled_batch_size,
                compute_auc=compute_auc,
            )
            print(f"  Sampled {f_label} seed={seed}: test_acc={acc:.4f}" + (f", test_roc_auc={auc:.4f}" if compute_auc else ""))
            ckpt_path = os.path.join(models_dir, f"sampled_{f_label}_seed_{seed}.pt")
            torch.save(model.state_dict(), ckpt_path)
            model_metrics_rows.append({
                'dataset': dataset_name,
                'model_type': 'sampled',
                'fanout': f_label,
                'aggressiveness': agg_level,
                'seed': seed,
                'test_acc': acc,
                'test_roc_auc': auc,
            })

            for exp_type in explainers:
                s_map, d_map = explain_resumable(
                    exp_cache(f_label, seed, exp_type),
                    model, data_x_cpu, subgraphs, selected_nodes,
                    explainer_type=exp_type, explainer_epochs=args.explainer_epochs,
                    explainer_lr=explainer_lr, top_k=TOP_K,
                    desc=f"{f_label} seed={seed} ({exp_type})",
                )
                gaps = []
                a_sames = []
                a_crosses = []
                sofias = []
                degs = []

                for nid in selected_nodes:
                    d = d_map[nid]
                    deg_orig = int(unique_in_deg[nid])
                    a_s = a_same_map[exp_type][nid]
                    j_s = j_same_map[exp_type][nid]
                    a_c_vals = [
                        chance_corrected_agreement(
                            full_explanations[exp_type][fs][nid],
                            s_map[nid],
                            d=d, k=TOP_K,
                        )
                        for fs in full_seeds
                    ]
                    j_c_vals = [
                        jaccard_fixed_k(
                            full_explanations[exp_type][fs][nid],
                            s_map[nid],
                            k=TOP_K,
                        )
                        for fs in full_seeds
                    ]
                    a_c = float(np.mean(a_c_vals))
                    j_c = float(np.mean(j_c_vals))
                    gap = a_s - a_c
                    sofia = float((j_s - j_c) / j_s) if j_s >= 0.10 else float('nan')

                    raw_rows[exp_type].append({
                        'dataset': dataset_name,
                        'explainer': exp_type,
                        'fanout': f_label,
                        'aggressiveness': agg_level,
                        'seed': seed,
                        'node_id': nid,
                        'degree': deg_orig,
                        'd_subgraph': d,
                        'a_same': a_s,
                        'a_cross': a_c,
                        'gap': gap,
                        'j_same': j_s,
                        'j_cross': j_c,
                        'sofia': sofia,
                    })
                    gaps.append(gap)
                    a_sames.append(a_s)
                    a_crosses.append(a_c)
                    sofias.append(sofia)
                    degs.append(deg_orig)

                gaps_arr = np.asarray(gaps, dtype=float)
                degs_arr = np.asarray(degs, dtype=float)
                sofia_arr = np.asarray(sofias, dtype=float)
                sofia_valid = sofia_arr[~np.isnan(sofia_arr)]

                if np.std(gaps_arr) > 0 and np.std(degs_arr) > 0:
                    rho_deg_gap = float(spearmanr(degs_arr, gaps_arr).statistic)
                else:
                    rho_deg_gap = float('nan')

                model_rows[exp_type].append({
                    'dataset': dataset_name,
                    'explainer': exp_type,
                    'fanout': f_label,
                    'aggressiveness': agg_level,
                    'seed': seed,
                    'n_nodes': len(selected_nodes),
                    'mean_a_same': float(np.mean(a_sames)),
                    'mean_a_cross': float(np.mean(a_crosses)),
                    'mean_gap': float(np.mean(gaps_arr)),
                    'std_gap': float(np.std(gaps_arr, ddof=1)) if len(gaps_arr) > 1 else 0.0,
                    'rho_deg_gap': rho_deg_gap,
                    'mean_sofia': float(np.mean(sofia_valid)) if len(sofia_valid) > 0 else float('nan'),
                    'median_sofia': float(np.median(sofia_valid)) if len(sofia_valid) > 0 else float('nan'),
                    'n_sofia_valid': int(len(sofia_valid)),
                    'test_acc': acc,
                    'test_roc_auc': auc,
                })

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pd.DataFrame(model_metrics_rows).to_csv(os.path.join(ds_dir, 'models_metrics.csv'), index=False)

    # 6. Write per-explainer outputs & run model-level permutation tests (H1 & H2)
    for exp_type in explainers:
        exp_dir = os.path.join(ds_dir, f"explainer_{exp_type}")
        os.makedirs(exp_dir, exist_ok=True)

        df_raw = pd.DataFrame(raw_rows[exp_type])
        df_model = pd.DataFrame(model_rows[exp_type])
        df_raw.to_csv(os.path.join(exp_dir, 'raw_node_model_metrics.csv'), index=False)
        df_model.to_csv(os.path.join(exp_dir, 'model_level_summary.csv'), index=False)

        # Fan-out level summary (mean & SD across seeds)
        df_fanout = (
            df_model.groupby(['dataset', 'explainer', 'fanout', 'aggressiveness'], as_index=False)
            .agg(
                n_models=('seed', 'count'),
                mean_gap=('mean_gap', 'mean'),
                sd_gap=('mean_gap', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
                mean_rho_deg_gap=('rho_deg_gap', 'mean'),
                sd_rho_deg_gap=('rho_deg_gap', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
                mean_sofia=('mean_sofia', 'mean'),
                sd_sofia=('mean_sofia', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
                mean_acc=('test_acc', 'mean'),
                sd_acc=('test_acc', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
                mean_roc_auc=('test_roc_auc', 'mean'),
                sd_roc_auc=('test_roc_auc', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            )
            .sort_values('aggressiveness')
        )
        df_fanout.to_csv(os.path.join(exp_dir, 'fanout_level_summary.csv'), index=False)

        agg_vec = df_model['aggressiveness'].values
        h1_rho, h1_p = one_sided_spearman_perm_test(
            agg_vec, df_model['mean_gap'].values,
            n_permutations=args.n_permutations, seed=42,
        )
        h2_rho, h2_p = one_sided_spearman_perm_test(
            agg_vec, df_model['rho_deg_gap'].values,
            n_permutations=args.n_permutations, seed=43,
        )

        df_tests = pd.DataFrame([
            {
                'dataset': dataset_name,
                'explainer': exp_type,
                'hypothesis': 'H1',
                'n_models': len(df_model),
                'n_nodes': len(selected_nodes),
                'rho_obs': h1_rho,
                'p_perm_one_sided': h1_p,
                'n_permutations': args.n_permutations,
            },
            {
                'dataset': dataset_name,
                'explainer': exp_type,
                'hypothesis': 'H2',
                'n_models': len(df_model),
                'n_nodes': len(selected_nodes),
                'rho_obs': h2_rho,
                'p_perm_one_sided': h2_p,
                'n_permutations': args.n_permutations,
            },
        ])
        df_tests.to_csv(os.path.join(exp_dir, 'cell_hypothesis_tests.csv'), index=False)

        print("\n" + "=" * 80)
        print(f"FAN-OUT SWEEP CELL SUMMARY: {dataset_name} / {exp_type} (n_nodes={len(selected_nodes)}, n_models={len(df_model)})")
        print("=" * 80)
        print(df_fanout[['fanout', 'aggressiveness', 'n_models', 'mean_gap', 'sd_gap', 'mean_rho_deg_gap', 'mean_sofia', 'mean_acc', 'mean_roc_auc']].to_string(index=False))
        print(f"\nH1 (gap grows as fan-out shrinks):    rho={h1_rho:.4f}, p_perm_1sided={h1_p:.4e}")
        print(f"H2 (degree slope grows as fan-out shrinks): rho={h2_rho:.4f}, p_perm_1sided={h2_p:.4e}")
        print("=" * 80)

    if not args.skip_holm:
        update_holm_summary(args.output_root)


if __name__ == '__main__':
    main()
