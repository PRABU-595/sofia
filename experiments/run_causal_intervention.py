import argparse
import copy
import os
import pickle
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

from data.dataset_loader import DatasetLoader
from explainers.explanation_runner import ExplanationRunner
from metrics.agreement import compute_jaccard
from models.gnn_full import GNNFull
from models.train import train_full


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _remove_target_incoming_edges(data, blocked_map: dict):
    """Return a shallow copy of data with incoming edges (u -> v) in blocked_map[v] removed."""
    row, col = data.edge_index.cpu().numpy()
    keep_mask = np.ones(len(row), dtype=bool)
    for idx in range(len(row)):
        v = int(col[idx])
        if v in blocked_map and int(row[idx]) in blocked_map[v]:
            keep_mask[idx] = False
    new_data = copy.copy(data)
    new_data.edge_index = data.edge_index[:, torch.from_numpy(keep_mask).to(data.edge_index.device)]
    return new_data


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def _degree_stratified_paired_perm_test(
    drift_a: np.ndarray,
    drift_b: np.ndarray,
    degrees: np.ndarray,
    n_permutations: int = 10000,
    n_strata: int = 5,
    seed: int = 42,
):
    """
    Degree-stratified paired sign-flip permutation test comparing drift_a vs drift_b.
    Under the null, condition assignment within each node is exchangeable.
    """
    delta = drift_a - drift_b
    obs_mean = float(np.mean(delta))
    obs_median = float(np.median(delta))

    rng = np.random.default_rng(seed)
    try:
        strata = pd.qcut(pd.Series(degrees).rank(method='first'), q=n_strata, labels=False).values
    except ValueError:
        strata = np.zeros(len(degrees), dtype=int)

    strata_indices = [np.where(strata == s)[0] for s in np.unique(strata)]
    null_means = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        perm_delta = delta.copy()
        for idxs in strata_indices:
            signs = rng.choice([-1.0, 1.0], size=len(idxs))
            perm_delta[idxs] = delta[idxs] * signs
        null_means[i] = np.mean(perm_delta)

    p_perm = float((1.0 + np.sum(np.abs(null_means) >= abs(obs_mean))) / (n_permutations + 1.0))
    return obs_mean, obs_median, p_perm


def main():
    parser = argparse.ArgumentParser(description="Causal Intervention: Top-k Influential vs Next-k Matched-Prominence Exclusion")
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--explainer', type=str, default='saliency')
    parser.add_argument('--k', type=int, default=3, help='Max neighbors to force-exclude per arm')
    parser.add_argument('--n-seeds', type=int, default=3, help='Number of training seeds per arm')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-permutations', type=int, default=10000)
    args = parser.parse_args()

    set_seed(args.seed)

    with open('configs/base.yaml', 'r') as f:
        config = yaml.safe_load(f)
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            dataset_config = yaml.safe_load(f)
            for k, v in dataset_config.items():
                if k in config and isinstance(v, dict):
                    config[k].update(v)
                else:
                    config[k] = v

    config['explainer']['type'] = args.explainer
    num_layers = config['model'].get('num_layers', 2)
    full_fanout = config['model'].get('full_fanout', [-1] * num_layers)
    full_batch_size = config['model'].get('full_batch_size', config['sampling'].get('batch_size', 512))

    base_output_dir = os.path.join(config['experiment']['output_dir'], args.dataset)
    models_dir = os.path.join(base_output_dir, 'models')
    exp_output_dir = os.path.join(base_output_dir, f"explainer_{args.explainer}")
    os.makedirs(os.path.join(exp_output_dir, 'metrics'), exist_ok=True)

    loader = DatasetLoader(root='./data')
    bundle = loader.load(args.dataset)
    data = bundle.data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    in_channels = data.x.shape[1]
    out_channels = int(data.y.max()) + 1

    model_path = os.path.join(models_dir, 'gnn_full.pt')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained full model not found at {model_path}.")

    exp_full_path = os.path.join(exp_output_dir, 'explanations', 'explanations_full.pkl')
    if not os.path.exists(exp_full_path):
        raise FileNotFoundError(f"Full explanations not found at {exp_full_path}.")
    with open(exp_full_path, 'rb') as f:
        exp_full = pickle.load(f)

    # Build true 1-hop incoming adjacency
    full_adj_set = defaultdict(set)
    row, col = data.edge_index.cpu().numpy()
    for r, c in zip(row, col):
        full_adj_set[int(c)].add(int(r))

    # Fix #1a: Matched-prominence arms (ranks 1..k vs ranks k+1..2k)
    blocked_top = {}
    blocked_next = {}
    analyzed_nodes = []

    for v, top_list in sorted(exp_full.items()):
        nbrs_set = full_adj_set.get(v, set())
        eligible_top = [u for u in top_list if u in nbrs_set]
        # Need at least 2*k_v + 1 eligible ranked neighbors so residual set is non-empty
        k_v = min(args.k, (len(eligible_top) - 1) // 2)
        if k_v < 1:
            continue

        blocked_top[v] = set(eligible_top[:k_v])
        blocked_next[v] = set(eligible_top[k_v:2 * k_v])
        analyzed_nodes.append(v)

    if len(analyzed_nodes) < 30:
        raise RuntimeError(f"Too few eligible nodes ({len(analyzed_nodes)}) for matched-prominence causal intervention.")

    print(
        f"Causal Intervention on {args.dataset} ({args.explainer}): "
        f"{len(analyzed_nodes)} nodes, k_max={args.k}, n_seeds={args.n_seeds}, full-neighborhood training"
    )

    data_top = _remove_target_incoming_edges(data, blocked_top)
    data_next = _remove_target_incoming_edges(data, blocked_next)
    runner = ExplanationRunner(config['explainer'], num_layers=num_layers)

    per_node_drift_top = defaultdict(list)
    per_node_drift_next = defaultdict(list)

    # Fix #2 & #3: Full-neighborhood training on edited graphs across >=3 seeds
    for s_idx in range(args.n_seeds):
        curr_seed = args.seed + s_idx
        print(f"--- Causal Seed {s_idx + 1}/{args.n_seeds} (seed={curr_seed}) ---")

        set_seed(curr_seed)
        model_top = GNNFull(
            in_channels, config['model']['hidden_dim'], out_channels,
            num_layers=num_layers, dropout=config['model']['dropout'], seed=curr_seed,
        ).to(device)
        model_top = train_full(
            model_top, data_top, torch.optim.Adam(model_top.parameters(), lr=config['model']['lr']),
            epochs=config['model']['epochs'], num_layers=num_layers, batch_size=full_batch_size,
            full_fanout=full_fanout,
        )
        exp_top = runner.run(model_top, data, analyzed_nodes, desc=f"Explaining Top-k Excluded (Seed {s_idx+1})")

        set_seed(curr_seed)
        model_next = GNNFull(
            in_channels, config['model']['hidden_dim'], out_channels,
            num_layers=num_layers, dropout=config['model']['dropout'], seed=curr_seed,
        ).to(device)
        model_next = train_full(
            model_next, data_next, torch.optim.Adam(model_next.parameters(), lr=config['model']['lr']),
            epochs=config['model']['epochs'], num_layers=num_layers, batch_size=full_batch_size,
            full_fanout=full_fanout,
        )
        exp_next = runner.run(model_next, data, analyzed_nodes, desc=f"Explaining Next-k Excluded (Seed {s_idx+1})")

        # Fix #1b: Strip directly-excluded nodes from BOTH sets before Jaccard
        for v in analyzed_nodes:
            ref_top = set(exp_full[v]) - blocked_top[v]
            cand_top = set(exp_top.get(v, [])) - blocked_top[v]
            j_top = compute_jaccard(ref_top, cand_top)

            ref_next = set(exp_full[v]) - blocked_next[v]
            cand_next = set(exp_next.get(v, [])) - blocked_next[v]
            j_next = compute_jaccard(ref_next, cand_next)

            if not np.isnan(j_top) and not np.isnan(j_next):
                per_node_drift_top[v].append(1.0 - j_top)
                per_node_drift_next[v].append(1.0 - j_next)

    records = []
    deg_np = bundle.degree_per_node.cpu().numpy()
    for v in analyzed_nodes:
        if per_node_drift_top[v] and per_node_drift_next[v]:
            d_t = float(np.mean(per_node_drift_top[v]))
            d_n = float(np.mean(per_node_drift_next[v]))
            records.append({
                'node_id': v,
                'degree': float(deg_np[v]),
                'k_excluded': len(blocked_top[v]),
                'drift_top_k_excl': d_t,
                'drift_next_k_excl': d_n,
                'delta_drift': d_t - d_n,
            })

    df_res = pd.DataFrame(records)
    if len(df_res) < 30:
        raise RuntimeError(f"Too few valid pairs ({len(df_res)}) after residual-set Jaccard filtering.")

    d_top = df_res['drift_top_k_excl'].values
    d_next = df_res['drift_next_k_excl'].values
    obs_mean, obs_median, p_perm = _degree_stratified_paired_perm_test(
        d_top, d_next, df_res['degree'].values, n_permutations=args.n_permutations, seed=args.seed
    )
    cliffs_d = _cliffs_delta(d_top, d_next)
    _, wilcoxon_p = stats.wilcoxon(d_top, d_next)

    df_res.to_csv(os.path.join(exp_output_dir, 'metrics', 'causal_intervention.csv'), index=False)
    summary = {
        'dataset': args.dataset,
        'explainer': args.explainer,
        'n_nodes': int(len(df_res)),
        'n_seeds': int(args.n_seeds),
        'k_max': int(args.k),
        'mean_drift_top_k': float(np.mean(d_top)),
        'mean_drift_next_k': float(np.mean(d_next)),
        'paired_mean_diff': obs_mean,
        'paired_median_diff': obs_median,
        'cliffs_delta': cliffs_d,
        'p_perm': p_perm,
        'wilcoxon_p': float(wilcoxon_p),
    }
    with open(os.path.join(exp_output_dir, 'metrics', 'causal_intervention_results.txt'), 'w') as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    print("\n" + "=" * 80)
    print("CAUSAL INTERVENTION SUMMARY (Top-k vs Next-k, Residual-Set Jaccard)")
    print("=" * 80)
    for k, v in summary.items():
        print(f"{k:26s}: {v}")
    print("=" * 80)


if __name__ == "__main__":
    main()
