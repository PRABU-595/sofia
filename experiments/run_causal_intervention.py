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
from models.gnn_sampled import GNNSampled
from models.train import get_predictions_and_margins, train_sampled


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
    drift_inf: np.ndarray,
    drift_rand: np.ndarray,
    degrees: np.ndarray,
    n_permutations: int = 10000,
    n_strata: int = 5,
    seed: int = 42,
):
    """
    Degree-stratified permutation test comparing paired drift_inf vs drift_rand.
    Under the null (no causal difference between influential vs random exclusion),
    the (a)/(b) label is exchangeable within each node (and within degree strata).
    """
    delta = drift_inf - drift_rand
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--explainer', type=str, default='saliency')
    parser.add_argument('--k', type=int, default=3, help='Max neighbors to force-exclude per node')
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
    sampled_fanout = config['sampling']['fanout']
    full_batch_size = config['model'].get('full_batch_size', config['sampling'].get('batch_size', 512))
    sampled_batch_size = config['sampling'].get('batch_size', 512)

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
        raise FileNotFoundError(f"Trained full model not found at {model_path}. Run run_full_pipeline.py first.")

    model_full = GNNFull(
        in_channels, config['model']['hidden_dim'], out_channels,
        num_layers=num_layers, dropout=config['model']['dropout'], seed=args.seed,
    ).to(device)
    model_full.load_state_dict(torch.load(model_path, map_location=device))

    exp_full_path = os.path.join(exp_output_dir, 'explanations', 'explanations_full.pkl')
    if not os.path.exists(exp_full_path):
        raise FileNotFoundError(f"Full explanations not found at {exp_full_path}. Run run_full_pipeline.py first.")
    with open(exp_full_path, 'rb') as f:
        exp_full = pickle.load(f)

    # Build 1-hop adjacency
    full_adj = defaultdict(list)
    row, col = data.edge_index.cpu().numpy()
    for r, c in zip(row, col):
        full_adj[int(c)].append(int(r))
    full_adj_set = {v: set(nbrs) for v, nbrs in full_adj.items()}

    rng = np.random.default_rng(args.seed)
    blocked_inf = {}
    blocked_rand = {}
    analyzed_nodes = []

    for v, top_list in sorted(exp_full.items()):
        nbrs_set = full_adj_set.get(v, set())
        eligible_top = [u for u in top_list if u in nbrs_set]
        if len(nbrs_set) < 2 or len(eligible_top) == 0:
            continue
        k_v = min(args.k, len(eligible_top), len(nbrs_set) // 2)
        if k_v < 1:
            continue

        inf_sel = eligible_top[:k_v]
        non_inf_pool = [u for u in nbrs_set if u not in set(inf_sel)]
        if len(non_inf_pool) < k_v:
            continue
        rand_sel = rng.choice(non_inf_pool, size=k_v, replace=False).tolist()

        blocked_inf[v] = set(inf_sel)
        blocked_rand[v] = set(rand_sel)
        analyzed_nodes.append(v)

    if len(analyzed_nodes) < 30:
        raise RuntimeError(f"Too few eligible nodes ({len(analyzed_nodes)}) for causal intervention.")

    print(f"Causal Intervention on {args.dataset} ({args.explainer}): {len(analyzed_nodes)} matched nodes (k={args.k})")

    data_inf = _remove_target_incoming_edges(data, blocked_inf)
    data_rand = _remove_target_incoming_edges(data, blocked_rand)

    set_seed(args.seed)
    model_inf = GNNSampled(
        in_channels, config['model']['hidden_dim'], out_channels,
        num_layers=num_layers, dropout=config['model']['dropout'], seed=args.seed,
    ).to(device)
    opt_inf = torch.optim.Adam(model_inf.parameters(), lr=config['model']['lr'])
    model_inf = train_sampled(
        model_inf, data_inf, opt_inf, fanout=sampled_fanout,
        batch_size=sampled_batch_size, epochs=config['model']['epochs'],
    )

    set_seed(args.seed)
    model_rand = GNNSampled(
        in_channels, config['model']['hidden_dim'], out_channels,
        num_layers=num_layers, dropout=config['model']['dropout'], seed=args.seed,
    ).to(device)
    opt_rand = torch.optim.Adam(model_rand.parameters(), lr=config['model']['lr'])
    model_rand = train_sampled(
        model_rand, data_rand, opt_rand, fanout=sampled_fanout,
        batch_size=sampled_batch_size, epochs=config['model']['epochs'],
    )

    # Explain both on full original graph
    runner = ExplanationRunner(config['explainer'], num_layers=num_layers)
    exp_inf = runner.run(model_inf, data, analyzed_nodes, desc="Explaining Influential-Excluded")
    exp_rand = runner.run(model_rand, data, analyzed_nodes, desc="Explaining Random-Excluded")

    records = []
    deg_np = bundle.degree_per_node.cpu().numpy()
    for v in analyzed_nodes:
        j_inf = compute_jaccard(set(exp_full[v]), set(exp_inf.get(v, [])))
        j_rand = compute_jaccard(set(exp_full[v]), set(exp_rand.get(v, [])))
        if np.isnan(j_inf) or np.isnan(j_rand):
            continue
        drift_inf = 1.0 - j_inf
        drift_rand = 1.0 - j_rand
        records.append({
            'node_id': v,
            'degree': float(deg_np[v]),
            'k_excluded': len(blocked_inf[v]),
            'drift_influential_excl': drift_inf,
            'drift_random_excl': drift_rand,
            'delta_drift': drift_inf - drift_rand,
        })

    df_res = pd.DataFrame(records)
    if len(df_res) < 30:
        raise RuntimeError(f"Too few valid pairs ({len(df_res)}) after excluding NaN Jaccard.")

    d_inf = df_res['drift_influential_excl'].values
    d_rand = df_res['drift_random_excl'].values
    obs_mean, obs_median, p_perm = _degree_stratified_paired_perm_test(
        d_inf, d_rand, df_res['degree'].values, n_permutations=args.n_permutations, seed=args.seed
    )
    cliffs_d = _cliffs_delta(d_inf, d_rand)
    _, wilcoxon_p = stats.wilcoxon(d_inf, d_rand)

    out_csv = os.path.join(exp_output_dir, 'metrics', 'causal_intervention.csv')
    df_res.to_csv(out_csv, index=False)

    summary = {
        'dataset': args.dataset,
        'explainer': args.explainer,
        'n_nodes': int(len(df_res)),
        'k_max': int(args.k),
        'mean_drift_influential': float(np.mean(d_inf)),
        'mean_drift_random': float(np.mean(d_rand)),
        'paired_mean_diff': obs_mean,
        'paired_median_diff': obs_median,
        'cliffs_delta': cliffs_d,
        'p_perm': p_perm,
        'wilcoxon_p': float(wilcoxon_p),
    }

    out_txt = os.path.join(exp_output_dir, 'metrics', 'causal_intervention_results.txt')
    with open(out_txt, 'w') as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    print("\n" + "=" * 80)
    print("CAUSAL INTERVENTION SUMMARY")
    print("=" * 80)
    for k, v in summary.items():
        print(f"{k:26s}: {v}")
    print("=" * 80)


if __name__ == "__main__":
    main()
