import argparse
import os
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

from data.dataset_loader import DatasetLoader
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled


def _is_full_neighborhood(num_neighbors):
    return num_neighbors is None or all(n == -1 for n in num_neighbors)


@torch.no_grad()
def _get_probs_and_embeddings(model, data, num_neighbors, batch_size=32, node_subset=None):
    """Extract softmax probabilities and penultimate embeddings for target nodes."""
    model.eval()
    device = next(model.parameters()).device

    if _is_full_neighborhood(num_neighbors):
        try:
            logits = model(data.x, data.edge_index)
            embs = model.get_node_embeddings(data.x, data.edge_index)
            probs = F.softmax(logits, dim=-1)
            if node_subset is not None:
                idx = torch.tensor(node_subset, dtype=torch.long, device=device)
                return probs[idx].cpu(), embs[idx].cpu()
            return probs.cpu(), embs.cpu()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    batch_size = min(batch_size, 8)
    input_nodes = torch.tensor(node_subset, dtype=torch.long) if node_subset is not None else None
    loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        input_nodes=input_nodes,
        shuffle=False,
        num_workers=0,
    )
    probs_list, embs_list, ids_list = [], [], []
    for batch in tqdm(loader, desc="Extracting probs/embs", leave=False):
        batch = batch.to(device)
        bs = batch.batch_size
        logits = model(batch.x, batch.edge_index)[:bs]
        embs = model.get_node_embeddings(batch.x, batch.edge_index)[:bs]
        probs_list.append(F.softmax(logits, dim=-1).cpu())
        embs_list.append(embs.cpu())
        ids_list.append(batch.n_id[:bs].cpu())

    probs_all = torch.cat(probs_list, dim=0)
    embs_all = torch.cat(embs_list, dim=0)
    ids_all = torch.cat(ids_list, dim=0).numpy()
    order = {int(nid): i for i, nid in enumerate(ids_all)}
    if node_subset is not None:
        idx_order = [order[int(v)] for v in node_subset]
        return probs_all[idx_order], embs_all[idx_order]
    return probs_all, embs_all


def _perm_test(
    y,
    x_target,
    covariates,
    degrees,
    stratify_by_degree=True,
    n_permutations=10000,
    n_strata=5,
    seed=42,
):
    """
    Permutation test for OLS slope of x_target controlling for covariates.
    Uses degree-stratified permutation when stratify_by_degree=True, or unstratified
    permutation when testing degree itself (B1_Structural_LogDegree).
    """
    if len(y) < 10 or np.any(np.isnan(x_target)):
        return np.nan, np.nan, np.nan
    if np.std(x_target) == 0 or np.std(y) == 0:
        reason = 'predictor' if np.std(x_target) == 0 else 'SOFIA'
        print(f"  [untestable] zero variance in {reason} (nunique={len(np.unique(x_target))})")
        return np.nan, np.nan, np.nan

    valid_covs = [c for c in covariates if not np.any(np.isnan(c))]
    ones = np.ones(len(y))
    X_full = np.column_stack([ones, x_target] + valid_covs) if valid_covs else np.column_stack([ones, x_target])
    coef_full, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    obs_beta = float(coef_full[1])
    rss_full = float(np.sum((y - X_full @ coef_full) ** 2))

    X_red = np.column_stack([ones] + valid_covs) if valid_covs else ones[:, None]
    coef_red, _, _, _ = np.linalg.lstsq(X_red, y, rcond=None)
    rss_red = float(np.sum((y - X_red @ coef_red) ** 2))
    partial_r2 = (rss_red - rss_full) / rss_red if rss_red > 0 else 0.0

    rng = np.random.default_rng(seed)
    if stratify_by_degree:
        try:
            strata = pd.qcut(pd.Series(degrees).rank(method='first'), q=n_strata, labels=False).values
        except ValueError:
            strata = np.zeros(len(degrees), dtype=int)
        strata_indices = [np.where(strata == s)[0] for s in np.unique(strata)]
    else:
        strata_indices = [np.arange(len(degrees))]

    null_betas = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        x_perm = x_target.copy()
        for idxs in strata_indices:
            if len(idxs) > 1:
                x_perm[idxs] = rng.permutation(x_perm[idxs])
        X_p = np.column_stack([ones, x_perm] + valid_covs) if valid_covs else np.column_stack([ones, x_perm])
        c_p, _, _, _ = np.linalg.lstsq(X_p, y, rcond=None)
        null_betas[i] = c_p[1]

    p_perm = float((1.0 + np.sum(np.abs(null_betas) >= abs(obs_beta))) / (n_permutations + 1.0))
    return obs_beta, partial_r2, p_perm


def _compute_structural_features(data, node_ids):
    """
    Compute local clustering and k-core number on small/medium graphs (<= 50k nodes).
    Skips large graphs (e.g., Reddit 233k nodes / 114M edges) to avoid NetworkX OOM/hang.
    """
    if data.num_nodes > 50000:
        nans = np.full(len(node_ids), np.nan, dtype=float)
        return nans, nans.copy()

    edge_np = data.edge_index.cpu().numpy()
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    edges = list(zip(edge_np[0].tolist(), edge_np[1].tolist()))
    G.add_edges_from(edges)
    G.remove_edges_from(nx.selfloop_edges(G))

    core_num = nx.core_number(G)
    clustering = nx.clustering(G, nodes=node_ids)
    return (
        np.array([clustering[int(v)] for v in node_ids], dtype=float),
        np.array([core_num[int(v)] for v in node_ids], dtype=float),
    )


def analyze_one(dataset_name, config_path, explainer_type, n_permutations=10000, seed=42):
    with open('configs/base.yaml', 'r') as f:
        config = yaml.safe_load(f)
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            ds_cfg = yaml.safe_load(f)
            for k, v in ds_cfg.items():
                if k in config and isinstance(v, dict):
                    config[k].update(v)
                else:
                    config[k] = v

    base_output_dir = os.path.join(config['experiment']['output_dir'], dataset_name)
    models_dir = os.path.join(base_output_dir, 'models')
    sofia_csv = os.path.join(base_output_dir, f"explainer_{explainer_type}", 'metrics', 'sofia_index.csv')

    if not os.path.exists(sofia_csv):
        print(f"Skipping {dataset_name}/{explainer_type}: {sofia_csv} not found.")
        return []

    df = pd.read_csv(sofia_csv)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=['sofia_index', 'influential_exclusion_score', 'exclusion_rate', 'degree', 'homophily']
    ).copy()
    if len(df) < 30:
        print(f"Skipping {dataset_name}/{explainer_type}: only {len(df)} valid nodes.")
        return []

    node_ids = df['node_id'].astype(int).tolist()
    loader = DatasetLoader(root='./data')
    bundle = loader.load(dataset_name)
    data = bundle.data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.51, 0)
    data = data.to(device)

    in_channels = data.x.shape[1]
    out_channels = int(data.y.max()) + 1
    num_layers = config['model'].get('num_layers', 2)
    full_fanout = config['model'].get('full_fanout', [-1] * num_layers)
    sampled_fanout = config['sampling']['fanout']

    full_path = os.path.join(models_dir, 'gnn_full.pt')
    model_full = GNNFull(
        in_channels, config['model']['hidden_dim'], out_channels,
        num_layers=num_layers, dropout=config['model']['dropout'], seed=seed,
    ).to(device)
    model_full.load_state_dict(torch.load(full_path, map_location=device))
    probs_full, embs_full = _get_probs_and_embeddings(model_full, data, full_fanout, batch_size=8, node_subset=node_ids)

    num_seeds = config['experiment'].get('num_seeds', 1)
    kl_list, cos_list = [], []
    for s_idx in range(num_seeds):
        s_path = os.path.join(models_dir, f'gnn_sampled_seed_{s_idx}.pt')
        if not os.path.exists(s_path):
            continue
        m_s = GNNSampled(
            in_channels, config['model']['hidden_dim'], out_channels,
            num_layers=num_layers, dropout=config['model']['dropout'], seed=seed + s_idx,
        ).to(device)
        m_s.load_state_dict(torch.load(s_path, map_location=device))
        probs_s, embs_s = _get_probs_and_embeddings(m_s, data, sampled_fanout, batch_size=32, node_subset=node_ids)

        eps = 1e-8
        p_f = probs_full.clamp(min=eps)
        p_s = probs_s.clamp(min=eps)
        kl = torch.sum(p_f * (torch.log(p_f) - torch.log(p_s)), dim=-1).numpy()
        cos_dist = (1.0 - F.cosine_similarity(embs_full, embs_s, dim=-1)).numpy()
        kl_list.append(kl)
        cos_list.append(cos_dist)

    df['kl_divergence'] = np.mean(kl_list, axis=0)
    df['embedding_cosine_dist'] = np.mean(cos_list, axis=0)

    clustering, k_core = _compute_structural_features(data, node_ids)
    df['local_clustering'] = clustering
    df['k_core'] = k_core
    df['log_degree'] = np.log1p(df['degree'].values)

    y = df['sofia_index'].values
    deg = df['degree'].values
    hom = df['homophily'].values
    log_deg = df['log_degree'].values

    # 7 tests total -> Bonferroni divisor = 7 (alpha = 0.05 / 7 = 0.00714)
    # B1_Structural_LogDegree uses stratify_by_degree=False (unstratified) so degree variance isn't destroyed
    tests = [
        ("0_Influential_Exclusion", df['influential_exclusion_score'].values, [deg, hom], True),
        ("A1_Functional_KL", df['kl_divergence'].values, [deg, hom], True),
        ("A2_Functional_Cosine", df['embedding_cosine_dist'].values, [deg, hom], True),
        ("B1_Structural_LogDegree", log_deg, [hom, df['local_clustering'].values], False),
        ("B2_Structural_Clustering", df['local_clustering'].values, [deg, hom], True),
        ("B3_Structural_KCore", df['k_core'].values, [deg, hom], True),
        ("C_Sampling_Intensity", df['exclusion_rate'].values, [deg, hom], True),
    ]

    n_tests = len(tests)
    bonf_alpha = 0.05 / n_tests
    rows = []
    for mech_name, x_vec, covs, strat in tests:
        beta, pr2, p_perm = _perm_test(
            y, x_vec, covs, deg, stratify_by_degree=strat, n_permutations=n_permutations, seed=seed
        )
        p_bonf = min(1.0, p_perm * n_tests) if not np.isnan(p_perm) else np.nan
        sig = bool(p_perm < bonf_alpha) if not np.isnan(p_perm) else False
        rows.append({
            'dataset': dataset_name,
            'explainer': explainer_type,
            'n_obs': len(df),
            'mechanism': mech_name,
            'beta': beta,
            'partial_r2': pr2,
            'p_perm': p_perm,
            'p_bonferroni_7': p_bonf,
            'sig_bonf_0.0071': sig,
        })

    out_dir = os.path.join(base_output_dir, f"explainer_{explainer_type}", 'metrics')
    df.to_csv(os.path.join(out_dir, 'mechanism_battery_features.csv'), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'mechanism_battery_results.csv'), index=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run pre-registered 7-test mechanism battery across all datasets and explainers")
    parser.add_argument('--n-permutations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    targets = [
        ('cora', 'configs/cora.yaml'),
        ('actor', 'configs/actor_aggressive.yaml'),
        ('chameleon', 'configs/chameleon_aggressive.yaml'),
        ('amazon-ratings', 'configs/amazon_ratings_aggressive.yaml'),
        ('reddit', 'configs/reddit_aggressive.yaml'),
    ]

    all_rows = []
    for ds, cfg in targets:
        for exp in ['saliency', 'gnnexplainer']:
            print(f"\n>>> Running Mechanism Battery: {ds} / {exp} <<<")
            rows = analyze_one(ds, cfg, exp, n_permutations=args.n_permutations, seed=args.seed)
            all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("No completed datasets found.")

    df_all = pd.DataFrame(all_rows)
    os.makedirs('outputs', exist_ok=True)
    df_all.to_csv('outputs/mechanism_battery_summary.csv', index=False)

    print("\n" + "=" * 100)
    print("PRE-REGISTERED MECHANISM BATTERY (7 tests, Bonferroni alpha = 0.05/7 = 0.00714)")
    print("=" * 100)
    print(df_all.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
