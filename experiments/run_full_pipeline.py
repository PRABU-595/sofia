import argparse
import gc
import hashlib
import json
import os
import pickle
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import yaml

from analysis.degree_control import DegreeControlAnalysis
from analysis.exclusion_correlation import ExclusionCorrelationAnalysis
from analysis.homophily_analysis import HomophilyStratifiedAnalysis
from data.dataset_loader import DatasetLoader
from explainers.explanation_runner import ExplanationRunner
from metrics.agreement import compute_agreement
from metrics.instability_index import InstabilityIndex
from metrics.noise_floor import NoiseFloorEstimator
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled
from models.train import evaluate, get_predictions_and_margins, train_full, train_sampled
from sampling.exclusion_tracker import ExclusionTracker
from visualization.agreement_distributions import plot_agreement_distributions
from visualization.explanation_heatmaps import plot_explanation_heatmaps
from visualization.instability_by_degree import plot_instability_by_degree


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _meta_matches(meta_path: str, expected_meta: dict) -> bool:
    if not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, 'r') as f:
            saved = json.load(f)
        return saved == expected_meta
    except Exception:
        return False


def _save_meta(meta_path: str, meta: dict):
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fanout', type=int, nargs='+', default=None)
    parser.add_argument('--explainer', type=str, default=None)
    parser.add_argument('--min-margin', type=float, default=None)
    parser.add_argument('--min-same-jaccard', type=float, default=None, help='Minimum baseline same-model Jaccard threshold for SOFIA-Index (default: 0.10)')
    parser.add_argument('--force', action='store_true', help='Ignore cached models/explanations and recompute from scratch')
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

    if args.fanout:
        config['sampling']['fanout'] = args.fanout
    if args.explainer:
        config['explainer']['type'] = args.explainer

    explainer_type = config['explainer'].get('type', 'gnnexplainer')
    num_layers = config['model'].get('num_layers', 2)
    full_fanout = config['model'].get('full_fanout', [-1] * num_layers)
    sampled_fanout = config['sampling']['fanout']
    full_batch_size = config['model'].get('full_batch_size', config['sampling'].get('batch_size', 512))
    sampled_batch_size = config['sampling'].get('batch_size', 512)
    min_margin = args.min_margin if args.min_margin is not None else float(config['experiment'].get('min_confidence_margin', 0.0))
    min_same_jaccard = args.min_same_jaccard if args.min_same_jaccard is not None else float(config['metrics'].get('min_same_jaccard', 0.10))

    # R2: Separate models/trackers from explainer-specific outputs
    base_output_dir = os.path.join(config['experiment']['output_dir'], args.dataset)
    if min_margin > 0:
        base_output_dir = os.path.join(base_output_dir, f"margin_{min_margin:.2f}")
    models_dir = os.path.join(base_output_dir, 'models')
    exp_output_dir = os.path.join(base_output_dir, f"explainer_{explainer_type}")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_output_dir, 'explanations'), exist_ok=True)
    os.makedirs(os.path.join(exp_output_dir, 'metrics'), exist_ok=True)
    os.makedirs(os.path.join(exp_output_dir, 'analysis'), exist_ok=True)
    os.makedirs(os.path.join(exp_output_dir, 'figures'), exist_ok=True)

    print(f"Loading {args.dataset}...")
    loader = DatasetLoader(root='./data')
    bundle = loader.load(args.dataset)
    data = bundle.data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    in_channels = data.x.shape[1]
    out_channels = int(data.y.max()) + 1

    # R5: Global graph homophily across all nodes with degree > 0
    valid_global_hom = bundle.homophily_per_node[bundle.homophily_per_node >= 0]
    global_graph_homophily = float(valid_global_hom.mean().item()) if len(valid_global_hom) > 0 else float('nan')

    # 1. Train/Load primary GNNFull with provenance verification (R1)
    print(f"Training/Loading GNNFull (full_fanout={full_fanout}, batch_size={full_batch_size})...")
    set_seed(args.seed)
    model_full = GNNFull(
        in_channels, config['model']['hidden_dim'], out_channels,
        num_layers=num_layers, dropout=config['model']['dropout'], seed=args.seed,
    ).to(device)
    model_path = os.path.join(models_dir, 'gnn_full.pt')
    model_meta_path = os.path.join(models_dir, 'gnn_full.meta.json')
    expected_full_meta = {
        'dataset': args.dataset,
        'full_fanout': list(full_fanout),
        'epochs': int(config['model']['epochs']),
        'lr': float(config['model']['lr']),
        'seed': int(args.seed),
        'num_layers': int(num_layers),
        'hidden_dim': int(config['model']['hidden_dim']),
        'dropout': float(config['model']['dropout']),
        'full_batch_size': int(full_batch_size),
    }

    full_retrained = False
    if os.path.exists(model_path) and _meta_matches(model_meta_path, expected_full_meta) and not args.force:
        print(f"Loading verified GNNFull from {model_path}...")
        model_full.load_state_dict(torch.load(model_path, map_location=device))
    else:
        if os.path.exists(model_path) and not args.force:
            print("GNNFull provenance mismatch or missing .meta.json — retraining from scratch...")
        ckpt_path = os.path.join(models_dir, 'gnn_full.ckpt.pt')
        if args.force and os.path.exists(ckpt_path):
            os.remove(ckpt_path)
        optimizer_full = torch.optim.Adam(model_full.parameters(), lr=config['model']['lr'])
        model_full = train_full(
            model_full, data, optimizer_full, epochs=config['model']['epochs'],
            num_layers=num_layers, batch_size=full_batch_size, full_fanout=full_fanout,
            checkpoint_path=ckpt_path, save_every=5,
        )
        torch.save(model_full.state_dict(), model_path)
        _save_meta(model_meta_path, expected_full_meta)
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
        full_retrained = True

    acc_full = evaluate(model_full, data, data.test_mask, num_neighbors=full_fanout, batch_size=full_batch_size)
    pred_full, margin_full = get_predictions_and_margins(
        model_full, data, num_neighbors=full_fanout, batch_size=full_batch_size, desc="Getting Full Predictions"
    )

    # 2. Train/Load additional independent GNNFull models for Noise Floor (F2 Option A + R1)
    n_full_models = max(2, int(config['metrics'].get('noise_floor_models', 2)))
    full_models = [model_full]
    nf_retrained = [full_retrained]
    for f_idx in range(1, n_full_models):
        f_seed = args.seed + 1000 * f_idx
        set_seed(f_seed)
        f_model = GNNFull(
            in_channels, config['model']['hidden_dim'], out_channels,
            num_layers=num_layers, dropout=config['model']['dropout'], seed=f_seed,
        ).to(device)
        f_path = os.path.join(models_dir, f'gnn_full_nf_{f_idx}.pt')
        f_meta_path = os.path.join(models_dir, f'gnn_full_nf_{f_idx}.meta.json')
        f_expected_meta = dict(expected_full_meta, seed=int(f_seed))

        if os.path.exists(f_path) and _meta_matches(f_meta_path, f_expected_meta) and not args.force:
            print(f"Loading verified Noise-Floor GNNFull ({f_idx}) from {f_path}...")
            f_model.load_state_dict(torch.load(f_path, map_location=device))
            nf_retrained.append(False)
        else:
            print(f"Training Noise-Floor GNNFull ({f_idx}, seed={f_seed})...")
            f_ckpt_path = os.path.join(models_dir, f'gnn_full_nf_{f_idx}.ckpt.pt')
            if args.force and os.path.exists(f_ckpt_path):
                os.remove(f_ckpt_path)
            opt_f = torch.optim.Adam(f_model.parameters(), lr=config['model']['lr'])
            f_model = train_full(
                f_model, data, opt_f, epochs=config['model']['epochs'],
                num_layers=num_layers, batch_size=full_batch_size, full_fanout=full_fanout,
                checkpoint_path=f_ckpt_path, save_every=5,
            )
            torch.save(f_model.state_dict(), f_path)
            _save_meta(f_meta_path, f_expected_meta)
            if os.path.exists(f_ckpt_path):
                os.remove(f_ckpt_path)
            nf_retrained.append(True)
        full_models.append(f_model)

    # 3. Train/Load GNNSampled across seeds with provenance verification (R1)
    num_seeds = config['experiment'].get('num_seeds', 1)
    sampled_models, tracker_paths, accs_sampled, preds_sampled, margins_sampled = [], [], [], [], []
    sampled_retrained = []

    for seed_idx in range(num_seeds):
        curr_seed = args.seed + seed_idx
        print(f"--- GNNSampled Seed {seed_idx + 1}/{num_seeds} (seed={curr_seed}) ---")
        set_seed(curr_seed)

        sampled_model_path = os.path.join(models_dir, f'gnn_sampled_seed_{seed_idx}.pt')
        sampled_meta_path = os.path.join(models_dir, f'gnn_sampled_seed_{seed_idx}.meta.json')
        tracker_path = os.path.join(models_dir, f'tracker_seed_{seed_idx}.pkl')

        expected_sampled_meta = {
            'dataset': args.dataset,
            'fanout': list(sampled_fanout),
            'epochs': int(config['model']['epochs']),
            'lr': float(config['model']['lr']),
            'seed': int(curr_seed),
            'num_layers': int(num_layers),
            'hidden_dim': int(config['model']['hidden_dim']),
            'dropout': float(config['model']['dropout']),
            'sampled_batch_size': int(sampled_batch_size),
        }

        model_sampled = GNNSampled(
            in_channels, config['model']['hidden_dim'], out_channels,
            num_layers=num_layers, dropout=config['model']['dropout'], seed=curr_seed,
        ).to(device)

        if (
            os.path.exists(sampled_model_path)
            and os.path.exists(tracker_path)
            and _meta_matches(sampled_meta_path, expected_sampled_meta)
            and not args.force
        ):
            print(f"Loading verified GNNSampled Seed {seed_idx + 1} from disk...")
            model_sampled.load_state_dict(torch.load(sampled_model_path, map_location=device))
            sampled_retrained.append(False)
        else:
            optimizer_sampled = torch.optim.Adam(model_sampled.parameters(), lr=config['model']['lr'])
            tracker = ExclusionTracker(num_nodes=data.num_nodes)
            model_sampled = train_sampled(
                model_sampled, data, optimizer_sampled, fanout=sampled_fanout,
                batch_size=sampled_batch_size, epochs=config['model']['epochs'], exclusion_tracker=tracker,
            )
            torch.save(model_sampled.state_dict(), sampled_model_path)
            _save_meta(sampled_meta_path, expected_sampled_meta)
            with open(tracker_path, 'wb') as f:
                pickle.dump(tracker, f)
            del tracker
            gc.collect()
            sampled_retrained.append(True)

        acc_sampled = evaluate(model_sampled, data, data.test_mask, num_neighbors=sampled_fanout, batch_size=sampled_batch_size)
        pred_s, margin_s = get_predictions_and_margins(
            model_sampled, data, num_neighbors=sampled_fanout, batch_size=sampled_batch_size,
            desc=f"Getting Sampled Predictions (Seed {seed_idx+1})",
        )

        sampled_models.append(model_sampled)
        tracker_paths.append(tracker_path)
        accs_sampled.append(acc_sampled)
        preds_sampled.append(pred_s)
        margins_sampled.append(margin_s)

    print(f"Accuracy - Full ({full_fanout}): {acc_full:.4f}, Sampled ({sampled_fanout} Avg): {np.mean(accs_sampled):.4f}")

    # 4. Node Selection: F4 + optional confidence margin filter
    all_mask = data.train_mask | data.val_mask | data.test_mask
    correct_full = (pred_full == data.y) & all_mask & (margin_full >= min_margin)
    deg_np = bundle.degree_per_node.cpu().numpy()

    eligible_per_seed, eligible_union = [], set()
    for seed_idx in range(num_seeds):
        both_correct = correct_full & (preds_sampled[seed_idx] == data.y) & (margins_sampled[seed_idx] >= min_margin)
        both_indices = [int(idx) for idx in both_correct.nonzero(as_tuple=True)[0].cpu().numpy() if deg_np[idx] > 1]
        eligible_per_seed.append(set(both_indices))
        eligible_union.update(both_indices)

    valid_indices = sorted(eligible_union)
    max_nodes = config['experiment'].get('max_explanation_nodes', 1000)
    if len(valid_indices) > max_nodes:
        np.random.seed(args.seed)
        valid_indices = sorted(np.random.choice(valid_indices, size=max_nodes, replace=False).tolist())

    valid_set = set(valid_indices)
    valid_indices_per_seed = [sorted(s.intersection(valid_set)) for s in eligible_per_seed]
    print(f"Nodes to Explain (min_margin={min_margin:.2f}, deg>1): {len(valid_indices)} (per-seed avg: {np.mean([len(v) for v in valid_indices_per_seed]):.1f})")

    if len(valid_indices) == 0:
        raise RuntimeError("No nodes passed the both-model correctness, margin, and degree > 1 filter.")

    # 5. Run Explanations (explainer-aware directory, provenance-checked)
    runner = ExplanationRunner(config['explainer'], num_layers=num_layers)
    indices_hash = hashlib.sha256(",".join(map(str, valid_indices)).encode()).hexdigest()[:16]
    exp_meta = {
        'explainer': explainer_type,
        'exp_fanout': list(runner.exp_fanout),
        'top_k': int(runner.top_k),
        'epochs': int(runner.epochs),
        'n_nodes': len(valid_indices),
        'indices_hash': indices_hash,
    }

    all_exp_full = []
    for f_idx, f_model in enumerate(full_models):
        fname = 'explanations_full.pkl' if f_idx == 0 else f'explanations_full_nf_{f_idx}.pkl'
        exp_path = os.path.join(exp_output_dir, 'explanations', fname)
        exp_meta_path = exp_path + '.meta.json'
        if (
            os.path.exists(exp_path)
            and _meta_matches(exp_meta_path, exp_meta)
            and not nf_retrained[f_idx]
            and not args.force
        ):
            print(f"Loading verified {fname} ({explainer_type})...")
            with open(exp_path, 'rb') as f:
                exp_f = pickle.load(f)
            missing = set(valid_indices) - set(exp_f.keys())
            if missing:
                raise RuntimeError(f"Cached {fname} is missing {len(missing)}/{len(valid_indices)} valid_indices; rerun with --force or delete explanation cache.")
        else:
            print(f"Explaining GNNFull ({f_idx}) with {explainer_type}...")
            exp_f = runner.run(f_model, data, valid_indices, desc=f"Explaining GNNFull ({f_idx})")
            with open(exp_path, 'wb') as f:
                pickle.dump(exp_f, f)
            _save_meta(exp_meta_path, exp_meta)
        all_exp_full.append(exp_f)

    exp_full = all_exp_full[0]

    all_exp_sampled = []
    for seed_idx in range(num_seeds):
        sampled_exp_path = os.path.join(exp_output_dir, 'explanations', f'exp_sampled_seed_{seed_idx}.pkl')
        sampled_exp_meta_path = sampled_exp_path + '.meta.json'
        seed_nodes = valid_indices_per_seed[seed_idx]
        s_exp_meta = dict(exp_meta, n_nodes=len(seed_nodes), seed_idx=seed_idx)
        if (
            os.path.exists(sampled_exp_path)
            and _meta_matches(sampled_exp_meta_path, s_exp_meta)
            and not sampled_retrained[seed_idx]
            and not args.force
        ):
            print(f"Loading verified exp_sampled_seed_{seed_idx} ({explainer_type})...")
            with open(sampled_exp_path, 'rb') as f:
                exp_s = pickle.load(f)
            missing_s = set(seed_nodes) - set(exp_s.keys())
            if missing_s:
                raise RuntimeError(f"Cached exp_sampled_seed_{seed_idx}.pkl is missing {len(missing_s)}/{len(seed_nodes)} seed nodes; rerun with --force or delete explanation cache.")
        else:
            exp_s = runner.run(sampled_models[seed_idx], data, seed_nodes, desc=f"Explaining Sampled (Seed {seed_idx+1})") if seed_nodes else {}
            with open(sampled_exp_path, 'wb') as f:
                pickle.dump(exp_s, f)
            _save_meta(sampled_exp_meta_path, s_exp_meta)
        all_exp_sampled.append(exp_s)

    # 6. Compute Noise Floor (set-overlap metrics)
    print("Computing Noise Floor from independent full-model seeds...")
    nf_estimator = NoiseFloorEstimator(n_models=len(all_exp_full))
    same_j, same_o3, same_o5, _ = nf_estimator.estimate_all_from_explanations(all_exp_full, valid_indices)
    pd.DataFrame({
        'node_id': valid_indices,
        'jaccard_same_model': [same_j[v] for v in valid_indices],
        'overlap3_same_model': [same_o3[v] for v in valid_indices],
        'overlap5_same_model': [same_o5[v] for v in valid_indices],
    }).to_csv(os.path.join(exp_output_dir, 'metrics', 'noise_floor.csv'), index=False)

    # 7. Compute Cross-Model Agreement & Exclusion across seeds (streaming trackers to save RAM)
    print("Computing Agreement Metrics across seeds...")
    full_adj_subset = defaultdict(set)
    e_row, e_col = data.edge_index.cpu().numpy()
    for r, c in zip(e_row, e_col):
        c_int = int(c)
        if c_int in valid_set:
            full_adj_subset[c_int].add(int(r))

    per_node_cross_j, per_node_cross_o3, per_node_cross_o5 = defaultdict(list), defaultdict(list), defaultdict(list)
    total_empty_empty = 0
    df_meta_rows = []

    for seed_idx in range(num_seeds):
        seed_nodes = set(valid_indices_per_seed[seed_idx])
        exp_s_filtered = {k: v for k, v in all_exp_sampled[seed_idx].items() if k in seed_nodes}
        exp_f_filtered = {k: v for k, v in exp_full.items() if k in seed_nodes}

        overlap_n = len(set(exp_f_filtered.keys()) & set(exp_s_filtered.keys()))
        if seed_nodes and overlap_n < 0.5 * len(seed_nodes):
            raise RuntimeError(
                f"Seed {seed_idx}: explanation node-set mismatch ({overlap_n}/{len(seed_nodes)} overlap). "
                "Delete explanation caches and rerun."
            )

        agreement = compute_agreement(exp_f_filtered, exp_s_filtered, k_values=[3, 5, 10])
        total_empty_empty += agreement.n_empty_empty_pairs

        for idx, j_val in agreement.per_node_jaccard.items():
            if not np.isnan(j_val):
                per_node_cross_j[idx].append(j_val)
        for idx, ov in agreement.per_node_overlap_at_k.items():
            per_node_cross_o3[idx].append(ov[3])
            per_node_cross_o5[idx].append(ov[5])

        with open(tracker_paths[seed_idx], 'rb') as f:
            tracker = pickle.load(f)
        df_meta_seed = tracker.get_dataframe(
            exp_f_filtered, bundle.degree_per_node, bundle.homophily_per_node, full_adj=full_adj_subset
        )
        del tracker
        gc.collect()
        if not df_meta_seed.empty:
            df_meta_seed = df_meta_seed[df_meta_seed['node_id'].isin(seed_nodes)]
            df_meta_rows.append(df_meta_seed)

    final_cross_jaccard = {idx: float(np.mean(vals)) for idx, vals in per_node_cross_j.items() if vals}
    final_cross_o3 = {idx: float(np.mean(vals)) for idx, vals in per_node_cross_o3.items() if vals}
    final_cross_o5 = {idx: float(np.mean(vals)) for idx, vals in per_node_cross_o5.items() if vals}

    if not df_meta_rows:
        raise RuntimeError("No valid metadata records generated across seeds.")

    df_meta_combined = pd.concat(df_meta_rows).groupby('node_id').mean().reset_index()

    # 8. Compute SOFIA-Index (k=10 Jaccard, plus k=3 and k=5 Overlap)
    print("Computing SOFIA-Index...")
    index_calculator = InstabilityIndex(min_same_jaccard=min_same_jaccard)
    df_sofia = index_calculator.compute(df_meta_combined, final_cross_jaccard, same_j)

    if not df_sofia.empty:
        eps = 1e-6
        df_sofia['overlap3_cross'] = df_sofia['node_id'].astype(int).map(final_cross_o3)
        df_sofia['overlap3_same'] = df_sofia['node_id'].astype(int).map(same_o3)
        df_sofia['sofia_k3'] = np.where(
            df_sofia['overlap3_same'] >= 0.10,
            (df_sofia['overlap3_same'] - df_sofia['overlap3_cross']) / (df_sofia['overlap3_same'] + eps),
            np.nan,
        )
        df_sofia['overlap5_cross'] = df_sofia['node_id'].astype(int).map(final_cross_o5)
        df_sofia['overlap5_same'] = df_sofia['node_id'].astype(int).map(same_o5)
        df_sofia['sofia_k5'] = np.where(
            df_sofia['overlap5_same'] >= 0.10,
            (df_sofia['overlap5_same'] - df_sofia['overlap5_cross']) / (df_sofia['overlap5_same'] + eps),
            np.nan,
        )

    df_sofia.to_csv(os.path.join(exp_output_dir, 'metrics', 'sofia_index.csv'), index=False)

    print(f"Empty-empty Jaccard pairs excluded: {total_empty_empty}")
    print(f"SOFIA-Index filtering stats: {index_calculator.last_stats}")

    if len(df_sofia) < 30:
        raise RuntimeError(
            f"Sanity gate failed: only {len(df_sofia)} nodes retained in df_sofia "
            f"(stats={index_calculator.last_stats}). Aborting instead of writing NaN."
        )

    if df_sofia['jaccard_same'].std() < 1e-6 or df_sofia['sofia_index'].std() < 1e-6:
        raise RuntimeError(
            f"Degenerate measurement on {args.dataset}: zero variance in jaccard_same "
            f"(std={df_sofia['jaccard_same'].std():.2e}) or sofia_index (std={df_sofia['sofia_index'].std():.2e}). "
            f"Median degree ({df_sofia['degree'].median():.1f}) may be <= top_k ({runner.top_k}). Aborting."
        )

    print("Running Regression, Subpopulation, Permutation & Interaction Analyses...")
    excl_scores = df_sofia['influential_exclusion_score'].dropna() if not df_sofia.empty else pd.Series(dtype=float)
    print("\n--- Diagnostics ---")
    print(f"Exclusion Fraction Mean: {excl_scores.mean():.4f}")
    print(f"Exclusion Fraction Std:  {excl_scores.std():.4f}")
    print(f"Exclusion Fraction Min:  {excl_scores.min():.4f}")
    print(f"Exclusion Fraction Max:  {excl_scores.max():.4f}")
    print("-------------------\n")

    analysis_corr = ExclusionCorrelationAnalysis(n_permutations=10000, n_degree_strata=5, seed=args.seed)
    results_corr = analysis_corr.analyze(df_sofia)

    subset_local_homophily = df_sofia['homophily'][df_sofia['homophily'] >= 0].mean() if not df_sofia.empty else np.nan

    with open(os.path.join(exp_output_dir, 'metrics', 'regression_results.txt'), 'w') as f:
        for k, v in results_corr.items():
            f.write(f"{k}: {v}\n")
        f.write(f"explainer_type: {explainer_type}\n")
        f.write(f"global_graph_homophily: {global_graph_homophily}\n")
        f.write(f"analyzed_subset_local_homophily: {subset_local_homophily}\n")
        f.write(f"accuracy_full: {acc_full}\n")
        f.write(f"accuracy_sampled_mean: {np.mean(accs_sampled)}\n")
        f.write(f"min_confidence_margin: {min_margin}\n")
        f.write(f"empty_empty_pairs_excluded: {total_empty_empty}\n")
        if not df_sofia.empty:
            f.write(f"sofia_k3_mean: {df_sofia['sofia_k3'].mean()}\n")
            f.write(f"sofia_k3_median: {df_sofia['sofia_k3'].median()}\n")
            f.write(f"sofia_k5_mean: {df_sofia['sofia_k5'].mean()}\n")
            f.write(f"sofia_k5_median: {df_sofia['sofia_k5'].median()}\n")
        for k, v in index_calculator.last_stats.items():
            f.write(f"sofia_filter_{k}: {v}\n")

    sensitivity_lines = []
    for thresh in [0.05, 0.10, 0.15]:
        calc_t = InstabilityIndex(min_same_jaccard=thresh)
        df_t = calc_t.compute(df_meta_combined, final_cross_jaccard, same_j)
        res_t = ExclusionCorrelationAnalysis(n_permutations=10000, n_degree_strata=5, seed=args.seed).analyze(df_t)
        sensitivity_lines.append(
            f"threshold={thresh:.2f} | n={res_t['n_obs']} | mean_sofia={res_t['sofia_mean']:.4f} | "
            f"beta={res_t['multivariate_coef_exclusion']:.4f} | p_perm={res_t['perm_p_value_exclusion']:.4e} | "
            f"partial_r2={res_t['multivariate_partial_r2_exclusion']:.4f} | cliffs_d={res_t['subpop_cliffs_delta']:.4f} | "
            f"subpop_p_perm={res_t['subpop_perm_p']:.4e}"
        )
    with open(os.path.join(exp_output_dir, 'metrics', 'sofia_sensitivity.txt'), 'w') as f:
        f.write("\n".join(sensitivity_lines) + "\n")

    HomophilyStratifiedAnalysis().analyze(df_sofia).to_csv(os.path.join(exp_output_dir, 'analysis', 'homophily_stratified.csv'), index=False)
    DegreeControlAnalysis().analyze(df_sofia).to_csv(os.path.join(exp_output_dir, 'analysis', 'degree_stratified.csv'), index=False)

    print("Generating Figures...")
    nodes_to_plot = [idx for idx in valid_indices if idx in exp_full and idx in all_exp_sampled[0]][:3]
    if nodes_to_plot:
        plot_explanation_heatmaps(exp_full, all_exp_sampled[0], nodes_to_plot, os.path.join(exp_output_dir, 'figures'), args.dataset)
    plot_agreement_distributions(df_sofia, os.path.join(exp_output_dir, 'figures'), args.dataset)
    plot_instability_by_degree(df_sofia, os.path.join(exp_output_dir, 'figures'), args.dataset)

    mean_cross_jaccard = df_sofia['jaccard_cross'].mean() if not df_sofia.empty else np.nan
    mean_same_jaccard = df_sofia['jaccard_same'].mean() if not df_sofia.empty else np.nan

    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY")
    print("=" * 80)
    print(f"Dataset / Explainer:  {args.dataset} / {explainer_type} (min_margin={min_margin:.2f})")
    print(f"Analyzed Nodes (n):   {results_corr['n_obs']}")
    print(f"Acc Full / Sampled:   {acc_full:.4f} / {np.mean(accs_sampled):.4f}")
    print(f"Homophily (Glob/Sub): {global_graph_homophily:.4f} / {subset_local_homophily:.4f}")
    print(f"Cross / Same Jaccard: {mean_cross_jaccard:.4f} / {mean_same_jaccard:.4f}")
    print(f"SOFIA-Index (k=10):   mean={results_corr['sofia_mean']:.4f}, median={results_corr['sofia_median']:.4f}, p90={results_corr['sofia_p90']:.4f}, p95={results_corr['sofia_p95']:.4f}")
    if not df_sofia.empty:
        print(f"SOFIA (k=3 / k=5):    mean={df_sofia['sofia_k3'].mean():.4f} / {df_sofia['sofia_k5'].mean():.4f}")
    print(f"Beta Exclusion:       {results_corr['multivariate_coef_exclusion']:.4f} (SE_HC3={results_corr['multivariate_se_hc3_exclusion']:.4f})")
    print(f"95% CI (HC3):         [{results_corr['multivariate_ci_low_exclusion']:.4f}, {results_corr['multivariate_ci_high_exclusion']:.4f}]")
    print(f"p-value (Perm / HC3): {results_corr['perm_p_value_exclusion']:.4e} / {results_corr['multivariate_p_value_exclusion']:.4e}")
    print(f"Partial R^2 (Excl):   {results_corr['multivariate_partial_r2_exclusion']:.4f}")
    print(f"Count Excl Beta:      {results_corr['count_coef_exclusion']:.4f} (p={results_corr['count_p_value_exclusion']:.4e}, R^2={results_corr['count_partial_r2_exclusion']:.4f})")
    print(f"Subpop (Deg-Matched): med_diff={results_corr['subpop_median_diff']:.4f}, Cliff_d={results_corr['subpop_cliffs_delta']:.4f}, p_perm={results_corr['subpop_perm_p']:.4e} (MW_p={results_corr['subpop_mannwhitney_p']:.4e})")
    print(f"Within-Graph Excl*Hom:{results_corr['interaction_coef_excl_x_hom']:.4f} (SE={results_corr['interaction_se_hc3']:.4f}, p_perm={results_corr['interaction_perm_p']:.4e}, p_HC3={results_corr['interaction_p_value']:.4e})")
    print(f"Marginal Slope (Hom): low(p25={results_corr['homophily_p25']:.3f})={results_corr['marginal_slope_low_homophily']:.4f} vs high(p75={results_corr['homophily_p75']:.3f})={results_corr['marginal_slope_high_homophily']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
