import argparse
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fanout', type=int, nargs='+', default=None)
    parser.add_argument('--explainer', type=str, default=None)
    parser.add_argument('--min-margin', type=float, default=None, help='Minimum softmax confidence margin (top1 - top2) for both models')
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

    num_layers = config['model'].get('num_layers', 2)
    full_fanout = config['model'].get('full_fanout', [-1] * num_layers)
    sampled_fanout = config['sampling']['fanout']
    full_batch_size = config['model'].get('full_batch_size', config['sampling'].get('batch_size', 512))
    sampled_batch_size = config['sampling'].get('batch_size', 512)
    min_margin = args.min_margin if args.min_margin is not None else float(config['experiment'].get('min_confidence_margin', 0.0))

    output_dir = os.path.join(config['experiment']['output_dir'], args.dataset)
    if min_margin > 0:
        output_dir = os.path.join(output_dir, f"margin_{min_margin:.2f}")
    os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'explanations'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'metrics'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'analysis'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)

    print(f"Loading {args.dataset}...")
    loader = DatasetLoader(root='./data')
    bundle = loader.load(args.dataset)
    data = bundle.data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    in_channels = data.x.shape[1]
    out_channels = int(data.y.max()) + 1

    # 1. Train/Load primary GNNFull
    print(f"Training/Loading GNNFull (full_fanout={full_fanout}, batch_size={full_batch_size})...")
    set_seed(args.seed)
    model_full = GNNFull(
        in_channels,
        config['model']['hidden_dim'],
        out_channels,
        num_layers=num_layers,
        dropout=config['model']['dropout'],
        seed=args.seed,
    ).to(device)
    model_path = os.path.join(output_dir, 'models', 'gnn_full.pt')
    if os.path.exists(model_path):
        print(f"Loading existing GNNFull from {model_path}...")
        model_full.load_state_dict(torch.load(model_path, map_location=device))
    else:
        optimizer_full = torch.optim.Adam(model_full.parameters(), lr=config['model']['lr'])
        model_full = train_full(
            model_full,
            data,
            optimizer_full,
            epochs=config['model']['epochs'],
            num_layers=num_layers,
            batch_size=full_batch_size,
            full_fanout=full_fanout,
        )
        torch.save(model_full.state_dict(), model_path)

    acc_full = evaluate(model_full, data, data.test_mask, num_neighbors=full_fanout, batch_size=full_batch_size)
    pred_full, margin_full = get_predictions_and_margins(
        model_full, data, num_neighbors=full_fanout, batch_size=full_batch_size, desc="Getting Full Predictions"
    )

    # 2. Train/Load additional independent GNNFull models for Noise Floor (F2 Option A)
    n_full_models = max(2, int(config['metrics'].get('noise_floor_models', 2)))
    full_models = [model_full]
    for f_idx in range(1, n_full_models):
        f_seed = args.seed + 1000 * f_idx
        set_seed(f_seed)
        f_model = GNNFull(
            in_channels,
            config['model']['hidden_dim'],
            out_channels,
            num_layers=num_layers,
            dropout=config['model']['dropout'],
            seed=f_seed,
        ).to(device)
        f_path = os.path.join(output_dir, 'models', f'gnn_full_nf_{f_idx}.pt')
        if os.path.exists(f_path):
            print(f"Loading existing Noise-Floor GNNFull ({f_idx}) from {f_path}...")
            f_model.load_state_dict(torch.load(f_path, map_location=device))
        else:
            print(f"Training Noise-Floor GNNFull ({f_idx}, seed={f_seed})...")
            opt_f = torch.optim.Adam(f_model.parameters(), lr=config['model']['lr'])
            f_model = train_full(
                f_model,
                data,
                opt_f,
                epochs=config['model']['epochs'],
                num_layers=num_layers,
                batch_size=full_batch_size,
                full_fanout=full_fanout,
            )
            torch.save(f_model.state_dict(), f_path)
        full_models.append(f_model)

    # 3. Train/Load GNNSampled across seeds and collect their predictions & margins
    num_seeds = config['experiment'].get('num_seeds', 1)
    sampled_models = []
    trackers = []
    accs_sampled = []
    preds_sampled = []
    margins_sampled = []

    for seed_idx in range(num_seeds):
        curr_seed = args.seed + seed_idx
        print(f"--- GNNSampled Seed {seed_idx + 1}/{num_seeds} (seed={curr_seed}) ---")
        set_seed(curr_seed)

        sampled_model_path = os.path.join(output_dir, 'models', f'gnn_sampled_seed_{seed_idx}.pt')
        tracker_path = os.path.join(output_dir, 'explanations', f'tracker_seed_{seed_idx}.pkl')

        model_sampled = GNNSampled(
            in_channels,
            config['model']['hidden_dim'],
            out_channels,
            num_layers=num_layers,
            dropout=config['model']['dropout'],
            seed=curr_seed,
        ).to(device)

        if os.path.exists(sampled_model_path) and os.path.exists(tracker_path):
            print(f"Loading existing GNNSampled Seed {seed_idx + 1} and tracker from disk...")
            model_sampled.load_state_dict(torch.load(sampled_model_path, map_location=device))
            with open(tracker_path, 'rb') as f:
                tracker = pickle.load(f)
        else:
            optimizer_sampled = torch.optim.Adam(model_sampled.parameters(), lr=config['model']['lr'])
            tracker = ExclusionTracker(num_nodes=data.num_nodes)
            model_sampled = train_sampled(
                model_sampled,
                data,
                optimizer_sampled,
                fanout=sampled_fanout,
                batch_size=sampled_batch_size,
                epochs=config['model']['epochs'],
                exclusion_tracker=tracker,
            )
            torch.save(model_sampled.state_dict(), sampled_model_path)
            with open(tracker_path, 'wb') as f:
                pickle.dump(tracker, f)

        acc_sampled = evaluate(
            model_sampled, data, data.test_mask, num_neighbors=sampled_fanout, batch_size=sampled_batch_size
        )
        pred_s, margin_s = get_predictions_and_margins(
            model_sampled,
            data,
            num_neighbors=sampled_fanout,
            batch_size=sampled_batch_size,
            desc=f"Getting Sampled Predictions (Seed {seed_idx+1})",
        )

        sampled_models.append(model_sampled)
        trackers.append(tracker)
        accs_sampled.append(acc_sampled)
        preds_sampled.append(pred_s)
        margins_sampled.append(margin_s)

    print(f"Accuracy - Full ({full_fanout}): {acc_full:.4f}, Sampled ({sampled_fanout} Avg): {np.mean(accs_sampled):.4f}")

    # 4. Node Selection: F4 + optional confidence margin filter (Problem 3.2)
    all_mask = data.train_mask | data.val_mask | data.test_mask
    correct_full = (pred_full == data.y) & all_mask & (margin_full >= min_margin)
    deg_np = bundle.degree_per_node.cpu().numpy()

    eligible_per_seed = []
    eligible_union = set()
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
    print(
        f"Nodes to Explain (min_margin={min_margin:.2f}, deg>1): {len(valid_indices)} "
        f"(per-seed avg: {np.mean([len(v) for v in valid_indices_per_seed]):.1f})"
    )

    if len(valid_indices) == 0:
        raise RuntimeError("No nodes passed the both-model correctness, margin, and degree > 1 filter.")

    # 5. Run Explanations with identical neighborhood cap (F5) and 1-hop restriction (F3)
    runner = ExplanationRunner(config['explainer'], num_layers=num_layers)

    all_exp_full = []
    for f_idx, f_model in enumerate(full_models):
        fname = 'explanations_full.pkl' if f_idx == 0 else f'explanations_full_nf_{f_idx}.pkl'
        exp_path = os.path.join(output_dir, 'explanations', fname)
        if os.path.exists(exp_path):
            print(f"Loading existing {fname} from {exp_path}...")
            with open(exp_path, 'rb') as f:
                exp_f = pickle.load(f)
        else:
            print(f"Explaining GNNFull ({f_idx})...")
            exp_f = runner.run(f_model, data, valid_indices, desc=f"Explaining GNNFull ({f_idx})")
            with open(exp_path, 'wb') as f:
                pickle.dump(exp_f, f)
        all_exp_full.append(exp_f)

    exp_full = all_exp_full[0]

    all_exp_sampled = []
    for seed_idx in range(num_seeds):
        sampled_exp_path = os.path.join(output_dir, 'explanations', f'exp_sampled_seed_{seed_idx}.pkl')
        if os.path.exists(sampled_exp_path):
            print(f"Loading existing exp_sampled_seed_{seed_idx} from {sampled_exp_path}...")
            with open(sampled_exp_path, 'rb') as f:
                exp_s = pickle.load(f)
        else:
            seed_nodes = valid_indices_per_seed[seed_idx]
            if seed_nodes:
                exp_s = runner.run(
                    sampled_models[seed_idx],
                    data,
                    seed_nodes,
                    desc=f"Explaining Sampled (Seed {seed_idx+1})",
                )
            else:
                exp_s = {}
            with open(sampled_exp_path, 'wb') as f:
                pickle.dump(exp_s, f)
        all_exp_sampled.append(exp_s)

    # 6. Compute Noise Floor across Jaccard, Overlap@3, Overlap@5, Spearman
    print("Computing Noise Floor from independent full-model seeds...")
    nf_estimator = NoiseFloorEstimator(n_models=len(all_exp_full))
    same_j, same_o3, same_o5, same_sp = nf_estimator.estimate_all_from_explanations(all_exp_full, valid_indices)
    nf_df = pd.DataFrame({
        'node_id': valid_indices,
        'jaccard_same_model': [same_j[v] for v in valid_indices],
        'overlap3_same_model': [same_o3[v] for v in valid_indices],
        'overlap5_same_model': [same_o5[v] for v in valid_indices],
        'spearman_same_model': [same_sp[v] for v in valid_indices],
    })
    nf_df.to_csv(os.path.join(output_dir, 'metrics', 'noise_floor.csv'), index=False)

    # 7. Compute Cross-Model Agreement (Jaccard, Overlap@3, Overlap@5, Spearman) & Exclusion
    print("Computing Agreement Metrics across seeds...")
    per_node_cross_j = defaultdict(list)
    per_node_cross_o3 = defaultdict(list)
    per_node_cross_o5 = defaultdict(list)
    per_node_cross_sp = defaultdict(list)
    total_empty_empty = 0
    df_meta_rows = []

    for seed_idx in range(num_seeds):
        seed_nodes = set(valid_indices_per_seed[seed_idx])
        exp_s_filtered = {k: v for k, v in all_exp_sampled[seed_idx].items() if k in seed_nodes}
        exp_f_filtered = {k: v for k, v in exp_full.items() if k in seed_nodes}

        agreement = compute_agreement(exp_f_filtered, exp_s_filtered, k_values=[3, 5, 10])
        total_empty_empty += agreement.n_empty_empty_pairs

        for idx, j_val in agreement.per_node_jaccard.items():
            if not np.isnan(j_val):
                per_node_cross_j[idx].append(j_val)
        for idx, ov in agreement.per_node_overlap_at_k.items():
            per_node_cross_o3[idx].append(ov[3])
            per_node_cross_o5[idx].append(ov[5])
        for idx, sp in agreement.per_node_spearman.items():
            per_node_cross_sp[idx].append(sp)

        df_meta_seed = trackers[seed_idx].get_dataframe(
            exp_f_filtered, bundle.degree_per_node, bundle.homophily_per_node
        )
        if not df_meta_seed.empty:
            df_meta_seed = df_meta_seed[df_meta_seed['node_id'].isin(seed_nodes)]
            df_meta_rows.append(df_meta_seed)

    final_cross_jaccard = {idx: float(np.mean(vals)) for idx, vals in per_node_cross_j.items() if vals}
    final_cross_o3 = {idx: float(np.mean(vals)) for idx, vals in per_node_cross_o3.items() if vals}
    final_cross_o5 = {idx: float(np.mean(vals)) for idx, vals in per_node_cross_o5.items() if vals}
    final_cross_sp = {idx: float(np.mean(vals)) for idx, vals in per_node_cross_sp.items() if vals}

    if not df_meta_rows:
        raise RuntimeError("No valid metadata records generated across seeds.")

    df_meta_combined = pd.concat(df_meta_rows).groupby('node_id').mean().reset_index()

    # 8. Compute SOFIA-Index (k=10 Jaccard, plus k=3, k=5 Overlap & Spearman)
    print("Computing SOFIA-Index...")
    index_calculator = InstabilityIndex(min_same_jaccard=0.10)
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

        df_sofia['spearman_cross'] = df_sofia['node_id'].astype(int).map(final_cross_sp)
        df_sofia['spearman_same'] = df_sofia['node_id'].astype(int).map(same_sp)

    df_sofia.to_csv(os.path.join(output_dir, 'metrics', 'sofia_index.csv'), index=False)

    print(f"Empty-empty Jaccard pairs excluded: {total_empty_empty}")
    print(f"SOFIA-Index filtering stats: {index_calculator.last_stats}")

    print("Running Regression, Subpopulation, Permutation & Interaction Analyses...")
    excl_scores = df_sofia['influential_exclusion_score'].dropna() if not df_sofia.empty else pd.Series(dtype=float)
    print("\n--- Diagnostics ---")
    print(f"Exclusion Fraction Mean: {excl_scores.mean():.4f}")
    print(f"Exclusion Fraction Std:  {excl_scores.std():.4f}")
    print(f"Exclusion Fraction Min:  {excl_scores.min():.4f}")
    print(f"Exclusion Fraction Max:  {excl_scores.max():.4f}")
    print("-------------------\n")

    analysis_corr = ExclusionCorrelationAnalysis(n_permutations=1000, n_degree_strata=5, seed=args.seed)
    results_corr = analysis_corr.analyze(df_sofia)

    with open(os.path.join(output_dir, 'metrics', 'regression_results.txt'), 'w') as f:
        for k, v in results_corr.items():
            f.write(f"{k}: {v}\n")
        f.write(f"accuracy_full: {acc_full}\n")
        f.write(f"accuracy_sampled_mean: {np.mean(accs_sampled)}\n")
        f.write(f"min_confidence_margin: {min_margin}\n")
        f.write(f"empty_empty_pairs_excluded: {total_empty_empty}\n")
        if not df_sofia.empty:
            f.write(f"sofia_k3_mean: {df_sofia['sofia_k3'].mean()}\n")
            f.write(f"sofia_k3_median: {df_sofia['sofia_k3'].median()}\n")
            f.write(f"sofia_k5_mean: {df_sofia['sofia_k5'].mean()}\n")
            f.write(f"sofia_k5_median: {df_sofia['sofia_k5'].median()}\n")
            f.write(f"spearman_cross_mean: {df_sofia['spearman_cross'].mean()}\n")
            f.write(f"spearman_same_mean: {df_sofia['spearman_same'].mean()}\n")
        for k, v in index_calculator.last_stats.items():
            f.write(f"sofia_filter_{k}: {v}\n")

    # Sensitivity check across min_same_jaccard thresholds (F8)
    sensitivity_lines = []
    for thresh in [0.0, 0.05, 0.10, 0.15]:
        calc_t = InstabilityIndex(min_same_jaccard=thresh)
        df_t = calc_t.compute(df_meta_combined, final_cross_jaccard, same_j)
        res_t = ExclusionCorrelationAnalysis(n_permutations=0).analyze(df_t)
        sensitivity_lines.append(
            f"threshold={thresh:.2f} | n={res_t['n_obs']} | mean_sofia={res_t['sofia_mean']:.4f} | "
            f"beta={res_t['multivariate_coef_exclusion']:.4f} | se_hc3={res_t['multivariate_se_hc3_exclusion']:.4f} | "
            f"p_hc3={res_t['multivariate_p_value_exclusion']:.4e} | partial_r2={res_t['multivariate_partial_r2_exclusion']:.4f}"
        )
    with open(os.path.join(output_dir, 'metrics', 'sofia_sensitivity.txt'), 'w') as f:
        f.write("\n".join(sensitivity_lines) + "\n")

    analysis_hom = HomophilyStratifiedAnalysis()
    results_hom = analysis_hom.analyze(df_sofia)
    results_hom.to_csv(os.path.join(output_dir, 'analysis', 'homophily_stratified.csv'), index=False)

    analysis_deg = DegreeControlAnalysis()
    results_deg = analysis_deg.analyze(df_sofia)
    results_deg.to_csv(os.path.join(output_dir, 'analysis', 'degree_stratified.csv'), index=False)

    print("Generating Figures...")
    nodes_to_plot = [idx for idx in valid_indices if idx in exp_full and idx in all_exp_sampled[0]][:3]
    if nodes_to_plot:
        plot_explanation_heatmaps(
            exp_full, all_exp_sampled[0], nodes_to_plot, os.path.join(output_dir, 'figures'), args.dataset
        )
    plot_agreement_distributions(df_sofia, os.path.join(output_dir, 'figures'), args.dataset)
    plot_instability_by_degree(df_sofia, os.path.join(output_dir, 'figures'), args.dataset)

    mean_homophily = df_sofia['homophily'][df_sofia['homophily'] >= 0].mean() if not df_sofia.empty else np.nan
    mean_cross_jaccard = df_sofia['jaccard_cross'].mean() if not df_sofia.empty else np.nan
    mean_same_jaccard = df_sofia['jaccard_same'].mean() if not df_sofia.empty else np.nan

    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY")
    print("=" * 80)
    print(f"Dataset:              {args.dataset} (min_margin={min_margin:.2f})")
    print(f"Analyzed Nodes (n):   {results_corr['n_obs']}")
    print(f"Acc Full / Sampled:   {acc_full:.4f} / {np.mean(accs_sampled):.4f}")
    print(f"Homophily:            {mean_homophily:.4f}")
    print(f"Cross / Same Jaccard: {mean_cross_jaccard:.4f} / {mean_same_jaccard:.4f}")
    print(f"SOFIA-Index (k=10):   mean={results_corr['sofia_mean']:.4f}, median={results_corr['sofia_median']:.4f}, p90={results_corr['sofia_p90']:.4f}, p95={results_corr['sofia_p95']:.4f}")
    if not df_sofia.empty:
        print(f"SOFIA (k=3 / k=5):    mean={df_sofia['sofia_k3'].mean():.4f} / {df_sofia['sofia_k5'].mean():.4f}")
        print(f"Spearman (Cross/Same):{df_sofia['spearman_cross'].mean():.4f} / {df_sofia['spearman_same'].mean():.4f}")
    print(f"Beta Exclusion:       {results_corr['multivariate_coef_exclusion']:.4f} (SE_HC3={results_corr['multivariate_se_hc3_exclusion']:.4f})")
    print(f"95% CI (HC3):         [{results_corr['multivariate_ci_low_exclusion']:.4f}, {results_corr['multivariate_ci_high_exclusion']:.4f}]")
    print(f"p-value (HC3 / Perm): {results_corr['multivariate_p_value_exclusion']:.4e} / {results_corr['perm_p_value_exclusion']:.4e}")
    print(f"Partial R^2 (Excl):   {results_corr['multivariate_partial_r2_exclusion']:.4f}")
    print(f"Subpop (Deg-Matched): med_diff={results_corr['subpop_median_diff']:.4f}, Cliff_d={results_corr['subpop_cliffs_delta']:.4f}, MW_p={results_corr['subpop_mannwhitney_p']:.4e}")
    print(f"Within-Graph Excl*Hom:{results_corr['interaction_coef_excl_x_hom']:.4f} (SE={results_corr['interaction_se_hc3']:.4f}, p={results_corr['interaction_p_value']:.4e})")
    print("=" * 80)


if __name__ == "__main__":
    main()
