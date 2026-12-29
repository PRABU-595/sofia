"""Part A: Finish the fan-out sweep (no retraining).

1. Normalize Reddit full-model fanout label from '500x500' to 'exact_full' in CSVs.
2. Re-evaluate every saved sweep model with FULL-neighborhood inference
   (reddit: predict_exact_full; chameleon/tolokers: [-1, -1]).
3. Build mean_a_same table for all 6 dataset x explainer cells.
4. Generate mean_gap vs fan-out figure with SD bars (3 datasets x 2 explainers).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from experiments.run_fanout_sweep import DEFAULT_CONFIGS, load_config
from models.exact_full import ExactFullSAGE, predict_exact_full
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled


@torch.no_grad()
def eval_full_inference_standard(model, data, mask, compute_auc=False):
    model.eval()
    logits = model(data.x, data.edge_index)
    preds = logits.argmax(dim=-1)
    y_true = data.y[mask].cpu().numpy()
    y_pred = preds[mask].cpu().numpy()
    acc = float((y_true == y_pred).mean())
    auc = float('nan')
    if compute_auc and logits.shape[-1] == 2 and len(np.unique(y_true)) == 2:
        probs_pos = F.softmax(logits[mask], dim=-1)[:, 1].cpu().numpy()
        auc = float(roc_auc_score(y_true, probs_pos))
    return acc, auc


def fix_reddit_labels(output_root: str) -> None:
    metrics_csv = os.path.join(output_root, 'reddit', 'models_metrics.csv')
    if not os.path.exists(metrics_csv):
        return
    df = pd.read_csv(metrics_csv)
    mask = (df['model_type'] == 'full') & (df['fanout'] != 'exact_full')
    if mask.any():
        df.loc[mask, 'fanout'] = 'exact_full'
        df.to_csv(metrics_csv, index=False)
        print(f"Updated {int(mask.sum())} Reddit full-model rows to fanout='exact_full' in {metrics_csv}")


def main() -> None:
    output_root = 'outputs/fanout_sweep'
    datasets = ['chameleon', 'tolokers', 'reddit']
    explainers = ['saliency', 'gnnexplainer']
    fanout_order = ['exact_full', '-1x-1', '25x25', '10x10', '5x5', '2x2']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = DatasetLoader(root='./data')

    fix_reddit_labels(output_root)

    # 1. Re-evaluate every saved sweep model with FULL-neighborhood inference
    eval_rows = []
    for ds in datasets:
        ds_dir = os.path.join(output_root, ds)
        metrics_csv = os.path.join(ds_dir, 'models_metrics.csv')
        models_dir = os.path.join(ds_dir, 'models')
        if not os.path.exists(metrics_csv):
            print(f"[WARN] Missing {metrics_csv}, skipping {ds}")
            continue

        cfg = load_config(DEFAULT_CONFIGS[ds])
        hidden_dim = int(cfg['model']['hidden_dim'])
        num_layers = int(cfg['model']['num_layers'])
        dropout = float(cfg['model']['dropout'])
        compute_auc = (ds == 'tolokers')

        bundle = loader.load(ds)
        data = bundle.data.to(device)
        in_channels = data.num_features
        out_channels = int(data.y.max().item()) + 1
        exact = ExactFullSAGE(data.x, data.edge_index) if ds == 'reddit' else None

        df_m = pd.read_csv(metrics_csv)
        for _, row in df_m.iterrows():
            m_type = str(row['model_type'])
            f_label = str(row['fanout'])
            seed = int(row['seed'])
            if m_type == 'full':
                ckpt = os.path.join(models_dir, f"full_seed_{seed}.pt")
                model = GNNFull(in_channels, hidden_dim, out_channels, num_layers=num_layers, dropout=dropout, seed=seed).to(device)
            else:
                ckpt = os.path.join(models_dir, f"sampled_{f_label}_seed_{seed}.pt")
                model = GNNSampled(in_channels, hidden_dim, out_channels, num_layers=num_layers, dropout=dropout, seed=seed).to(device)

            if not os.path.exists(ckpt):
                print(f"[WARN] Missing checkpoint {ckpt}")
                continue
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

            if ds == 'reddit':
                preds = predict_exact_full(model, exact)
                tm = data.test_mask
                full_acc = float((preds[tm] == data.y[tm]).float().mean().item())
                full_auc = float('nan')
            else:
                full_acc, full_auc = eval_full_inference_standard(model, data, data.test_mask, compute_auc=compute_auc)

            eval_rows.append({
                'dataset': ds,
                'model_type': m_type,
                'fanout': f_label,
                'aggressiveness': int(row['aggressiveness']),
                'seed': seed,
                'sampled_inf_acc': float(row['test_acc']),
                'full_inf_acc': full_acc,
                'sampled_inf_roc_auc': float(row['test_roc_auc']) if not pd.isna(row['test_roc_auc']) else float('nan'),
                'full_inf_roc_auc': full_auc,
            })
            del model

        del exact, data
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(os.path.join(output_root, 'full_inference_eval_raw.csv'), index=False)

    df_eval_summary = (
        df_eval.groupby(['dataset', 'model_type', 'fanout', 'aggressiveness'], as_index=False)
        .agg(
            n_models=('seed', 'count'),
            sampled_acc_mean=('sampled_inf_acc', 'mean'),
            sampled_acc_sd=('sampled_inf_acc', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            full_acc_mean=('full_inf_acc', 'mean'),
            full_acc_sd=('full_inf_acc', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            sampled_auc_mean=('sampled_inf_roc_auc', 'mean'),
            full_auc_mean=('full_inf_roc_auc', 'mean'),
        )
        .sort_values(['dataset', 'aggressiveness'])
    )
    df_eval_summary.to_csv(os.path.join(output_root, 'full_inference_eval_table.csv'), index=False)

    print("\n" + "=" * 95)
    print("PART A.3: SAMPLED vs FULL-NEIGHBORHOOD INFERENCE (TEST ACCURACY & TOLOKERS ROC-AUC)")
    print("=" * 95)
    print(df_eval_summary.to_string(index=False))

    # 2. mean_a_same table for all 6 dataset x explainer cells
    a_same_rows = []
    for ds in datasets:
        for exp in explainers:
            raw_path = os.path.join(output_root, ds, f'explainer_{exp}', 'raw_node_model_metrics.csv')
            mdl_path = os.path.join(output_root, ds, f'explainer_{exp}', 'model_level_summary.csv')
            if not os.path.exists(raw_path) or not os.path.exists(mdl_path):
                continue
            df_raw = pd.read_csv(raw_path)
            # Deduplicate by node_id because a_same is constant per node across sampled models
            df_nodes = df_raw.drop_duplicates(subset=['node_id'])
            a_same_rows.append({
                'dataset': ds,
                'explainer': exp,
                'n_nodes': int(len(df_nodes)),
                'mean_a_same': float(df_nodes['a_same'].mean()),
                'sd_a_same_across_nodes': float(df_nodes['a_same'].std(ddof=1)),
                'median_a_same': float(df_nodes['a_same'].median()),
            })

    df_a_same = pd.DataFrame(a_same_rows)
    df_a_same.to_csv(os.path.join(output_root, 'mean_a_same_table.csv'), index=False)
    print("\n" + "=" * 95)
    print("PART A.4: BASELINE FULL-VS-FULL AGREEMENT (mean_a_same) ACROSS ALL 6 CELLS")
    print("=" * 95)
    print(df_a_same.to_string(index=False))

    # 3. Figure: mean_gap vs fan-out with SD bars (3 datasets x 2 explainers)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    x_labels = ['[25,25]', '[10,10]', '[5,5]', '[2,2]']
    x_vals = [0, 1, 2, 3]
    colors = {'saliency': '#1f77b4', 'gnnexplainer': '#d62728'}
    markers = {'saliency': 'o', 'gnnexplainer': 's'}
    labels = {'saliency': 'Saliency', 'gnnexplainer': 'GNNExplainer'}

    for ax, ds in zip(axes, datasets):
        for exp in explainers:
            sum_path = os.path.join(output_root, ds, f'explainer_{exp}', 'fanout_level_summary.csv')
            if not os.path.exists(sum_path):
                continue
            df_s = pd.read_csv(sum_path).sort_values('aggressiveness')
            ax.errorbar(
                df_s['aggressiveness'].values,
                df_s['mean_gap'].values,
                yerr=df_s['sd_gap'].values,
                color=colors[exp],
                marker=markers[exp],
                capsize=4,
                linewidth=2,
                markersize=6,
                label=labels[exp],
            )
        ax.axhline(0.0, color='gray', linestyle='--', linewidth=0.9, alpha=0.7)
        ax.set_title(ds.capitalize(), fontsize=12, fontweight='bold')
        ax.set_xticks(x_vals)
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_xlabel('Training Fan-Out', fontsize=10)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel('Mean Explanation Gap ($A_{\\mathrm{same}} - A_{\\mathrm{cross}}$)', fontsize=10)
    axes[0].legend(frameon=True, loc='upper left')
    fig.suptitle('Controlled Fan-Out Sweep: Explanation Drift vs Sampling Aggressiveness (mean $\\pm$ SD across 5 seeds)', fontsize=12, y=1.02)
    plt.tight_layout()

    png_path = os.path.join(output_root, 'fanout_gap_figure.png')
    pdf_path = os.path.join(output_root, 'fanout_gap_figure.pdf')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    print(f"\nSaved figure -> {png_path} and {pdf_path}")


if __name__ == '__main__':
    main()
