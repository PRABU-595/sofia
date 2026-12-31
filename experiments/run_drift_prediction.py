"""Test E (Predicting Drift via Hidden Share H) from TESTS_PLAN.md.

Descriptive, no training. Fits a non-decreasing isotonic curve of mean_gap on H
using ONLY the 4 GraphSAGE fan-out levels, then predicts D1 (GAT) and D3 (Edge Drop)
without refitting.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.common_tests import SWEEP_FANOUTS, atomic_csv_save

DROP_QS = [0.75, 0.50, 0.25, 0.10]


def hidden_share_fanout(degrees: np.ndarray, fanout: int) -> float:
    d = np.asarray(degrees, dtype=float)
    return float(1.0 - np.mean(np.minimum(float(fanout), d) / d))


def fit_and_predict_isotonic(h_train: np.ndarray, y_train: np.ndarray, h_test: np.ndarray) -> np.ndarray:
    iso = IsotonicRegression(increasing=True, out_of_bounds='clip')
    iso.fit(h_train, y_train)
    return iso.predict(h_test)


def run_unit_tests() -> None:
    print("Running Test E unit tests...")
    d = np.array([10, 20, 40])
    assert abs(hidden_share_fanout(d, 5) - (1.0 - np.mean([0.5, 0.25, 0.125]))) < 1e-12
    assert hidden_share_fanout(d, 50) == 0.0
    preds = fit_and_predict_isotonic(np.array([0.1, 0.3, 0.6, 0.8]), np.array([0.02, 0.06, 0.12, 0.20]), np.array([0.0, 0.2, 0.9]))
    assert abs(preds[0] - 0.02) < 1e-12 and abs(preds[1] - 0.04) < 1e-12 and abs(preds[2] - 0.20) < 1e-12
    print("  [PASS] Hidden share & isotonic interpolation/clipping verified.")
    print("ALL TEST E UNIT TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SOFIA Test E: Predicting Drift")
    parser.add_argument('--sweep-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--test-d-root', type=str, default='outputs/tests/test_d')
    parser.add_argument('--output-root', type=str, default='outputs/tests/test_e')
    parser.add_argument('--run-unit-tests', action='store_true')
    args = parser.parse_args()

    if args.run_unit_tests:
        run_unit_tests()
        return

    os.makedirs(args.output_root, exist_ok=True)
    rows = []
    for ds in ['chameleon', 'tolokers']:
        nodes_csv = os.path.join(args.sweep_root, ds, 'selected_nodes.csv')
        if not os.path.exists(nodes_csv):
            continue
        degs = pd.read_csv(nodes_csv)['unique_in_degree'].values
        h_sage = np.array([hidden_share_fanout(degs, f[0]) for f in SWEEP_FANOUTS])

        for exp in ['saliency', 'gnnexplainer']:
            s_csv = os.path.join(args.sweep_root, ds, f'explainer_{exp}', 'fanout_level_summary.csv')
            if not os.path.exists(s_csv):
                continue
            df_s = pd.read_csv(s_csv).sort_values('aggressiveness')
            y_sage = df_s['mean_gap'].values
            base_pred = float(np.mean(y_sage))

            for setting in ['D1_GAT', 'D3_EDGEDROP']:
                d_csv = os.path.join(args.test_d_root, setting, f'{ds}_level_summary.csv')
                if not os.path.exists(d_csv):
                    continue
                df_d = pd.read_csv(d_csv)
                df_d = df_d[df_d['explainer'] == exp].sort_values('aggressiveness')
                y_true = df_d['mean_gap'].values
                if setting == 'D1_GAT':
                    gd = pd.read_csv(os.path.join(args.test_d_root, setting, f'{ds}_nodes.csv'))['unique_in_degree'].values
                    h_test = np.array([hidden_share_fanout(gd, f[0]) for f in SWEEP_FANOUTS])
                else:
                    h_test = np.array([1.0 - q for q in DROP_QS])
                y_pred = fit_and_predict_isotonic(h_sage, y_sage, h_test)
                mae_iso = float(np.mean(np.abs(y_true - y_pred)))
                mae_base = float(np.mean(np.abs(y_true - base_pred)))
                rows.append({
                    'dataset': ds, 'explainer': exp, 'target_setting': setting,
                    'mae_isotonic': mae_iso, 'mae_mean_baseline': mae_base,
                    'mae_improvement': mae_base - mae_iso,
                })

    if rows:
        df_out = pd.DataFrame(rows)
        atomic_csv_save(df_out, os.path.join(args.output_root, 'test_e_prediction_mae.csv'))
        print("\nTEST E: ISOTONIC DRIFT PREDICTION MAE")
        print(df_out.to_string(index=False))
    else:
        print("No Test D summaries found yet; run Test D before Test E.")


if __name__ == '__main__':
    main()
