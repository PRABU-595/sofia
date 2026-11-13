import math
import pandas as pd


class InstabilityIndex:
    """
    Computes the SOFIA-Index per node:
        SOFIA(v) = (J_same(v) - J_cross(v)) / (J_same(v) + eps)
    Nodes with missing/NaN Jaccard or J_same < min_same_jaccard are excluded
    to avoid instability from near-zero baselines.
    """

    def __init__(self, eps: float = 1e-6, min_same_jaccard: float = 0.10):
        self.eps = eps
        self.min_same_jaccard = min_same_jaccard
        self.last_stats = {}

    def compute(self, df_metadata: pd.DataFrame, cross_model_jaccard: dict, same_model_jaccard: dict) -> pd.DataFrame:
        records = []
        n_input = 0
        n_nan = 0
        n_low_baseline = 0

        for _, row in df_metadata.iterrows():
            n_input += 1
            v = int(row['node_id'])
            j_cross = cross_model_jaccard.get(v, None)
            j_same = same_model_jaccard.get(v, None)

            if j_cross is None or j_same is None or math.isnan(j_cross) or math.isnan(j_same):
                n_nan += 1
                continue

            if j_same < self.min_same_jaccard:
                n_low_baseline += 1
                continue

            sofia_index = (j_same - j_cross) / (j_same + self.eps)

            row_dict = row.to_dict()
            row_dict['jaccard_cross'] = j_cross
            row_dict['jaccard_same'] = j_same
            row_dict['sofia_index'] = sofia_index
            records.append(row_dict)

        self.last_stats = {
            'n_input_nodes': n_input,
            'n_nan_jaccard': n_nan,
            'n_dropped_low_baseline': n_low_baseline,
            'n_retained': len(records),
            'min_same_jaccard': self.min_same_jaccard,
        }

        return pd.DataFrame(records)
