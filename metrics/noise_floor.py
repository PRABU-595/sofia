import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict
from .agreement import compute_jaccard, compute_overlap_at_k, compute_spearman


class NoiseFloorEstimator:
    """
    Estimates the baseline explanation agreement (noise floor) using independently trained
    full-neighborhood models initialized with different random seeds, evaluated on identical
    neighborhoods (Option A).
    """

    def __init__(self, n_models: int = 2):
        if n_models < 2:
            raise ValueError("NoiseFloorEstimator requires at least 2 independently trained full models.")
        self.n_models = n_models

    def estimate_from_explanations(
        self,
        all_runs_explanations: List[Dict[int, List[int]]],
        node_indices: List[int],
    ) -> Dict[int, float]:
        jaccard_nf, _, _, _ = self.estimate_all_from_explanations(all_runs_explanations, node_indices)
        return jaccard_nf

    def estimate_all_from_explanations(
        self,
        all_runs_explanations: List[Dict[int, List[int]]],
        node_indices: List[int],
    ) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float]]:
        """
        Computes pairwise Jaccard, Overlap@3, Overlap@5, and Spearman per node across
        independently trained full-neighborhood models' explanations.
        """
        n = len(all_runs_explanations)
        if n < 2:
            raise ValueError("At least 2 explanation sets are required to compute the noise floor.")

        j_agreements = defaultdict(list)
        o3_agreements = defaultdict(list)
        o5_agreements = defaultdict(list)
        sp_agreements = defaultdict(list)

        for i in range(n):
            for j in range(i + 1, n):
                exps_i = all_runs_explanations[i]
                exps_j = all_runs_explanations[j]

                for v in node_indices:
                    v_int = int(v)
                    if v_int in exps_i and v_int in exps_j:
                        l_i = exps_i[v_int]
                        l_j = exps_j[v_int]
                        jaccard = compute_jaccard(set(l_i), set(l_j))
                        if not np.isnan(jaccard):
                            j_agreements[v_int].append(jaccard)
                        ov = compute_overlap_at_k(l_i, l_j, k_values=[3, 5])
                        o3_agreements[v_int].append(ov[3])
                        o5_agreements[v_int].append(ov[5])
                        sp_agreements[v_int].append(compute_spearman(l_i, l_j))

        mean_j, mean_o3, mean_o5, mean_sp = {}, {}, {}, {}
        for v in node_indices:
            v_int = int(v)
            mean_j[v_int] = float(np.mean(j_agreements[v_int])) if j_agreements[v_int] else float('nan')
            mean_o3[v_int] = float(np.mean(o3_agreements[v_int])) if o3_agreements[v_int] else float('nan')
            mean_o5[v_int] = float(np.mean(o5_agreements[v_int])) if o5_agreements[v_int] else float('nan')
            mean_sp[v_int] = float(np.mean(sp_agreements[v_int])) if sp_agreements[v_int] else float('nan')

        return mean_j, mean_o3, mean_o5, mean_sp
