import torch
import pandas as pd
from collections import defaultdict
from torch_geometric.utils import degree
def _create_inner_dict():
    return defaultdict(int)

class ExclusionTracker:
    def __init__(self, num_nodes: int):
        self.num_nodes = num_nodes
        self.neighbor_sampled_count = defaultdict(_create_inner_dict)
        self.target_appearances = torch.zeros(num_nodes, dtype=torch.long)
        self.total_neighbors_sampled = torch.zeros(num_nodes, dtype=torch.long)
        self.full_adj = None
        
    def _build_adj(self, full_edge_index):
        if self.full_adj is None:
            self.full_adj = defaultdict(set)
            row, col = full_edge_index.cpu().numpy()
            for r, c in zip(row, col):
                self.full_adj[c].add(r)
                
    def record_batch(self, batch, full_edge_index):
        self._build_adj(full_edge_index)
        n_id = batch.n_id.cpu().numpy()
        batch_row, batch_col = batch.edge_index.cpu().numpy()
        
        global_row = n_id[batch_row]
        global_col = n_id[batch_col]
        
        sampled_adj = defaultdict(set)
        for r, c in zip(global_row, global_col):
            sampled_adj[c].add(r)
            
        unique_targets = set(global_col)
        
        for v in unique_targets:
            self.target_appearances[v] += 1
            sampled_neighbors = sampled_adj[v]
            self.total_neighbors_sampled[v] += len(sampled_neighbors)
            for u in sampled_neighbors:
                self.neighbor_sampled_count[v][u] += 1
            
    def compute_exclusion_rate(self):
        rate = torch.zeros(self.num_nodes, dtype=torch.float)
        possible = torch.zeros(self.num_nodes, dtype=torch.long)
        for v in range(self.num_nodes):
            if self.target_appearances[v] > 0:
                possible[v] = self.target_appearances[v] * len(self.full_adj[v])
                
        mask = possible > 0
        rate[mask] = (possible[mask] - self.total_neighbors_sampled[mask]).float() / possible[mask].float()
        return rate
        
    def get_influential_exclusion_details(self, node_id: int, top_k_list: list):
        """Return (mean_exclusion_fraction, effective_excluded_count, lost_top3_any)."""
        if len(top_k_list) == 0 or self.target_appearances[node_id] == 0:
            return float('nan'), float('nan'), float('nan')

        eligible_neighbors = (
            [u for u in top_k_list if u in self.full_adj[node_id]]
            if self.full_adj is not None
            else list(top_k_list)
        )
        if len(eligible_neighbors) == 0:
            return float('nan'), float('nan'), float('nan')

        apps = float(self.target_appearances[node_id])
        exclusions = [1.0 - (self.neighbor_sampled_count[node_id].get(u, 0) / apps) for u in eligible_neighbors]
        mean_frac = float(sum(exclusions) / len(exclusions))
        eff_count = float(sum(exclusions))
        top3_excl = exclusions[:3]
        lost_top3 = 1.0 if any(e > 0.5 for e in top3_excl) else 0.0
        return mean_frac, eff_count, lost_top3

    def get_influential_exclusion_score(self, node_id: int, top_k_explanation: set) -> float:
        mean_frac, _, _ = self.get_influential_exclusion_details(node_id, list(top_k_explanation))
        return mean_frac

    def get_dataframe(self, explanation_bundle, degree_per_node, homophily_per_node):
        exclusion_rates = self.compute_exclusion_rate().numpy()
        degree_per_node = degree_per_node.numpy()
        homophily_per_node = homophily_per_node.numpy()

        records = []
        for v in range(self.num_nodes):
            if self.target_appearances[v] > 0 and v in explanation_bundle:
                top_k = list(explanation_bundle[v])
                inf_score, inf_count, lost_top3 = self.get_influential_exclusion_details(v, top_k)

                records.append({
                    'node_id': v,
                    'degree': degree_per_node[v],
                    'exclusion_rate': exclusion_rates[v],
                    'influential_exclusion_score': inf_score,
                    'influential_excluded_count': inf_count,
                    'lost_top3_any': lost_top3,
                    'homophily': homophily_per_node[v]
                })

        return pd.DataFrame(records)