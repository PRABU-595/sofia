from collections import defaultdict
import torch
from tqdm import tqdm
from torch_geometric.loader import NeighborLoader
from .gnn_explainer import get_gnn_explainer
from .saliency_explainer import get_saliency_explainer


class ExplanationRunner:
    def __init__(self, explainer_config, num_layers: int = 2):
        self.epochs = explainer_config.get('epochs', 100)
        self.lr = explainer_config.get('lr', 0.01)
        self.top_k = explainer_config.get('top_k', 10)
        self.type = explainer_config.get('type', 'gnnexplainer')
        self.num_layers = num_layers
        self.exp_fanout = explainer_config.get('fanout', [-1] * num_layers)

    @staticmethod
    def _build_full_adj(edge_index: torch.Tensor):
        full_adj = defaultdict(set)
        row, col = edge_index.cpu().numpy()
        for r, c in zip(row, col):
            full_adj[int(c)].add(int(r))
        return full_adj

    def _run_explainer(self, model, data, node_indices, desc="Explaining"):
        if self.type == 'saliency':
            explainer = get_saliency_explainer(model)
        elif self.type == 'gnnexplainer':
            explainer = get_gnn_explainer(model, epochs=self.epochs, lr=self.lr)
        else:
            raise ValueError(f"Unknown explainer type: '{self.type}'. Use 'saliency' or 'gnnexplainer'.")

        explanation_bundle = {}
        model.eval()

        class ModelWrapper(torch.nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.base_model = base_model

            def forward(self, x, edge_index):
                return torch.log_softmax(self.base_model(x, edge_index), dim=-1)

        wrapped_model = ModelWrapper(model)
        explainer.model = wrapped_model

        full_adj = self._build_full_adj(data.edge_index)

        # Use full-neighborhood access ([-1] * num_layers) by default for explanation
        loader = NeighborLoader(
            data,
            num_neighbors=self.exp_fanout,
            batch_size=1,
            input_nodes=torch.tensor(node_indices, dtype=torch.long),
            shuffle=False,
            num_workers=0,
        )

        device = next(model.parameters()).device

        for batch in tqdm(loader, desc=desc, leave=False):
            batch = batch.to(device)
            node_id_int = batch.n_id[0].item()
            eligible_1hop = full_adj.get(node_id_int, set())

            explanation = explainer(batch.x, batch.edge_index, index=0)
            edge_mask = explanation.edge_mask

            row, col = batch.edge_index
            sorted_edges = torch.argsort(edge_mask, descending=True)

            top_k_neighbors = []
            seen = set()
            for edge_idx in sorted_edges:
                idx_val = edge_idx.item()
                src_orig = batch.n_id[row[idx_val].item()].item()
                dst_orig = batch.n_id[col[idx_val].item()].item()

                candidate = None
                if dst_orig == node_id_int and src_orig != node_id_int:
                    candidate = src_orig
                elif src_orig == node_id_int and dst_orig != node_id_int:
                    candidate = dst_orig

                # F3: Restrict to true 1-hop neighbors of the focal node
                if candidate is not None and candidate in eligible_1hop and candidate not in seen:
                    seen.add(candidate)
                    top_k_neighbors.append(candidate)
                    if len(top_k_neighbors) >= self.top_k:
                        break

            explanation_bundle[node_id_int] = top_k_neighbors

        return explanation_bundle

    def run(self, model, data, node_indices, desc="Explaining"):
        return self._run_explainer(model, data, node_indices, desc=desc)
