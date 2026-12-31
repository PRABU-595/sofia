"""Shared deterministic helpers for SOFIA Tests A-G.

Never overwrites outputs/fanout_sweep or outputs/influence_test.
All saves are atomic (write to .tmp then os.replace).
"""
import copy
import hashlib
import itertools
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

from explainers.gnn_explainer import get_gnn_explainer
from explainers.saliency_explainer import get_saliency_explainer

DEFAULT_CONFIGS = {
    'chameleon': 'configs/chameleon_aggressive.yaml',
    'tolokers': 'configs/tolokers_aggressive.yaml',
    'reddit': 'configs/reddit_aggressive.yaml',
}
SWEEP_FULL_SEEDS = [100, 101, 102]
REF_FULL_SEEDS = [300, 301, 302]
SWEEP_SAMPLED_SEEDS = [200, 201, 202, 203, 204]
SWEEP_FANOUTS = [[25, 25], [10, 10], [5, 5], [2, 2]]
AGGRESSIVENESS_MAP = {25: 0, 10: 1, 5: 2, 2: 3}
TOP_K = 10
EXPLAINER_SEED_BASE = 100000


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_csv_save(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(config_path: str) -> dict:
    with open('configs/base.yaml', 'r') as f:
        config = yaml.safe_load(f)
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            override = yaml.safe_load(f) or {}
        config = deep_update(config, override)
    return config


def dataset_hparams(ds: str, config_path: Optional[str] = None) -> dict:
    cfg = load_config(config_path or DEFAULT_CONFIGS[ds])
    return {
        'hidden_dim': int(cfg['model']['hidden_dim']),
        'num_layers': int(cfg['model']['num_layers']),
        'dropout': float(cfg['model']['dropout']),
        'lr': float(cfg['model']['lr']),
        'epochs': int(cfg['model']['epochs']),
        'batch_size': 256 if ds == 'reddit' else int(cfg['sampling']['batch_size']),
        'full_fanout': [500, 500] if ds == 'reddit' else [-1, -1],
        'exp_fanout': [500, 500] if ds == 'reddit' else [-1, -1],
        'explainer_lr': float(cfg['explainer'].get('lr', 0.01)),
        'compute_auc': (ds == 'tolokers'),
        'is_reddit': (ds == 'reddit'),
    }


def build_unique_in_neighbors(edge_index: torch.Tensor) -> Dict[int, List[int]]:
    row, col = edge_index.cpu().numpy()
    adj: Dict[int, Set[int]] = defaultdict(set)
    for src, dst in zip(row, col):
        s, d = int(src), int(dst)
        if s != d:
            adj[d].add(s)
    return {v: sorted(nbrs) for v, nbrs in adj.items()}


def load_sweep_nodes(sweep_root: str, ds: str, max_nodes: Optional[int] = None) -> List[int]:
    nodes_csv = os.path.join(sweep_root, ds, 'selected_nodes.csv')
    if not os.path.exists(nodes_csv):
        raise FileNotFoundError(f"Sweep selected_nodes.csv missing: {nodes_csv}")
    df = pd.read_csv(nodes_csv)
    nodes = [int(x) for x in df['node_id'].tolist()]
    if max_nodes is not None:
        nodes = nodes[:max_nodes]
    return nodes


def load_or_cache_subgraphs(
    sweep_root: str,
    ds: str,
    data_cpu,
    node_ids: Sequence[int],
    exp_fanout: List[int],
    cache_path: str,
    seed: int = 0,
) -> Dict[int, Dict[str, torch.Tensor]]:
    if os.path.exists(cache_path):
        sub = torch.load(cache_path, map_location='cpu', weights_only=False)
        if all(int(v) in sub for v in node_ids):
            return sub
    sweep_cache = os.path.join(sweep_root, ds, 'explanation_subgraphs.pt')
    if os.path.exists(sweep_cache):
        sub = torch.load(sweep_cache, map_location='cpu', weights_only=False)
        if all(int(v) in sub for v in node_ids):
            return {int(v): sub[int(v)] for v in node_ids}
    set_seed(seed)
    loader = NeighborLoader(
        data_cpu,
        num_neighbors=exp_fanout,
        batch_size=1,
        input_nodes=torch.tensor(list(node_ids), dtype=torch.long),
        shuffle=False,
        num_workers=0,
    )
    subgraphs = {}
    for batch in tqdm(loader, desc=f"Caching subgraphs ({ds})", leave=False):
        nid = int(batch.n_id[0].item())
        subgraphs[nid] = {
            'n_id': batch.n_id.cpu().contiguous(),
            'edge_index': batch.edge_index.cpu().contiguous(),
        }
    atomic_torch_save(subgraphs, cache_path)
    return subgraphs


class LogSoftmaxWrapper(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.base_model(x, edge_index), dim=-1)


def explain_all_in_neighbors(
    model: torch.nn.Module,
    data_x_cpu: torch.Tensor,
    subgraphs: Dict[int, Dict[str, torch.Tensor]],
    node_ids: Sequence[int],
    explainer_type: str,
    explainer_epochs: int = 100,
    explainer_lr: float = 0.01,
    top_k: int = TOP_K,
    explainer_seed_base: int = EXPLAINER_SEED_BASE,
    feature_noise_std: float = 0.0,
    noise_seed: int = 0,
    allow_small_degree: bool = False,
    desc: str = "Explaining",
) -> Tuple[Dict[int, Dict[int, float]], Dict[int, List[int]], Dict[int, int]]:
    """
    Explain using cached subgraphs and return:
      - scores_map[v] = {u: best_edge_mask_score} for EVERY direct in-neighbor u of v (u != v)
      - top_k_map[v] = top-k direct in-neighbors (descending by score)
      - deg_map[v] = number of unique direct in-neighbors available in subgraph

    Matches run_fanout_sweep.py exactly: sorts edge_mask on CPU with
    torch.argsort(edge_mask, descending=True) and enforces d > top_k and
    len(top_k_neighbors) == top_k unless allow_small_degree=True (Test F1 only).
    """
    # Explain a copy: PyG explainers leave state behind on the model
    model = copy.deepcopy(model)
    model.eval()
    device = next(model.parameters()).device
    wrapped = LogSoftmaxWrapper(model)
    if explainer_type == 'saliency':
        explainer = get_saliency_explainer(wrapped)
    elif explainer_type == 'gnnexplainer':
        explainer = get_gnn_explainer(wrapped, epochs=explainer_epochs, lr=explainer_lr)
    else:
        raise ValueError(f"Unknown explainer: {explainer_type}")

    x_source = data_x_cpu
    if feature_noise_std > 0.0:
        g = torch.Generator().manual_seed(noise_seed)
        x_source = data_x_cpu + torch.randn(data_x_cpu.shape, generator=g, dtype=data_x_cpu.dtype) * feature_noise_std

    scores_map: Dict[int, Dict[int, float]] = {}
    top_k_map: Dict[int, List[int]] = {}
    deg_map: Dict[int, int] = {}

    for nid in tqdm(node_ids, desc=desc, leave=False):
        v = int(nid)
        sub = subgraphs[v]
        n_id = sub['n_id']
        edge_index_cpu = sub['edge_index']
        row_np, col_np = edge_index_cpu.numpy()
        n_id_np = n_id.numpy()

        direct_in: Set[int] = set()
        for r_loc, c_loc in zip(row_np, col_np):
            if c_loc == 0 and r_loc != 0:
                u = int(n_id_np[r_loc])
                if u != v:
                    direct_in.add(u)
        d_avail = len(direct_in)
        if not allow_small_degree and d_avail <= top_k:
            raise RuntimeError(
                f"Node {v} has only {d_avail} direct in-neighbors in cached subgraph; "
                f"requires > {top_k} for chance-corrected agreement."
            )

        x_sub = x_source[n_id].to(device)
        edge_index_sub = edge_index_cpu.to(device)

        set_seed(explainer_seed_base + v)
        explanation = explainer(x_sub, edge_index_sub, index=0)
        edge_mask = explanation.edge_mask.detach().cpu()

        # Exact match to run_fanout_sweep.py: torch.argsort(edge_mask, descending=True) on CPU
        sorted_edges = torch.argsort(edge_mask, descending=True).numpy()
        nbr_scores: Dict[int, float] = {}
        top_nbrs: List[int] = []
        for e_idx in sorted_edges:
            r_loc = int(row_np[e_idx])
            c_loc = int(col_np[e_idx])
            if c_loc == 0 and r_loc != 0:
                u = int(n_id_np[r_loc])
                if u != v and u not in nbr_scores:
                    nbr_scores[u] = float(edge_mask[e_idx].item())
                    if len(top_nbrs) < top_k:
                        top_nbrs.append(u)

        if not allow_small_degree and len(top_nbrs) != top_k:
            raise RuntimeError(
                f"Node {v} yielded {len(top_nbrs)} top neighbors instead of {top_k} "
                f"(available direct in-neighbors={d_avail})."
            )

        scores_map[v] = nbr_scores
        top_k_map[v] = top_nbrs
        deg_map[v] = len(nbr_scores)

    return scores_map, top_k_map, deg_map


def explain_cached(
    cache_path: Optional[str],
    *args,
    **kwargs,
):
    if cache_path and os.path.exists(cache_path):
        return torch.load(cache_path, map_location='cpu', weights_only=False)
    shared = _shared_cache_path(cache_path, args, kwargs) if cache_path else None
    if shared and os.path.exists(shared):
        out = torch.load(shared, map_location='cpu', weights_only=False)
    else:
        out = explain_all_in_neighbors(*args, **kwargs)
        if shared:
            atomic_torch_save(out, shared)
    if cache_path:
        atomic_torch_save(out, cache_path)
    return out


def _shared_cache_path(cache_path, args, kwargs):
    """Same weights, nodes, subgraphs and settings give the same file, so tests
    can share explanations. Smoke tests get their own folder."""
    model, x_cpu, subgraphs, nodes, exp = args[:5]
    h = hashlib.sha256()
    h.update(type(model).__name__.encode())
    for k, t in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    h.update(repr((tuple(x_cpu.shape), [int(v) for v in nodes], exp, args[5:],
                   sorted((k, v) for k, v in kwargs.items() if k != 'desc'))).encode())
    for v in nodes:
        h.update(subgraphs[int(v)]['n_id'].numpy().tobytes())
        h.update(subgraphs[int(v)]['edge_index'].numpy().tobytes())
    parts = os.path.normpath(cache_path).split(os.sep)
    root = 'tests_smoke' if 'tests_smoke' in parts else 'tests' if 'tests' in parts else None
    if root is None:
        return None
    base = os.sep.join(parts[:parts.index(root) + 1])
    return os.path.join(base, '_shared_explanations', h.hexdigest()[:32] + '.pt')


def bootstrap_gap_ci(exps_a, exps_b, node_ids, deg_map, n_boot=2000, seed=0, k=TOP_K):
    """95% interval of (within-A - between-A-and-B), resampling trained models."""
    def mean_a(p, q):
        return float(np.mean([chance_corrected_agreement(p[v], q[v], deg_map[v], k) for v in node_ids]))
    na, nb = len(exps_a), len(exps_b)
    aa = np.array([[mean_a(p, q) if i != j else np.nan for j, q in enumerate(exps_a)] for i, p in enumerate(exps_a)])
    ab = np.array([[mean_a(p, q) for q in exps_b] for p in exps_a])
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_boot:
        i, j = rng.integers(0, na, na), rng.integers(0, nb, nb)
        w = aa[np.ix_(i, i)]
        if not np.all(np.isnan(w)):
            out.append(np.nanmean(w) - ab[np.ix_(i, j)].mean())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def chance_corrected_agreement(set_a: Sequence[int], set_b: Sequence[int], d: int, k: int = TOP_K) -> float:
    if d <= k:
        raise ValueError(f"Chance-corrected agreement undefined for d={d} <= k={k}")
    o = len(set(set_a) & set(set_b))
    base = k / float(d)
    return float((o / float(k) - base) / (1.0 - base))


def raw_jaccard(set_a: Sequence[int], set_b: Sequence[int]) -> float:
    sa, sb = set(set_a), set(set_b)
    union = len(sa | sb)
    if union == 0:
        return float('nan')
    return float(len(sa & sb) / union)


def mean_pairwise_within(
    exps: Sequence[Dict[int, List[int]]],
    node_ids: Sequence[int],
    deg_map: Dict[int, int],
    k: int = TOP_K,
    use_raw_jaccard: bool = False,
) -> Dict[int, float]:
    pairs = list(itertools.combinations(range(len(exps)), 2))
    out: Dict[int, float] = {}
    empty_pairs = 0
    for v in node_ids:
        vals = []
        d = deg_map[v]
        for i, j in pairs:
            if use_raw_jaccard:
                jv = raw_jaccard(exps[i][v], exps[j][v])
                if np.isnan(jv):
                    empty_pairs += 1
                else:
                    vals.append(jv)
            else:
                vals.append(chance_corrected_agreement(exps[i][v], exps[j][v], d=d, k=k))
        out[v] = float(np.mean(vals)) if vals else float('nan')
    if use_raw_jaccard and empty_pairs > 0:
        print(f"  [WARN] mean_pairwise_within excluded {empty_pairs} empty-empty raw Jaccard pairs.")
    return out


def mean_pairwise_between(
    exps_a: Sequence[Dict[int, List[int]]],
    exps_b: Sequence[Dict[int, List[int]]],
    node_ids: Sequence[int],
    deg_map: Dict[int, int],
    k: int = TOP_K,
    use_raw_jaccard: bool = False,
) -> Dict[int, float]:
    out: Dict[int, float] = {}
    empty_pairs = 0
    for v in node_ids:
        vals = []
        d = deg_map[v]
        for ea in exps_a:
            for eb in exps_b:
                if use_raw_jaccard:
                    jv = raw_jaccard(ea[v], eb[v])
                    if np.isnan(jv):
                        empty_pairs += 1
                    else:
                        vals.append(jv)
                else:
                    vals.append(chance_corrected_agreement(ea[v], eb[v], d=d, k=k))
        out[v] = float(np.mean(vals)) if vals else float('nan')
    if use_raw_jaccard and empty_pairs > 0:
        print(f"  [WARN] mean_pairwise_between excluded {empty_pairs} empty-empty raw Jaccard pairs.")
    return out


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: (np.isnan(kv[1]), kv[1]))
    adjusted = [float('nan')] * m
    running_max = 0.0
    valid_count = sum(1 for _, p in indexed if not np.isnan(p))
    rank = 0
    for orig_idx, p in indexed:
        if np.isnan(p):
            adjusted[orig_idx] = float('nan')
            continue
        adj = min(1.0, (valid_count - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
        rank += 1
    return adjusted


def bootstrap_ci_mean_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    paired: bool = False,
) -> Tuple[float, float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    point = float(np.mean(a) - np.mean(b))
    boots = np.empty(n_boot, dtype=float)
    if paired:
        diff = a - b
        n = len(diff)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[i] = np.mean(diff[idx])
    else:
        na, nb = len(a), len(b)
        for i in range(n_boot):
            ia = rng.integers(0, na, size=na)
            ib = rng.integers(0, nb, size=nb)
            boots[i] = np.mean(a[ia]) - np.mean(b[ib])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def bootstrap_ci_slope(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    point = float(np.polyfit(x, y, 1)[0])
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(x[idx]) == 0:
            boots[i] = float('nan')
        else:
            boots[i] = float(np.polyfit(x[idx], y[idx], 1)[0])
    boots = boots[~np.isnan(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


@torch.no_grad()
def eval_full_inference(model, data, mask, exact=None, compute_auc: bool = False) -> Tuple[float, float]:
    model.eval()
    if exact is not None:
        from models.exact_full import predict_exact_full
        preds = predict_exact_full(model, exact)
        return float((preds[mask] == data.y[mask]).float().mean().item()), float('nan')
    logits = model(data.x, data.edge_index)
    preds = logits.argmax(dim=-1)
    y_true = data.y[mask].cpu().numpy()
    acc = float((preds[mask].cpu().numpy() == y_true).mean())
    auc = float('nan')
    if compute_auc and logits.shape[-1] == 2 and len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, F.softmax(logits[mask], dim=-1)[:, 1].cpu().numpy()))
    return acc, auc


def run_unit_tests() -> None:
    """Unit tests for common_tests.py matching run_fanout_sweep.py exactly."""
    import math
    from types import SimpleNamespace
    from experiments.run_fanout_sweep import explain_with_cached_subgraphs
    import experiments.run_fanout_sweep as rfs

    global get_saliency_explainer
    print("Running common_tests.py unit tests...")

    # 1. raw_jaccard([], []) returns NaN
    assert math.isnan(raw_jaccard([], [])), "raw_jaccard([], []) must return NaN"
    assert abs(raw_jaccard([1, 2], [2, 3]) - (1.0 / 3.0)) < 1e-12
    print("  [PASS] raw_jaccard([], []) returns NaN.")

    # 2. Tied scores match explain_with_cached_subgraphs (torch.argsort descending)
    class _TiedExplainer:
        def __call__(self, x, edge_index, index=0):
            # Force deliberate ties across direct in-neighbors
            m = torch.tensor([0.5, 0.5, 0.2, 0.5, 0.8, 0.8, 0.5, 0.5, 0.1, 0.5, 0.5, 0.5], dtype=torch.float32)
            return SimpleNamespace(edge_mask=m)

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, edge_index):
            return x

    orig_ct_get = get_saliency_explainer
    orig_rfs_get = rfs.get_saliency_explainer
    try:
        get_saliency_explainer = lambda m: _TiedExplainer()
        rfs.get_saliency_explainer = lambda m: _TiedExplainer()
        n_id = torch.arange(13, dtype=torch.long)
        edge_index = torch.tensor([list(range(1, 13)), [0] * 12], dtype=torch.long)
        subgraphs = {0: {'n_id': n_id, 'edge_index': edge_index}}
        x_cpu = torch.zeros(13, 2)
        dummy = _DummyModel()

        _, tk_common, d_common = explain_all_in_neighbors(
            dummy, x_cpu, subgraphs, [0], 'saliency', top_k=10, allow_small_degree=False
        )
        tk_sweep, d_sweep = explain_with_cached_subgraphs(
            dummy, x_cpu, subgraphs, [0], 'saliency', explainer_epochs=1, explainer_lr=0.01, top_k=10
        )
        assert tk_common[0] == tk_sweep[0], f"Tie ordering mismatch: common={tk_common[0]} vs sweep={tk_sweep[0]}"
        assert d_common[0] == d_sweep[0] == 12
        print("  [PASS] Tied-score ordering matches run_fanout_sweep.explain_with_cached_subgraphs identically.")

        # 3. Degree <= 10 raises RuntimeError when allow_small_degree=False
        small_sub = {0: {'n_id': torch.arange(6, dtype=torch.long),
                         'edge_index': torch.tensor([[1, 2, 3, 4, 5], [0, 0, 0, 0, 0]], dtype=torch.long)}}
        raised = False
        try:
            explain_all_in_neighbors(dummy, torch.zeros(6, 2), small_sub, [0], 'saliency', top_k=10, allow_small_degree=False)
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError for d <= top_k when allow_small_degree=False"
        print("  [PASS] Degree <= top_k raises RuntimeError when allow_small_degree=False.")
    finally:
        get_saliency_explainer = orig_ct_get
        rfs.get_saliency_explainer = orig_rfs_get

    print("ALL COMMON_TESTS UNIT TESTS PASSED!")


if __name__ == '__main__':
    import sys
    if '--run-unit-tests' in sys.argv:
        run_unit_tests()
