"""Controlled Influential-Neighbor Deletion Test (pre-specified in INFLUENCE_PLAN.md).

Tests whether deleting the TOP most influential incoming edges during training
causes larger explanation drift than deleting RANDOM or LEAST influential edges,
holding deletion count m = floor(0.2 * d) identically matched per node.
"""
import argparse
import itertools
import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dataset_loader import DatasetLoader
from explainers.gnn_explainer import get_gnn_explainer
from explainers.saliency_explainer import get_saliency_explainer
from models.exact_full import ExactFullSAGE, predict_exact_full, train_exact_full
from models.gnn_full import GNNFull
from models.gnn_sampled import GNNSampled
from models.train import train_sampled

DEFAULT_CONFIGS = {
    'chameleon': 'configs/chameleon_aggressive.yaml',
    'tolokers': 'configs/tolokers_aggressive.yaml',
    'reddit': 'configs/reddit_aggressive.yaml',
}
REF_SEEDS = [300, 301, 302]
SWEEP_FULL_SEEDS = [100, 101, 102]
ARM_SEEDS = list(range(400, 408))  # 8 seeds: 400..407
ARMS = ['TOP', 'RANDOM', 'LEAST']
TRAIN_FANOUT = [5, 5]
TOP_K = 5
MIN_DEG_DELETE = 5
MIN_REMAINING = 11
MIN_FULL_DEG = 11
MAX_FULL_DEG = 500
MAX_NODES = 300


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def build_unique_in_neighbors(edge_index: torch.Tensor) -> Dict[int, List[int]]:
    """Return sorted list of unique direct in-neighbors (excluding self-loops) per node."""
    row, col = edge_index.cpu().numpy()
    adj: Dict[int, Set[int]] = defaultdict(set)
    for src, dst in zip(row, col):
        s, d = int(src), int(dst)
        if s != d:
            adj[d].add(s)
    return {v: sorted(nbrs) for v, nbrs in adj.items()}


@torch.no_grad()
def compute_layer2_loo_scores(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    chunk_nodes: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact leave-one-out influence score for every directed incoming edge u -> v (u != v):
      score(u -> v) = |logit_c(v) - logit_c^{(-u)}(v)|
    holding first-layer embeddings h = relu(conv0(x, edge_index)) fixed (eval mode),
    where c = argmax_k logit_k(v) is v's predicted class.

    Returns aligned numpy arrays (src_arr, dst_arr, score_arr) for unique non-self edges.
    """
    model.eval()
    device = x.device
    num_nodes = x.size(0)
    assert len(model.convs) == 2 and all(c.aggr == 'mean' for c in model.convs)

    # First-layer embeddings with ExactFullSAGE-style chunking for large graphs
    src_all, dst_all = edge_index[0], edge_index[1]
    ax = torch.zeros_like(x)
    edge_chunk = 1_000_000
    deg_all = torch.bincount(dst_all, minlength=num_nodes)
    for i in range(0, dst_all.numel(), edge_chunk):
        ax.index_add_(0, dst_all[i:i + edge_chunk], x[src_all[i:i + edge_chunk]])
    ax = ax / deg_all.clamp(min=1).unsqueeze(1).to(x.dtype)
    h1 = F.relu(model.convs[0].lin_l(ax) + model.convs[0].lin_r(x))

    # Filter out self-loops for influence scoring
    non_self_mask = src_all != dst_all
    src_ns = src_all[non_self_mask]
    dst_ns = dst_all[non_self_mask]

    # Sort by destination node for contiguous per-node slices
    perm = torch.argsort(dst_ns, stable=True)
    src_ns = src_ns[perm]
    dst_ns = dst_ns[perm]

    # Compute exact sum of h1 over all in-neighbors (including self-loops if present in original edge_index)
    # Note: ExactFullSAGE/SAGEConv mean uses all edges in edge_index
    deg_l2 = deg_all
    sum_h1 = torch.zeros_like(h1)
    for i in range(0, dst_all.numel(), edge_chunk):
        sum_h1.index_add_(0, dst_all[i:i + edge_chunk], h1[src_all[i:i + edge_chunk]])
    agg_l2 = sum_h1 / deg_l2.clamp(min=1).unsqueeze(1).to(h1.dtype)

    w_l = model.convs[1].lin_l.weight  # (C, H)
    w_r = model.convs[1].lin_r.weight  # (C, H)
    bias = model.convs[1].lin_l.bias   # (C,) or None

    # Precompute full layer-2 logits and predicted classes in chunks
    pred_cls = torch.empty(num_nodes, dtype=torch.long, device=device)
    for v0 in range(0, num_nodes, chunk_nodes):
        v1 = min(v0 + chunk_nodes, num_nodes)
        logits_chunk = agg_l2[v0:v1] @ w_l.t() + h1[v0:v1] @ w_r.t()
        if bias is not None:
            logits_chunk = logits_chunk + bias
        pred_cls[v0:v1] = logits_chunk.argmax(dim=-1)

    # For each non-self incoming edge u -> v with d_v >= 2:
    # agg_new = (sum_h1[v] - h1[u]) / (d_v - 1)
    # delta_agg = agg_l2[v] - agg_new = (h1[u] - agg_l2[v]) / (d_v - 1)
    # score = |w_l[pred_cls[v]] · delta_agg|
    n_edges = dst_ns.numel()
    scores = torch.zeros(n_edges, dtype=torch.float32, device=device)
    e_chunk = 500_000
    for i in range(0, n_edges, e_chunk):
        j = min(i + e_chunk, n_edges)
        u_b = src_ns[i:j]
        v_b = dst_ns[i:j]
        d_b = deg_l2[v_b]
        valid = d_b >= 2
        if valid.any():
            uv = u_b[valid]
            vv = v_b[valid]
            dv = d_b[valid].to(h1.dtype).unsqueeze(1)
            delta_agg = (h1[uv] - agg_l2[vv]) / (dv - 1.0)
            w_c = w_l[pred_cls[vv]]
            dot = (w_c * delta_agg).sum(dim=-1).abs()
            scores_slice = torch.zeros(j - i, dtype=torch.float32, device=device)
            scores_slice[valid] = dot.float()
            scores[i:j] = scores_slice

    return src_ns.cpu().numpy(), dst_ns.cpu().numpy(), scores.cpu().numpy()


def compute_average_ranks_and_agreement(
    per_model_scores: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[Dict[int, Dict[int, float]], float]:
    """
    Given 3 models' aligned (src, dst, score) arrays (same edge order),
    rank each node v's incoming edges descending (0 = most influential),
    average ranks over the 3 models, and return:
      (avg_rank_map[v][u] -> float, mean_pairwise_spearman)
    """
    src_ref, dst_ref, _ = per_model_scores[0]
    n_models = len(per_model_scores)
    n_edges = len(dst_ref)

    # Compute per-node descending ranks for each model
    ranks_mat = np.zeros((n_models, n_edges), dtype=np.float32)

    # Contiguous slices because dst_ref is sorted
    boundaries = np.flatnonzero(np.diff(dst_ref)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [n_edges]])

    for m_idx, (s_arr, d_arr, sc_arr) in enumerate(per_model_scores):
        assert np.array_equal(s_arr, src_ref) and np.array_equal(d_arr, dst_ref), "Edge ordering mismatch"
        for a, b in zip(starts, ends):
            if b - a <= 1:
                ranks_mat[m_idx, a:b] = 0.0
            else:
                # rankdata(-score): lowest rank (1) = highest score; subtract 1 -> 0-indexed
                ranks_mat[m_idx, a:b] = rankdata(-sc_arr[a:b], method='average') - 1.0

    # Pairwise Spearman agreement across reference models (sampled if > 200k edges for speed)
    rng = np.random.default_rng(0)
    if n_edges > 200_000:
        idx_sample = rng.choice(n_edges, size=200_000, replace=False)
    else:
        idx_sample = np.arange(n_edges)

    pair_rhos = []
    for i, j in itertools.combinations(range(n_models), 2):
        r = float(spearmanr(ranks_mat[i, idx_sample], ranks_mat[j, idx_sample]).statistic)
        pair_rhos.append(r)
    mean_rho = float(np.mean(pair_rhos)) if pair_rhos else float('nan')

    avg_ranks = ranks_mat.mean(axis=0)
    avg_rank_map: Dict[int, Dict[int, float]] = {}
    for a, b in zip(starts, ends):
        v = int(dst_ref[a])
        avg_rank_map[v] = {int(src_ref[k]): float(avg_ranks[k]) for k in range(a, b)}
    return avg_rank_map, mean_rho


def build_arm_deletions(
    in_adj: Dict[int, List[int]],
    avg_rank_map: Dict[int, Dict[int, float]],
    arm_seeds: Sequence[int],
    cand_seed: int = 0,
) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], Dict[int, Set[int]], Dict[int, Dict[int, Set[int]]], Dict[int, Set[int]]]:
    """
    For every node v with unique in-degree d >= 5, set m = floor(0.2 * d):
      - TOP: m most influential incoming edges (lowest avg rank)
      - LEAST: m least influential incoming edges (highest avg rank)
      - RANDOM_CAND: fixed per-node candidate set of size 2m (may include TOP/LEAST)
      - RANDOM[seed]: m randomly drawn from RANDOM_CAND for each seed
      - EXCLUDED_UNION: TOP | LEAST | RANDOM_CAND (every neighbor deleted in ANY arm/seed)
    """
    top_map: Dict[int, Set[int]] = {}
    least_map: Dict[int, Set[int]] = {}
    cand_map: Dict[int, Set[int]] = {}
    rand_by_seed: Dict[int, Dict[int, Set[int]]] = {s: {} for s in arm_seeds}
    union_map: Dict[int, Set[int]] = {}

    rng_cand = np.random.default_rng(cand_seed)
    rng_seeds = {s: np.random.default_rng(s + 10000) for s in arm_seeds}

    for v in sorted(in_adj.keys()):
        nbrs = in_adj[v]
        d = len(nbrs)
        if d < MIN_DEG_DELETE:
            continue
        m = int(np.floor(0.2 * d))
        if m < 1:
            continue

        rmap = avg_rank_map[v]
        ordered = sorted(nbrs, key=lambda u: (rmap[u], u))
        top_set = set(ordered[:m])
        least_set = set(ordered[-m:])
        cand_size = min(2 * m, d)
        cand_arr = rng_cand.choice(nbrs, size=cand_size, replace=False)
        cand_list = sorted(int(x) for x in cand_arr)
        cand_set = set(cand_list)

        top_map[v] = top_set
        least_map[v] = least_set
        cand_map[v] = cand_set
        union_map[v] = top_set | least_set | cand_set

        for s in arm_seeds:
            chosen = rng_seeds[s].choice(cand_list, size=m, replace=False)
            rand_by_seed[s][v] = set(int(x) for x in chosen)

    return top_map, least_map, cand_map, rand_by_seed, union_map


def apply_incoming_edge_deletions(
    edge_index: torch.Tensor,
    del_map: Dict[int, Set[int]],
) -> torch.Tensor:
    """Return a copy of edge_index with every edge u -> v removed if u in del_map[v]."""
    row, col = edge_index.cpu().numpy()
    keep = np.ones(len(row), dtype=bool)
    for idx in range(len(row)):
        v = int(col[idx])
        dm = del_map.get(v)
        if dm is not None and int(row[idx]) in dm:
            keep[idx] = False
    return edge_index[:, torch.from_numpy(keep).to(edge_index.device)]


class _LogSoftmaxWrapper(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.base_model(x, edge_index), dim=-1)


def explain_remaining_top_k(
    model: torch.nn.Module,
    data_x_cpu: torch.Tensor,
    subgraphs: Dict[int, Dict[str, torch.Tensor]],
    node_ids: Sequence[int],
    excluded_union: Dict[int, Set[int]],
    explainer_type: str,
    explainer_epochs: int,
    explainer_lr: float,
    top_k: int = TOP_K,
    explainer_seed_base: int = 200000,
    desc: str = "Explaining",
) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    """
    Explain on cached original-graph subgraphs, taking top-k strictly from
    remaining direct in-neighbors (excluding excluded_union[v]).
    """
    model.eval()
    device = next(model.parameters()).device
    wrapped = _LogSoftmaxWrapper(model)
    if explainer_type == 'saliency':
        explainer = get_saliency_explainer(wrapped)
    elif explainer_type == 'gnnexplainer':
        explainer = get_gnn_explainer(wrapped, epochs=explainer_epochs, lr=explainer_lr)
    else:
        raise ValueError(f"Unknown explainer type: {explainer_type}")

    top_k_map: Dict[int, List[int]] = {}
    rem_deg_map: Dict[int, int] = {}

    for nid in tqdm(node_ids, desc=desc, leave=False):
        nid_int = int(nid)
        sub = subgraphs[nid_int]
        n_id = sub['n_id']
        edge_index_cpu = sub['edge_index']
        blocked = excluded_union.get(nid_int, set())

        row_np, col_np = edge_index_cpu.numpy()
        n_id_np = n_id.numpy()
        remaining_in: Set[int] = set()
        for r_loc, c_loc in zip(row_np, col_np):
            if c_loc == 0 and r_loc != 0:
                src_orig = int(n_id_np[r_loc])
                if src_orig != nid_int and src_orig not in blocked:
                    remaining_in.add(src_orig)
        d_rem = len(remaining_in)
        if d_rem < MIN_REMAINING:
            raise RuntimeError(f"Node {nid_int} has only {d_rem} remaining in-neighbors (< {MIN_REMAINING}).")

        x_sub = data_x_cpu[n_id].to(device)
        edge_index_sub = edge_index_cpu.to(device)
        set_seed(explainer_seed_base + nid_int)
        explanation = explainer(x_sub, edge_index_sub, index=0)
        edge_mask = explanation.edge_mask.detach().cpu()

        sorted_edges = torch.argsort(edge_mask, descending=True).numpy()
        top_neighbors: List[int] = []
        seen: Set[int] = set()
        for e_idx in sorted_edges:
            r_loc = int(row_np[e_idx])
            c_loc = int(col_np[e_idx])
            if c_loc == 0 and r_loc != 0:
                src_orig = int(n_id_np[r_loc])
                if src_orig != nid_int and src_orig not in blocked and src_orig not in seen:
                    seen.add(src_orig)
                    top_neighbors.append(src_orig)
                    if len(top_neighbors) == top_k:
                        break

        if len(top_neighbors) != top_k:
            raise RuntimeError(f"Node {nid_int} returned {len(top_neighbors)} top neighbors instead of {top_k}.")
        assert blocked.isdisjoint(top_neighbors), f"Deleted neighbor leaked into explanation for node {nid_int}!"

        top_k_map[nid_int] = top_neighbors
        rem_deg_map[nid_int] = d_rem

    return top_k_map, rem_deg_map


def chance_corrected_agreement(set_a: Sequence[int], set_b: Sequence[int], d: int, k: int = TOP_K) -> float:
    if d <= k:
        raise ValueError(f"Undefined for d={d} <= k={k}")
    o = len(set(set_a) & set(set_b))
    base = k / float(d)
    return float((o / float(k) - base) / (1.0 - base))


def one_sided_mean_diff_perm_test(
    arm_a: np.ndarray,
    arm_b: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    """One-sided permutation test for mean(arm_a) > mean(arm_b) over trained models."""
    a = np.asarray(arm_a, dtype=float)
    b = np.asarray(arm_b, dtype=float)
    obs = float(np.mean(a) - np.mean(b))
    pooled = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        diff = float(np.mean(perm[:na]) - np.mean(perm[na:]))
        if diff >= obs - 1e-12:
            ge_count += 1
    p_perm = float((ge_count + 1) / (n_permutations + 1))
    return obs, p_perm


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


@torch.no_grad()
def eval_full_inference(model, data, mask, exact=None, compute_auc=False):
    model.eval()
    if exact is not None:
        preds = predict_exact_full(model, exact)
        acc = float((preds[mask] == data.y[mask]).float().mean().item())
        return acc, float('nan')
    logits = model(data.x, data.edge_index)
    preds = logits.argmax(dim=-1)
    y_true = data.y[mask].cpu().numpy()
    acc = float((preds[mask].cpu().numpy() == y_true).mean())
    auc = float('nan')
    if compute_auc and logits.shape[-1] == 2 and len(np.unique(y_true)) == 2:
        probs_pos = F.softmax(logits[mask], dim=-1)[:, 1].cpu().numpy()
        auc = float(roc_auc_score(y_true, probs_pos))
    return acc, auc


def cache_subgraphs(data_cpu, node_ids: Sequence[int], exp_fanout: List[int], cache_path: str, seed: int = 0):
    if os.path.exists(cache_path):
        print(f"Loading cached subgraphs from {cache_path}...")
        return torch.load(cache_path, map_location='cpu', weights_only=False)
    set_seed(seed)
    loader = NeighborLoader(
        data_cpu, num_neighbors=exp_fanout, batch_size=1,
        input_nodes=torch.tensor(list(node_ids), dtype=torch.long),
        shuffle=False, num_workers=0,
    )
    subgraphs = {}
    for batch in tqdm(loader, desc="Caching subgraphs", leave=False):
        nid = int(batch.n_id[0].item())
        subgraphs[nid] = {
            'n_id': batch.n_id.cpu().contiguous(),
            'edge_index': batch.edge_index.cpu().contiguous(),
        }
    torch.save(subgraphs, cache_path)
    return subgraphs


def run_unit_tests() -> None:
    """Built-in unit tests required by INFLUENCE_PLAN.md."""
    print("Running INFLUENCE_PLAN unit tests...")
    torch.manual_seed(0)
    num_nodes = 80
    x = torch.randn(num_nodes, 6)
    # Build a small directed graph with degree >= 5 for several nodes
    edges = []
    for v in range(num_nodes):
        for u in range(num_nodes):
            if u != v and (u + v) % 2 == 0 or (v == 0 and u in range(1, 8)):
                edges.append((u, v))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    model = GNNFull(6, 8, 3, num_layers=2, dropout=0.0, seed=42)
    model.eval()

    # Test 3: Analytic layer-2 LOO matches brute-force leave-one-out on tiny graph
    src_arr, dst_arr, score_arr = compute_layer2_loo_scores(model, x, edge_index)
    with torch.no_grad():
        h1_full = F.relu(model.convs[0](x, edge_index))
        logits_full = model.convs[1](h1_full, edge_index)
        preds_full = logits_full.argmax(dim=-1)
        for idx in range(len(dst_arr)):
            u = int(src_arr[idx])
            v = int(dst_arr[idx])
            c = int(preds_full[v].item())
            keep = ~((edge_index[0] == u) & (edge_index[1] == v))
            ei_minus = edge_index[:, keep]
            logits_minus = model.convs[1](h1_full, ei_minus)
            bf_score = float((logits_full[v, c] - logits_minus[v, c]).abs().item())
            assert abs(bf_score - float(score_arr[idx])) < 1e-5, (
                f"LOO mismatch on edge {u}->{v}: analytic={score_arr[idx]}, brute={bf_score}"
            )
    print("  [PASS] Analytic layer-2 LOO matches brute-force leave-one-out (< 1e-5).")

    # Test 1: Edge deletion counts match identically across TOP, RANDOM, LEAST
    in_adj = build_unique_in_neighbors(edge_index)
    avg_rank_map, _ = compute_average_ranks_and_agreement([(src_arr, dst_arr, score_arr)])
    top_map, least_map, cand_map, rand_by_seed, union_map = build_arm_deletions(
        in_adj, avg_rank_map, arm_seeds=[400, 401], cand_seed=0
    )
    assert len(top_map) > 0
    for v in top_map:
        m = int(np.floor(0.2 * len(in_adj[v])))
        assert len(top_map[v]) == m
        assert len(least_map[v]) == m
        assert len(cand_map[v]) == min(2 * m, len(in_adj[v]))
        for s in [400, 401]:
            assert len(rand_by_seed[s][v]) == m
            assert rand_by_seed[s][v].issubset(union_map[v])
        assert top_map[v].issubset(union_map[v])
        assert least_map[v].issubset(union_map[v])
    print("  [PASS] Edge deletion counts match identically across TOP, RANDOM, LEAST.")

    # Test 2: Zero deleted neighbors leak into scored explanations
    subgraphs = {}
    for v in top_map:
        n_id = torch.tensor([v] + [u for u in range(num_nodes) if u != v], dtype=torch.long)
        id_to_loc = {int(nid): loc for loc, nid in enumerate(n_id.tolist())}
        e_loc = torch.tensor([[id_to_loc[int(s)], id_to_loc[int(d)]] for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist())], dtype=torch.long).t()
        subgraphs[v] = {'n_id': n_id, 'edge_index': e_loc}
    eligible_v = [v for v in top_map if len(set(in_adj[v]) - union_map[v]) >= MIN_REMAINING]
    assert eligible_v, 'leak test has no eligible nodes'
    if eligible_v:
        tmap, _ = explain_remaining_top_k(
            model, x, subgraphs, eligible_v, union_map,
            explainer_type='saliency', explainer_epochs=10, explainer_lr=0.01, top_k=TOP_K,
        )
        for v, tops in tmap.items():
            assert len(tops) == TOP_K
            assert union_map[v].isdisjoint(tops)
    print("  [PASS] Zero deleted neighbors appear in scored explanations.")
    print("ALL UNIT TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Influential-Neighbor Deletion Test (INFLUENCE_PLAN.md)")
    parser.add_argument('--dataset', type=str, default=None, choices=['chameleon', 'tolokers', 'reddit'])
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--explainers', type=str, default='saliency,gnnexplainer')
    parser.add_argument('--arm-seeds', type=str, default='400,401,402,403,404,405,406,407')
    parser.add_argument('--max-nodes', type=int, default=MAX_NODES)
    parser.add_argument('--explainer-epochs', type=int, default=100)
    parser.add_argument('--n-permutations', type=int, default=10000)
    parser.add_argument('--sweep-root', type=str, default='outputs/fanout_sweep')
    parser.add_argument('--output-root', type=str, default='outputs/influence_test')
    parser.add_argument('--check-eligible-only', action='store_true')
    parser.add_argument('--run-unit-tests', action='store_true')
    args = parser.parse_args()

    if args.run_unit_tests:
        run_unit_tests()
        return
    if not args.dataset:
        parser.error("--dataset is required unless --run-unit-tests is set.")

    ds = args.dataset.lower()
    cfg_path = args.config or DEFAULT_CONFIGS[ds]
    cfg = load_config(cfg_path)
    explainers = [e.strip().lower() for e in args.explainers.split(',') if e.strip()]
    arm_seeds = [int(s) for s in args.arm_seeds.split(',') if s.strip()]

    hidden_dim = int(cfg['model']['hidden_dim'])
    num_layers = int(cfg['model']['num_layers'])
    dropout = float(cfg['model']['dropout'])
    lr = float(cfg['model']['lr'])
    epochs = int(cfg['model']['epochs'])
    batch_size = 256 if ds == 'reddit' else int(cfg['sampling']['batch_size'])
    full_fanout = [500, 500] if ds == 'reddit' else [-1, -1]
    exp_fanout = [500, 500] if ds == 'reddit' else [-1, -1]
    explainer_lr = float(cfg['explainer'].get('lr', 0.01))
    is_reddit = (ds == 'reddit')
    compute_auc = (ds == 'tolokers')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds_dir = os.path.join(args.output_root, ds)
    models_dir = os.path.join(ds_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)

    loader = DatasetLoader(root='./data')
    bundle = loader.load(ds)
    data = bundle.data
    data_x_cpu = data.x.cpu().clone()
    orig_edge_index_cpu = data.edge_index.cpu().clone()
    in_channels = data.num_features
    out_channels = int(data.y.max().item()) + 1
    in_adj = build_unique_in_neighbors(orig_edge_index_cpu)

    data_dev = data.to(device)
    exact_orig = ExactFullSAGE(data_dev.x, data_dev.edge_index) if is_reddit else None

    # 1. Load sweep full models 100-102 (never retrain)
    sweep_full_dir = os.path.join(args.sweep_root, ds, 'models')
    sweep_full_models: Dict[int, GNNFull] = {}
    all_full_correct = torch.ones(data.num_nodes, dtype=torch.bool)
    y_cpu = data.y.cpu()
    for s in SWEEP_FULL_SEEDS:
        ckpt = os.path.join(sweep_full_dir, f"full_seed_{s}.pt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Required sweep full model not found: {ckpt}")
        m = GNNFull(in_channels, hidden_dim, out_channels, num_layers=num_layers, dropout=dropout, seed=s).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m.eval()
        if is_reddit:
            preds = predict_exact_full(m, exact_orig).cpu()
        else:
            with torch.no_grad():
                preds = m(data_dev.x, data_dev.edge_index).argmax(dim=-1).cpu()
        all_full_correct &= (preds == y_cpu)
        sweep_full_models[s] = m

    # 2. Train 3 separate reference full models (seeds 300-302) and compute edge influence ranks
    ranks_cache = os.path.join(ds_dir, 'influence_ranks.pt')
    if os.path.exists(ranks_cache):
        print(f"Loading cached influence ranks from {ranks_cache}...")
        rc = torch.load(ranks_cache, map_location='cpu', weights_only=False)
        avg_rank_map = rc['avg_rank_map']
        ref_agreement_rho = rc['ref_agreement_rho']
    else:
        per_model_scores = []
        for s in REF_SEEDS:
            r_ckpt = os.path.join(models_dir, f"ref_seed_{s}.pt")
            rm = GNNFull(in_channels, hidden_dim, out_channels, num_layers=num_layers, dropout=dropout, seed=s).to(device)
            if os.path.exists(r_ckpt):
                print(f"[Ref Model] Resuming seed={s} from {r_ckpt}")
                rm.load_state_dict(torch.load(r_ckpt, map_location=device, weights_only=True))
            else:
                print(f"[Ref Model] Training fresh seed={s} (batch_size={batch_size}, epochs={epochs})...")
                set_seed(s)
                opt = torch.optim.Adam(rm.parameters(), lr=lr)
                if is_reddit:
                    rm = train_exact_full(rm, exact_orig, data_dev.y, data_dev.train_mask, opt, batch_size, epochs)
                else:
                    rm = train_sampled(rm, data_dev, opt, fanout=full_fanout, batch_size=batch_size, epochs=epochs)
                torch.save(rm.state_dict(), r_ckpt)
            sc = compute_layer2_loo_scores(rm, data_dev.x, data_dev.edge_index)
            per_model_scores.append(sc)
            del rm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        avg_rank_map, ref_agreement_rho = compute_average_ranks_and_agreement(per_model_scores)
        torch.save({'avg_rank_map': avg_rank_map, 'ref_agreement_rho': ref_agreement_rho}, ranks_cache)
        print(f"Reference model influence-rank agreement (mean pairwise Spearman): {ref_agreement_rho:.4f}")

    # 3. Build matched edge deletions per node across TOP, LEAST, RANDOM
    top_map, least_map, cand_map, rand_by_seed, excluded_union = build_arm_deletions(
        in_adj, avg_rank_map, arm_seeds=arm_seeds, cand_seed=0
    )

    # 4. Determine eligible nodes
    split_mask_cpu = (data.train_mask | data.val_mask | data.test_mask).cpu() if ds == 'chameleon' else data.test_mask.cpu()
    eligible_ids = []
    for v in range(data.num_nodes):
        if not bool(split_mask_cpu[v].item()):
            continue
        if not bool(all_full_correct[v].item()):
            continue
        nbrs = in_adj.get(v, [])
        d_full = len(nbrs)
        if d_full < MIN_FULL_DEG or d_full > MAX_FULL_DEG:
            continue
        rem = len(set(nbrs) - excluded_union.get(v, set()))
        if rem >= MIN_REMAINING:
            eligible_ids.append(v)

    print(f"\n[{ds}] Eligible nodes (split, in-deg {MIN_FULL_DEG}-{MAX_FULL_DEG}, correct in 3 full, >={MIN_REMAINING} remaining): {len(eligible_ids)}")
    print(f"[{ds}] Reference model mean pairwise Spearman rank agreement: {ref_agreement_rho:.4f}")
    if args.check_eligible_only:
        return

    if len(eligible_ids) == 0:
        raise RuntimeError(f"Zero eligible nodes on {ds}!")

    rng = np.random.default_rng(0)
    n_sel = min(args.max_nodes, len(eligible_ids))
    selected_nodes = np.sort(rng.choice(eligible_ids, size=n_sel, replace=False)).tolist()
    print(f"[{ds}] Selected {len(selected_nodes)} nodes (seed=0) — identical across all arms & explainers.")
    pd.DataFrame({
        'node_id': selected_nodes,
        'full_unique_in_degree': [len(in_adj[v]) for v in selected_nodes],
        'remaining_in_degree': [len(set(in_adj[v]) - excluded_union.get(v, set())) for v in selected_nodes],
        'm_deleted': [int(np.floor(0.2 * len(in_adj[v]))) for v in selected_nodes],
    }).to_csv(os.path.join(ds_dir, 'selected_nodes.csv'), index=False)

    # 5. Cache ONE subgraph per node (reuse sweep cache if it covers all selected nodes)
    sweep_sub_path = os.path.join(args.sweep_root, ds, 'explanation_subgraphs.pt')
    sub_cache_path = os.path.join(ds_dir, 'explanation_subgraphs.pt')
    if os.path.exists(sub_cache_path):
        subgraphs = torch.load(sub_cache_path, map_location='cpu', weights_only=False)
    elif os.path.exists(sweep_sub_path):
        sweep_subs = torch.load(sweep_sub_path, map_location='cpu', weights_only=False)
        if all(v in sweep_subs for v in selected_nodes):
            print(f"Reusing cached subgraphs from {sweep_sub_path}")
            subgraphs = {v: sweep_subs[v] for v in selected_nodes}
            torch.save(subgraphs, sub_cache_path)
        else:
            subgraphs = cache_subgraphs(data.cpu(), selected_nodes, exp_fanout, sub_cache_path, seed=0)
    else:
        subgraphs = cache_subgraphs(data.cpu(), selected_nodes, exp_fanout, sub_cache_path, seed=0)

    # data.cpu() above moves the data in place, so move it back
    data_dev = data.to(device)

    # 6. Explain sweep full models on remaining neighbors (k=5)
    full_exps: Dict[str, Dict[int, Dict[int, List[int]]]] = {e: {} for e in explainers}
    rem_deg_ref: Optional[Dict[int, int]] = None
    a_same_map: Dict[str, Dict[int, float]] = {}
    full_pairs = list(itertools.combinations(SWEEP_FULL_SEEDS, 2))

    for exp_type in explainers:
        a_same_map[exp_type] = {}
        for s in SWEEP_FULL_SEEDS:
            e_cache = os.path.join(models_dir, f"exp_full_{s}_{exp_type}.pt")
            if os.path.exists(e_cache):
                top_map_s, d_map = torch.load(e_cache, weights_only=False)
            else:
                top_map_s, d_map = explain_remaining_top_k(
                    sweep_full_models[s], data_x_cpu, subgraphs, selected_nodes, excluded_union,
                    explainer_type=exp_type, explainer_epochs=args.explainer_epochs,
                    explainer_lr=explainer_lr, top_k=TOP_K, desc=f"Full {s} ({exp_type})",
                )
                torch.save((top_map_s, d_map), e_cache + '.tmp')
                os.replace(e_cache + '.tmp', e_cache)
            full_exps[exp_type][s] = top_map_s
            if rem_deg_ref is None:
                rem_deg_ref = d_map
        for v in selected_nodes:
            d = rem_deg_ref[v]
            a_same_map[exp_type][v] = float(np.mean([
                chance_corrected_agreement(full_exps[exp_type][s1][v], full_exps[exp_type][s2][v], d=d, k=TOP_K)
                for s1, s2 in full_pairs
            ]))

    for m in sweep_full_models.values():
        del m
    sweep_full_models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 7. Train & explain all 3 arms x 8 seeds
    model_rows: Dict[str, List[dict]] = {e: [] for e in explainers}
    raw_rows: Dict[str, List[dict]] = {e: [] for e in explainers}

    for arm in ARMS:
        for s in arm_seeds:
            if arm == 'TOP':
                del_map = top_map
            elif arm == 'LEAST':
                del_map = least_map
            else:
                del_map = rand_by_seed[s]

            ckpt = os.path.join(models_dir, f"arm_{arm}_seed_{s}.pt")
            model = GNNSampled(in_channels, hidden_dim, out_channels, num_layers=num_layers, dropout=dropout, seed=s).to(device)
            if os.path.exists(ckpt):
                print(f"[{arm} seed={s}] Resuming from {ckpt}")
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            else:
                print(f"[{arm} seed={s}] Training on deleted training graph (fanout={TRAIN_FANOUT}, epochs={epochs}, bs={batch_size})...")
                data_arm = data.clone().cpu()
                data_arm.edge_index = apply_incoming_edge_deletions(orig_edge_index_cpu, del_map)
                data_arm = data_arm.to(device)
                set_seed(s)
                opt = torch.optim.Adam(model.parameters(), lr=lr)
                model = train_sampled(model, data_arm, opt, fanout=TRAIN_FANOUT, batch_size=batch_size, epochs=epochs)
                torch.save(model.state_dict(), ckpt)
                del data_arm

            full_acc, full_auc = eval_full_inference(model, data_dev, data_dev.test_mask, exact=exact_orig, compute_auc=compute_auc)

            for exp_type in explainers:
                e_cache = os.path.join(models_dir, f"exp_{arm}_{s}_{exp_type}.pt")
                if os.path.exists(e_cache):
                    s_map, d_map = torch.load(e_cache, weights_only=False)
                else:
                    s_map, d_map = explain_remaining_top_k(
                        model, data_x_cpu, subgraphs, selected_nodes, excluded_union,
                        explainer_type=exp_type, explainer_epochs=args.explainer_epochs,
                        explainer_lr=explainer_lr, top_k=TOP_K, desc=f"{arm} {s} ({exp_type})",
                    )
                    torch.save((s_map, d_map), e_cache + '.tmp')
                    os.replace(e_cache + '.tmp', e_cache)

                gaps = []
                for v in selected_nodes:
                    d = d_map[v]
                    a_s = a_same_map[exp_type][v]
                    a_c = float(np.mean([
                        chance_corrected_agreement(full_exps[exp_type][fs][v], s_map[v], d=d, k=TOP_K)
                        for fs in SWEEP_FULL_SEEDS
                    ]))
                    g = a_s - a_c
                    gaps.append(g)
                    raw_rows[exp_type].append({
                        'dataset': ds, 'explainer': exp_type, 'arm': arm, 'seed': s,
                        'node_id': v, 'd_remaining': d, 'a_same': a_s, 'a_cross': a_c, 'gap': g,
                    })

                model_rows[exp_type].append({
                    'dataset': ds, 'explainer': exp_type, 'arm': arm, 'seed': s,
                    'n_nodes': len(selected_nodes), 'mean_gap': float(np.mean(gaps)),
                    'full_inf_acc': full_acc, 'full_inf_roc_auc': full_auc,
                    'ref_agreement_rho': ref_agreement_rho,
                })

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 8. Save CSVs & run model-level permutation tests (TOP > RANDOM primary, TOP > LEAST secondary)
    for exp_type in explainers:
        exp_dir = os.path.join(ds_dir, f"explainer_{exp_type}")
        os.makedirs(exp_dir, exist_ok=True)
        df_raw = pd.DataFrame(raw_rows[exp_type])
        df_mdl = pd.DataFrame(model_rows[exp_type])
        df_raw.to_csv(os.path.join(exp_dir, 'raw_node_model_metrics.csv'), index=False)
        df_mdl.to_csv(os.path.join(exp_dir, 'model_level_summary.csv'), index=False)

        top_vals = df_mdl[df_mdl['arm'] == 'TOP']['mean_gap'].values
        rand_vals = df_mdl[df_mdl['arm'] == 'RANDOM']['mean_gap'].values
        least_vals = df_mdl[df_mdl['arm'] == 'LEAST']['mean_gap'].values

        diff_tr, p_tr = one_sided_mean_diff_perm_test(top_vals, rand_vals, n_permutations=args.n_permutations, seed=42)
        diff_tl, p_tl = one_sided_mean_diff_perm_test(top_vals, least_vals, n_permutations=args.n_permutations, seed=43)

        df_arm = df_mdl.groupby('arm', as_index=False).agg(
            n_models=('seed', 'count'),
            mean_gap=('mean_gap', 'mean'),
            sd_gap=('mean_gap', lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            mean_full_inf_acc=('full_inf_acc', 'mean'),
            mean_full_inf_roc_auc=('full_inf_roc_auc', 'mean'),
        )
        df_arm.to_csv(os.path.join(exp_dir, 'arm_summary.csv'), index=False)

        df_tests = pd.DataFrame([
            {
                'dataset': ds, 'explainer': exp_type, 'contrast': 'TOP>RANDOM',
                'primary': True, 'diff_mean_gap': diff_tr, 'p_perm_one_sided': p_tr,
                'n_nodes': len(selected_nodes), 'ref_agreement_rho': ref_agreement_rho,
            },
            {
                'dataset': ds, 'explainer': exp_type, 'contrast': 'TOP>LEAST',
                'primary': False, 'diff_mean_gap': diff_tl, 'p_perm_one_sided': p_tl,
                'n_nodes': len(selected_nodes), 'ref_agreement_rho': ref_agreement_rho,
            },
        ])
        df_tests.to_csv(os.path.join(exp_dir, 'cell_hypothesis_tests.csv'), index=False)

        print("\n" + "=" * 80)
        print(f"INFLUENCE TEST SUMMARY: {ds} / {exp_type} (n_nodes={len(selected_nodes)}, ref_rho={ref_agreement_rho:.4f})")
        print("=" * 80)
        print(df_arm.to_string(index=False))
        print(f"PRIMARY   TOP > RANDOM: diff={diff_tr:.4f}, p_perm_1sided={p_tr:.4e}")
        print(f"SECONDARY TOP > LEAST:  diff={diff_tl:.4f}, p_perm_1sided={p_tl:.4e}")
        print("=" * 80)

    # Update Holm summary across all present cells
    all_tests = []
    for root, _, files in os.walk(args.output_root):
        if 'cell_hypothesis_tests.csv' in files:
            all_tests.append(pd.read_csv(os.path.join(root, 'cell_hypothesis_tests.csv')))
    if all_tests:
        comb = pd.concat(all_tests, ignore_index=True)
        comb['p_holm'] = float('nan')
        comb['pass_holm_0.05'] = False
        for c in ['TOP>RANDOM', 'TOP>LEAST']:
            mask = comb['contrast'] == c
            ph = holm_adjust(comb.loc[mask, 'p_perm_one_sided'].tolist())
            comb.loc[mask, 'p_holm'] = ph
            diffs = comb.loc[mask, 'diff_mean_gap'].values
            comb.loc[mask, 'pass_holm_0.05'] = [
                (not np.isnan(p)) and (p < 0.05) and (d > 0) for p, d in zip(ph, diffs)
            ]
        comb.to_csv(os.path.join(args.output_root, 'holm_summary.csv'), index=False)
        print("\nHOLM SUMMARY:")
        print(comb.to_string(index=False))


if __name__ == '__main__':
    main()
