"""Exact full-neighborhood mini-batch training for the 2-layer GraphSAGE.

Layer 1 averages raw features over all in-neighbors. That average never
changes, so it is computed once. Each step then needs only the batch's direct
in-neighbors. The result equals NeighborLoader with [-1, -1]: no neighbor cap.
"""
import torch
import torch.nn.functional as F
from tqdm import tqdm


class ExactFullSAGE:
    def __init__(self, x, edge_index, chunk=1_000_000):
        self.x, n = x, x.size(0)
        src, dst = edge_index
        perm = torch.argsort(dst, stable=True)
        self.src = src[perm]
        dst = dst[perm]
        self.deg = torch.bincount(dst, minlength=n)
        self.ptr = torch.cat([self.deg.new_zeros(1), self.deg.cumsum(0)])
        ax = torch.zeros_like(x)
        for i in range(0, dst.numel(), chunk):
            ax.index_add_(0, dst[i:i + chunk], x[self.src[i:i + chunk]])
        self.ax = ax / self.deg.clamp(min=1).unsqueeze(1).to(x.dtype)

    def _conv(self, conv, x, agg):
        return conv.lin_l(agg) + conv.lin_r(x)

    def logits(self, model, nodes):
        assert len(model.convs) == 2 and all(c.aggr == 'mean' for c in model.convs)
        deg = self.deg[nodes]
        owner = torch.repeat_interleave(torch.arange(nodes.numel(), device=nodes.device), deg)
        start = torch.repeat_interleave(self.ptr[nodes] - (deg.cumsum(0) - deg), deg)
        nbr = self.src[start + torch.arange(owner.numel(), device=nodes.device)]
        uniq, inv = torch.unique(torch.cat([nodes, nbr]), return_inverse=True)
        h = F.relu(self._conv(model.convs[0], self.x[uniq], self.ax[uniq]))
        h = F.dropout(h, p=model.dropout, training=model.training)
        k = nodes.numel()
        agg = h.new_zeros(k, h.size(1)).index_add_(0, owner, h[inv[k:]])
        agg = agg / deg.clamp(min=1).unsqueeze(1).to(h.dtype)
        return self._conv(model.convs[1], h[inv[:k]], agg)


def train_exact_full(model, exact, y, train_mask, optimizer, batch_size, epochs):
    model.train()
    idx = train_mask.nonzero(as_tuple=True)[0]
    for _ in tqdm(range(epochs), desc="Exact full-neighborhood epochs"):
        for b in idx[torch.randperm(idx.numel(), device=idx.device)].split(batch_size):
            optimizer.zero_grad()
            F.cross_entropy(exact.logits(model, b), y[b]).backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict_exact_full(model, exact, batch_size=1024):
    model.eval()
    nodes = torch.arange(exact.x.size(0), device=exact.x.device)
    return torch.cat([exact.logits(model, b).argmax(-1) for b in nodes.split(batch_size)])
