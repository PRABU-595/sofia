import os
import torch
import torch.nn.functional as F
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm
from typing import List, Optional, Tuple


def _is_full_neighborhood(num_neighbors: Optional[List[int]]) -> bool:
    return num_neighbors is None or all(n == -1 for n in num_neighbors)


def train_full(
    model: torch.nn.Module,
    data,
    optimizer: torch.optim.Optimizer,
    epochs: int = 200,
    num_layers: int = 2,
    batch_size: int = 512,
    full_fanout: Optional[List[int]] = None,
    checkpoint_path: Optional[str] = None,
    save_every: int = 5,
):
    """
    Train the full-neighborhood control model with optional per-epoch resume checkpointing.
    If full_fanout is all -1, runs exact full-batch on GPU (falling back to NeighborLoader on OOM).
    If full_fanout is a capped fanout (e.g. [500, 500] on Reddit), uses NeighborLoader with that cap.
    """
    if full_fanout is None:
        full_fanout = [-1] * num_layers

    device = next(model.parameters()).device
    start_epoch = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = int(ckpt['epoch']) + 1
        print(f"Resuming GNNFull from checkpoint {checkpoint_path} (epoch {start_epoch}/{epochs})...")

    model.train()
    if _is_full_neighborhood(full_fanout):
        try:
            pbar = tqdm(range(start_epoch, epochs), desc="GNNFull (Full-Batch)", leave=False)
            for _ in pbar:
                optimizer.zero_grad()
                out = model(data.x, data.edge_index)
                loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
                loss.backward()
                optimizer.step()
            return model
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("Full-batch OOM; falling back to NeighborLoader...")

    loader = NeighborLoader(
        data,
        num_neighbors=full_fanout,
        batch_size=batch_size,
        input_nodes=data.train_mask,
        shuffle=True,
        num_workers=0,
    )
    for epoch in range(start_epoch, epochs):
        pbar = tqdm(loader, desc=f"GNNFull Epoch {epoch+1}/{epochs}", leave=False)
        for batch in pbar:
            optimizer.zero_grad()
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index)
            bs = batch.batch_size
            loss = F.cross_entropy(out[:bs], batch.y[:bs])
            loss.backward()
            optimizer.step()
        if checkpoint_path and ((epoch + 1) % save_every == 0 or (epoch + 1) == epochs):
            tmp_path = checkpoint_path + ".tmp"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, tmp_path)
            os.replace(tmp_path, checkpoint_path)
            print(f"Saved resume checkpoint at epoch {epoch+1}/{epochs} -> {checkpoint_path}")
    return model


def train_sampled(
    model: torch.nn.Module,
    data,
    optimizer: torch.optim.Optimizer,
    fanout: List[int] = [10, 10],
    batch_size: int = 512,
    epochs: int = 200,
    exclusion_tracker=None,
):
    """Train the neighbor-sampled model with the configured fan-out per layer."""
    model.train()
    loader = NeighborLoader(
        data,
        num_neighbors=fanout,
        batch_size=batch_size,
        input_nodes=data.train_mask,
        shuffle=True,
        num_workers=0,
    )
    device = next(model.parameters()).device
    for epoch in range(epochs):
        pbar = tqdm(loader, desc=f"GNNSampled Epoch {epoch+1}/{epochs}", leave=False)
        for batch in pbar:
            optimizer.zero_grad()
            if exclusion_tracker is not None:
                exclusion_tracker.record_batch(batch, data.edge_index)
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index)
            bs = batch.batch_size
            loss = F.cross_entropy(out[:bs], batch.y[:bs])
            loss.backward()
            optimizer.step()
    return model


def evaluate(
    model: torch.nn.Module,
    data,
    mask,
    num_neighbors: Optional[List[int]] = None,
    batch_size: int = 512,
) -> float:
    """Evaluate model accuracy on the given mask using the model's own inference fan-out."""
    model.eval()
    if _is_full_neighborhood(num_neighbors):
        try:
            with torch.no_grad():
                out = model(data.x, data.edge_index)
                pred = out[mask].argmax(dim=1)
                correct = int((pred == data.y[mask]).sum())
                total = int(mask.sum())
                return correct / total if total > 0 else 0.0
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    if num_neighbors is None:
        num_neighbors = [-1, -1]
    loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        input_nodes=mask,
        shuffle=False,
        num_workers=0,
    )
    correct = 0
    total = 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index)
            pred = out[:batch.batch_size].argmax(dim=1)
            correct += int((pred == batch.y[:batch.batch_size]).sum())
            total += batch.batch_size
    return correct / total if total > 0 else 0.0


def _compute_margin(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    if probs.shape[-1] < 2:
        return torch.ones(probs.shape[0], device=probs.device)
    top2 = torch.topk(probs, k=2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


def get_predictions_and_margins(
    model: torch.nn.Module,
    data,
    num_neighbors: List[int],
    batch_size: int = 512,
    desc: str = "Getting Predictions",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute node-level predictions and top1-top2 softmax confidence margins."""
    model.eval()
    if _is_full_neighborhood(num_neighbors):
        try:
            with torch.no_grad():
                out = model(data.x, data.edge_index)
                return out.argmax(dim=1), _compute_margin(out)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    device = next(model.parameters()).device
    preds = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    margins = torch.zeros(data.num_nodes, dtype=torch.float, device=device)
    loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index)
            bs = batch.batch_size
            n_ids = batch.n_id[:bs]
            preds[n_ids] = out[:bs].argmax(dim=1)
            margins[n_ids] = _compute_margin(out[:bs])
    return preds, margins


def get_predictions(
    model: torch.nn.Module,
    data,
    num_neighbors: List[int],
    batch_size: int = 512,
    desc: str = "Getting Predictions",
) -> torch.Tensor:
    preds, _ = get_predictions_and_margins(model, data, num_neighbors, batch_size=batch_size, desc=desc)
    return preds
