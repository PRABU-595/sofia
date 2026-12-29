"""How well do the 3 reference models agree on influence WITHIN each node?
Uses saved models only. Does not look at any test outcome."""
import itertools
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import DatasetLoader
from experiments.run_influence_test import (DEFAULT_CONFIGS, REF_SEEDS, compute_layer2_loo_scores,
                                            load_config)
from models.gnn_full import GNNFull

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for ds in ['chameleon', 'tolokers', 'reddit']:
    cfg = load_config(DEFAULT_CONFIGS[ds])['model']
    data = DatasetLoader(root='./data').load(ds).data.to(device)
    scores = []
    for seed in REF_SEEDS:
        m = GNNFull(data.num_features, int(cfg['hidden_dim']), int(data.y.max()) + 1,
                    num_layers=int(cfg['num_layers']), dropout=float(cfg['dropout']), seed=seed).to(device)
        m.load_state_dict(torch.load(f'outputs/influence_test/{ds}/models/ref_seed_{seed}.pt',
                                     map_location=device, weights_only=True))
        _, dst, sc = compute_layer2_loo_scores(m, data.x, data.edge_index)
        scores.append(sc)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(dst)) + 1])
    ends = np.append(starts[1:], len(dst))
    ok = np.flatnonzero((ends - starts >= 11) & (ends - starts <= 500))
    ok = np.random.default_rng(0).choice(ok, size=min(3000, len(ok)), replace=False)
    rhos, overlaps, chance = [], [], []
    for i in ok:
        a, b = starts[i], ends[i]
        d, k = b - a, int(0.2 * (b - a))
        for x, y in itertools.combinations([sc[a:b] for sc in scores], 2):
            if x.std() > 0 and y.std() > 0:
                rhos.append(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
            overlaps.append(len(set(np.argsort(-x)[:k]) & set(np.argsort(-y)[:k])) / k)
            chance.append(k / d)
    print(f'{ds}: within-node rank agreement = {np.mean(rhos):.3f} | '
          f'top-20% overlap = {np.mean(overlaps):.3f} (chance {np.mean(chance):.3f})')
    del data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
