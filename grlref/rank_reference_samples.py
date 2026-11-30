"""Per-target Full, Random, PCA, genotype-distance and GRL panel ranking."""
from __future__ import annotations
import hashlib
import numpy as np

def cosine_matrix(features, targets, candidates):
    f = np.asarray(features, dtype=float)
    norms = np.linalg.norm(f, axis=1)
    if np.any(norms <= 0) or not np.isfinite(f).all():
        raise ValueError('Zero or nonfinite vector in cosine ranking.')
    normalized = f / norms[:, None]
    return normalized[targets] @ normalized[candidates].T

def derived_seed(seed, target, size):
    return int.from_bytes(hashlib.sha256(f'{seed}|{target}|{size}'.encode()).digest()[:4], 'big')

def select_panels(names, targets, candidates, method, size=200, features=None, distance=None, seed=42, random_scheme='sequential'):
    index = {name: i for i, name in enumerate(names)}
    ti = np.array([index[n] for n in targets]); ri = np.array([index[n] for n in candidates])
    if set(targets) & set(candidates):
        raise ValueError('Target samples are present in candidate references.')
    if method != 'Full' and size > len(candidates):
        raise ValueError('Panel size exceeds candidate count.')
    similarity = cosine_matrix(features, ti, ri) if method in ('PCA', 'GRL') else None
    rng = np.random.RandomState(seed)
    result = {}
    for i, target in enumerate(targets):
        if method == 'Full':
            chosen = ri
        elif method == 'Random':
            draw = np.random.RandomState(derived_seed(seed, target, size)) if random_scheme == 'per_target' else rng
            chosen = draw.choice(ri, size, replace=False)
        elif method in ('PCA', 'GRL'):
            chosen = ri[np.lexsort((ri, -similarity[i]))[:size]]
        elif method == 'IBS':
            # IBS is the manuscript's historical label for exact genotype mismatch.
            chosen = ri[np.lexsort((ri, distance[ti[i], ri]))[:size]]
        else:
            raise ValueError('Unknown selection method: ' + method)
        result[target] = [names[j] for j in chosen]
    return result
