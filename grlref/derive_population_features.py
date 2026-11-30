"""Mean-centered PCA and complete exact-genotype-mismatch neighbor graph."""
from __future__ import annotations
import numpy as np

def principal_components(genotypes, components=64, standardized=True):
    n, m = genotypes.shape
    means = np.zeros(m); gram = np.zeros((n, n))
    for start in range(0, m, 256):
        end = min(start + 256, m)
        x = np.asarray(genotypes[:, start:end], dtype=float)
        mask = np.isfinite(x); count = mask.sum(axis=0)
        if np.any(count == 0):
            raise ValueError('A feature SNP has no observed genotypes.')
        mean = np.where(mask, x, 0).sum(axis=0) / count
        means[start:end] = mean
        centered = np.where(mask, x, mean) - mean
        gram += centered @ centered.T
    eigenvalues, vectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    tolerance = max(n, m) * np.finfo(float).eps * eigenvalues[0]
    if np.sum(eigenvalues > tolerance) < components:
        raise ValueError('Insufficient numerical rank for requested principal components.')
    values, vectors = eigenvalues[:components], vectors[:, :components]
    for j in range(components):
        if vectors[np.argmax(np.abs(vectors[:, j])), j] < 0:
            vectors[:, j] *= -1
    scores = vectors * np.sqrt(values)
    pc_mean, pc_std = scores.mean(axis=0), scores.std(axis=0, ddof=0)
    features = (scores - pc_mean) / pc_std if standardized else scores
    return features.astype(np.float32), dict(genotype_means=means, pc_means=pc_mean, pc_stds=pc_std, eigenvalues=values, sample_eigenvectors=vectors)

def genotype_mismatch_distance(genotypes):
    """1 - exact genotype-match fraction; not allele-sharing IBS distance."""
    valid = np.isfinite(genotypes)
    joint = valid.astype(np.float32) @ valid.T.astype(np.float32)
    if np.any(joint == 0):
        raise ValueError('At least one sample pair has no jointly observed feature sites.')
    same = np.zeros(joint.shape, dtype=np.float32)
    for dosage in (0, 1, 2):
        indicator = (genotypes == dosage).astype(np.float32)
        same += indicator @ indicator.T
    distance = np.clip(1 - same / joint, 0, 1)
    np.fill_diagonal(distance, 0)
    return distance

def directed_neighbors(distance, neighbors=20):
    if not 0 < neighbors < len(distance):
        raise ValueError('Invalid neighbor count.')
    ranked = distance.copy(); np.fill_diagonal(ranked, np.inf)
    nearest = np.argsort(ranked, axis=1, kind='stable')[:, :neighbors]
    return np.stack([np.repeat(np.arange(len(distance)), neighbors), nearest.reshape(-1)])
