"""Paired target inference and chromosome-stratified 5 Mb block bootstrap."""
from __future__ import annotations
import numpy as np

def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind='stable')
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adjusted

def paired_comparison(scored, method, comparator, settings):
    from scipy.stats import wilcoxon
    cfg = settings.get('statistics', {})
    target_mask = scored['common_targets']; snp_mask = scored['common_sites']
    differences = scored['sample_scores'][method][target_mask] - scored['sample_scores'][comparator][target_mask]
    rng = np.random.RandomState(cfg.get('target_bootstrap_seed', 42))
    boot = np.empty(cfg.get('target_bootstrap_replicates', 10000))
    for j in range(len(boot)):
        boot[j] = differences[rng.randint(0, len(differences), len(differences))].mean()
    raw_p = 1.0 if np.all(differences == 0) else float(wilcoxon(differences, alternative='two-sided', zero_method='wilcox', method='auto').pvalue)
    indexes = np.flatnonzero(snp_mask)
    delta = np.asarray(scored['site_scores'][method][snp_mask], dtype=float) - scored['site_scores'][comparator][snp_mask]
    groups = {}
    block_bp = cfg.get('block_bp', 5000000)
    for i, index in enumerate(indexes):
        chrom, pos, _, _ = scored['keys'][index]
        groups.setdefault(chrom, {}).setdefault((pos - 1) // block_bp, []).append(i)
    block_values = []
    chromosome_order = sorted(groups, key=lambda ch: int(ch[3:] if ch.lower().startswith('chr') else ch))
    for chromosome in chromosome_order:
        blocks = groups[chromosome]
        block_values.append(np.array([(delta[blocks[b]].sum(), len(blocks[b])) for b in sorted(blocks)]))
    if not cfg.get('stratify_by_chromosome', True):
        block_values = [np.concatenate(block_values)]
    rng = rng if cfg.get('shared_bootstrap_rng', False) else np.random.RandomState(cfg.get('snp_bootstrap_seed', 20261118))
    snp_boot = np.empty(cfg.get('snp_bootstrap_replicates', 2000))
    for j in range(len(snp_boot)):
        total, count = 0., 0.
        for values in block_values:
            chosen = values[rng.randint(0, len(values), len(values))]
            total += chosen[:, 0].sum(); count += chosen[:, 1].sum()
        snp_boot[j] = total / count
    lo, hi = np.quantile(boot, [.025, .975]); slo, shi = np.quantile(snp_boot, [.025, .975])
    return dict(method=method, comparator=comparator, targets=len(differences),
                mean_sample_difference=float(differences.mean()), median_sample_difference=float(np.median(differences)),
                sample_ci_low=float(lo), sample_ci_high=float(hi), raw_p=raw_p,
                mean_snp_difference=float(delta.mean()), snp_ci_low=float(slo), snp_ci_high=float(shi))
