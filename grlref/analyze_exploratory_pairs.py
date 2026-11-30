"""Forty paired comparisons for the historical high-density exploratory analysis."""
from __future__ import annotations
import csv
import numpy as np
from .load_analysis_settings import path_for, new_output
from .estimate_paired_uncertainty import holm_adjust
from .read_variant_dosages import write_tsv

def run(settings):
    from scipy.stats import wilcoxon
    with path_for(settings, settings['inputs']['target_scores']).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    index = {}
    for row in rows:
        key = (row['dataset'], row['method'], row['target'])
        if key in index:
            raise ValueError('Duplicate dataset/method/target score.')
        value = float(row['dosage_r2'])
        if np.isfinite(value) and not 0 <= value <= 1:
            raise ValueError('Invalid dosage r-squared.')
        index[key] = value
    root = new_output(settings); result = []
    cfg = settings.get('statistics', {})
    for dataset in settings['datasets']:
        for size in (100, 200):
            method = f'GRL-{size}'
            for comparator in ['Full', f'Random-{size}', f'PCA-{size}', f'IBS-{size}']:
                targets = sorted({t for ds, name, t in index if ds == dataset and name == method}
                                 & {t for ds, name, t in index if ds == dataset and name == comparator})
                differences = np.array([index[(dataset, method, t)] - index[(dataset, comparator, t)] for t in targets])
                differences = differences[np.isfinite(differences)]
                if not len(differences):
                    raise ValueError('No paired targets for ' + dataset + '/' + comparator)
                rng = np.random.RandomState(cfg.get('target_bootstrap_seed', 42))
                means = [differences[rng.randint(0, len(differences), len(differences))].mean()
                         for _ in range(cfg.get('target_bootstrap_replicates', 20000))]
                low, high = np.quantile(means, [.025, .975])
                raw_p = 1. if np.all(differences == 0) else float(wilcoxon(differences, alternative='two-sided', zero_method='wilcox', method='auto').pvalue)
                result.append(dict(dataset=dataset, method=method, comparator=comparator, paired_targets=len(differences),
                                   mean_difference=float(differences.mean()), median_difference=float(np.median(differences)),
                                   ci_low=float(low), ci_high=float(high), raw_p=raw_p))
    for row, adjusted in zip(result, holm_adjust([r['raw_p'] for r in result])):
        row['holm_p'] = float(adjusted); row['holm_family_size'] = len(result)
    write_tsv(root / 'exploratory_comparisons.tsv', result)
