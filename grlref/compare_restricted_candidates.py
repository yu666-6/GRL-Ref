"""Joint identity-category exclusion with a fixed existing GRL embedding."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .load_analysis_settings import new_output, path_for, read_names, dataset_lists
from .prepare_array_inputs import load_prepared
from .derive_population_features import principal_components, genotype_mismatch_distance
from .rank_reference_samples import select_panels
from .compare_reference_methods import evaluate_panels
from .estimate_paired_uncertainty import paired_comparison, holm_adjust
from .read_variant_dosages import write_tsv

def fixed_embeddings(settings, prepared):
    names = read_names(path_for(settings, settings['inputs']['baseline_sample_names']))
    if names != prepared['names']:
        raise ValueError('Frozen embedding row names differ from prepared feature sample order.')
    embedding = np.load(path_for(settings, settings['inputs']['baseline_embeddings']))
    if embedding.shape != (len(names), 64) or not np.isfinite(embedding).all():
        raise ValueError('Invalid frozen GRL embedding.')
    return embedding

def run(settings):
    prepared = load_prepared(settings); embedding = fixed_embeddings(settings, prepared)
    root = new_output(settings); spec = settings['dataset']
    targets, full_candidates = dataset_lists(settings, spec, prepared['names'])
    excluded = set(read_names(path_for(settings, settings['inputs']['excluded_ids'])))
    if not excluded <= set(full_candidates):
        raise ValueError('Excluded IDs must belong to the original candidate pool.')
    candidates = [n for n in full_candidates if n not in excluded]
    expected = settings.get('restricted_candidates')
    if expected is not None and len(candidates) != expected:
        raise ValueError('Restricted pool size differs from configuration.')
    pca, _ = principal_components(prepared['genotypes']); distance = genotype_mismatch_distance(prepared['genotypes'])
    methods = {}
    for method in ['Full', 'PCA', 'IBS', 'GRL']:
        label = method if method == 'Full' else method + '-200'
        methods[label] = select_panels(prepared['names'], targets, candidates, method, 200,
                          features=embedding if method == 'GRL' else pca, distance=distance)
    scored = evaluate_panels(settings, prepared, spec, targets, methods, root)
    comparisons = [paired_comparison(scored, 'GRL-200', b, settings) for b in ['Full', 'PCA-200', 'IBS-200']]
    for row, p in zip(comparisons, holm_adjust([r['raw_p'] for r in comparisons])):
        row['holm_p'] = float(p); row['holm_family_size'] = 3
    write_tsv(root / 'restricted_comparisons.tsv', comparisons)
