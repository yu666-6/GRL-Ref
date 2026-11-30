"""Six fixed-seed single-factor configurations with an explicit frozen baseline."""
from __future__ import annotations
import numpy as np
from .load_analysis_settings import new_output, dataset_lists
from .prepare_array_inputs import load_prepared
from .derive_population_features import principal_components, genotype_mismatch_distance, directed_neighbors
from .fit_graph_embeddings import train_embeddings
from .rank_reference_samples import select_panels
from .compare_reference_methods import evaluate_panels
from .compare_restricted_candidates import fixed_embeddings
from .estimate_paired_uncertainty import paired_comparison, holm_adjust
from .read_variant_dosages import write_tsv

DESIGNS = {'pc64_k20_standardized': (64, 20, True), 'pc32_k20_standardized': (32, 20, True),
           'pc128_k20_standardized': (128, 20, True), 'pc64_k10_standardized': (64, 10, True),
           'pc64_k40_standardized': (64, 40, True), 'pc64_k20_unscaled': (64, 20, False)}

def run(settings):
    prepared = load_prepared(settings); baseline_embedding = fixed_embeddings(settings, prepared)
    root = new_output(settings); spec = settings['dataset']
    targets, candidates = dataset_lists(settings, spec, prepared['names'])
    distance = genotype_mismatch_distance(prepared['genotypes']); methods = {}
    baseline = 'pc64_k20_standardized'
    # Compute one maximum-width PCA basis so truncated PCs retain identical signs.
    _, full = principal_components(prepared['genotypes'], 128, False)
    raw = full['sample_eigenvectors'] * np.sqrt(full['eigenvalues'])
    for label, (components, neighbors, standardize) in DESIGNS.items():
        scores = raw[:, :components]
        features = ((scores - scores.mean(axis=0)) / scores.std(axis=0)) if standardize else scores
        embedding = baseline_embedding if label == baseline else train_embeddings(features.astype(np.float32),
                    directed_neighbors(distance, neighbors), root / 'models' / label, 201,
                    settings.get('training', {}).get('split_seed', 42), settings.get('training', {}))
        methods[label] = select_panels(prepared['names'], targets, candidates, 'GRL', 200, features=embedding)
    scored = evaluate_panels(settings, prepared, spec, targets, methods, root)
    summaries = []
    for row in scored['summary']:
        pcs, neighbors, standardize = DESIGNS[row['method']]
        overlaps = [len(set(methods[row['method']][t]) & set(methods[baseline][t])) / 200 for t in targets]
        summaries.append(dict(**row, principal_components=pcs, neighbors=neighbors, standardized=standardize,
                              mean_panel_overlap=float(np.mean(overlaps))))
    comparisons = [paired_comparison(scored, label, baseline, settings) for label in DESIGNS if label != baseline]
    for row, p in zip(comparisons, holm_adjust([r['raw_p'] for r in comparisons])):
        row['holm_p'] = float(p); row['holm_family_size'] = 5
    write_tsv(root / 'parameter_summary.tsv', summaries); write_tsv(root / 'parameter_comparisons.tsv', comparisons)
