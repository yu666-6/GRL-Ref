"""Five-group low-density reference-selection comparison."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .load_analysis_settings import new_output, dataset_lists, write_json, write_names
from .prepare_array_inputs import load_prepared
from .derive_population_features import principal_components, genotype_mismatch_distance, directed_neighbors
from .fit_graph_embeddings import train_embeddings
from .rank_reference_samples import select_panels
from .run_beagle_imputation import run_panels
from .evaluate_dosage_accuracy import evaluate_predictions
from .estimate_paired_uncertainty import paired_comparison, holm_adjust
from .read_variant_dosages import write_tsv

def representation(settings, prepared, root, seed=42, components=64, neighbors=20, standardized=True):
    pca, parameters = principal_components(prepared['genotypes'], components, standardized)
    distance = genotype_mismatch_distance(prepared['genotypes'])
    graph = directed_neighbors(distance, neighbors)
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    np.savez(root / 'pca_parameters.npz', **parameters)
    np.save(root / 'pca_features.npy', pca); np.save(root / 'genotype_distance.npy', distance); np.save(root / 'graph_edges.npy', graph)
    embedding = train_embeddings(pca, graph, root / 'model', seed, settings.get('training', {}).get('split_seed', 42), settings.get('training', {}))
    return pca, distance, embedding

def evaluate_panels(settings, prepared, spec, targets, methods, root):
    root = Path(root); predictions = {}
    for label, panels in methods.items():
        for target, names in panels.items():
            write_names(root / 'selected_references' / label / (target + '.txt'), names)
        predictions[label] = run_panels(settings, prepared, panels, root / 'imputation' / label)
    return evaluate_predictions(settings, spec, prepared, targets, predictions, root / 'evaluation')

def run(settings):
    root = new_output(settings); prepared = load_prepared(settings)
    seed = settings.get('training', {}).get('seed', 42)
    pca, distance, embedding = representation(settings, prepared, root / 'representation', seed)
    all_rows = []; summaries = []
    for dataset, spec in settings['datasets'].items():
        targets, references = dataset_lists(settings, spec, prepared['names'])
        methods = {}
        for method in ['Full', 'Random', 'PCA', 'IBS', 'GRL']:
            label = method if method == 'Full' else method + '-200'
            methods[label] = select_panels(prepared['names'], targets, references, method, 200,
                    features=embedding if method == 'GRL' else pca, distance=distance, seed=42)
        scored = evaluate_panels(settings, prepared, spec, targets, methods, root / dataset)
        summaries += [dict(dataset=dataset, **row) for row in scored['summary']]
        for baseline in ['Full', 'Random-200', 'PCA-200', 'IBS-200']:
            all_rows.append(dict(dataset=dataset, **paired_comparison(scored, 'GRL-200', baseline, settings)))
    adjusted = holm_adjust([r['raw_p'] for r in all_rows])
    for row, p in zip(all_rows, adjusted):
        row['holm_p'] = float(p); row['holm_family_size'] = len(all_rows)
    write_tsv(root / 'method_summary.tsv', summaries); write_tsv(root / 'paired_comparisons.tsv', all_rows)
    write_json(root / 'analysis_scope.json', dict(datasets=list(settings['datasets']),
               distance_label='IBS-200 is the manuscript label for exact-genotype mismatch selection',
               evaluation='frozen held-out keys excluding all observed array sites', holm_tests=len(all_rows)))
