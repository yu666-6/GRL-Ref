"""Five independent panel draws and five GRL training seeds at two sizes."""
from __future__ import annotations
import numpy as np
from .load_analysis_settings import new_output, dataset_lists, write_names
from .prepare_array_inputs import load_prepared
from .derive_population_features import principal_components, genotype_mismatch_distance, directed_neighbors
from .fit_graph_embeddings import train_embeddings
from .rank_reference_samples import select_panels
from .compare_reference_methods import evaluate_panels
from .estimate_paired_uncertainty import paired_comparison, holm_adjust
from .read_variant_dosages import write_tsv

def run(settings):
    root = new_output(settings); prepared = load_prepared(settings)
    spec = settings['dataset']; targets, candidates = dataset_lists(settings, spec, prepared['names'])
    pca, _ = principal_components(prepared['genotypes'])
    distance = genotype_mismatch_distance(prepared['genotypes']); edge = directed_neighbors(distance)
    cfg = settings['replicates']; sizes = cfg.get('panel_sizes', [100, 200])
    training_seeds = cfg.get('training_seeds', [201, 202, 203, 204, 205])
    random_seeds = cfg.get('random_seeds', [101, 102, 103, 104, 105])
    methods = {'Full': select_panels(prepared['names'], targets, candidates, 'Full')}
    for size in sizes:
        for name in ['PCA', 'IBS']:
            methods[f'{name}-{size}'] = select_panels(prepared['names'], targets, candidates, name, size, features=pca, distance=distance)
        for seed in random_seeds:
            methods[f'Random-{size}-seed{seed}'] = select_panels(prepared['names'], targets, candidates, 'Random', size, seed=seed, random_scheme='per_target')
    for seed in training_seeds:
        write_names(root / 'models' / str(seed) / 'sample_names.txt', prepared['names'])
        embedding = train_embeddings(pca, edge, root / 'models' / str(seed), seed,
                    settings.get('training', {}).get('split_seed', 42), settings.get('training', {}))
        for size in sizes:
            methods[f'GRL-{size}-seed{seed}'] = select_panels(prepared['names'], targets, candidates, 'GRL', size, features=embedding)
    scored = evaluate_panels(settings, prepared, spec, targets, methods, root)
    lookup = {r['method']: r for r in scored['summary']}
    summaries = []; contrasts = []
    for size in sizes:
        for method, seeds in [('Random', random_seeds), ('GRL', training_seeds)]:
            labels = [f'{method}-{size}-seed{s}' for s in seeds]
            snp = [lookup[n]['mean_snp_r2'] for n in labels]; sample = [lookup[n]['mean_sample_r2'] for n in labels]
            summaries.append(dict(method=method, panel_size=size, runs=len(labels), mean_snp_r2=float(np.mean(snp)),
                  between_run_snp_sd=float(np.std(snp, ddof=1)), mean_sample_r2=float(np.mean(sample)), between_run_sample_sd=float(np.std(sample, ddof=1))))
            alias = f'{method}-{size}-mean'
            scored['sample_scores'][alias] = np.mean([scored['sample_scores'][n] for n in labels], axis=0)
            scored['site_scores'][alias] = np.mean([scored['site_scores'][n] for n in labels], axis=0, dtype=float)
        for baseline in [f'Random-{size}-mean', f'PCA-{size}', f'IBS-{size}', 'Full']:
            contrasts.append(paired_comparison(scored, f'GRL-{size}-mean', baseline, settings))
    for row, p in zip(contrasts, holm_adjust([r['raw_p'] for r in contrasts])):
        row['holm_p'] = float(p); row['holm_family_size'] = len(contrasts)
    stability = []
    for size in sizes:
        for target in targets:
            overlaps = []; jaccards = []
            for i, left in enumerate(training_seeds):
                a = set(methods[f'GRL-{size}-seed{left}'][target])
                for right in training_seeds[i + 1:]:
                    b = set(methods[f'GRL-{size}-seed{right}'][target])
                    overlaps.append(len(a & b) / size); jaccards.append(len(a & b) / len(a | b))
            stability.append(dict(target=target, panel_size=size, mean_fraction_shared=float(np.mean(overlaps)) if overlaps else '',
                                  mean_jaccard=float(np.mean(jaccards)) if jaccards else ''))
    write_tsv(root / 'repeat_summary.tsv', summaries); write_tsv(root / 'repeat_comparisons.tsv', contrasts)
    write_tsv(root / 'panel_stability.tsv', stability)
