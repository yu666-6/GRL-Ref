"""Summarize actual selected panels by supplied source-annotation flags."""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
from .load_analysis_settings import new_output, path_for, read_names
from .read_variant_dosages import write_tsv

def truth_flag(value):
    if value.lower() not in ('true', 'false', '0', '1'):
        raise ValueError('Category flags must be true/false or 0/1.')
    return value.lower() in ('true', '1')

def run(settings):
    root = new_output(settings)
    with path_for(settings, settings['inputs']['sample_annotations']).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    annotation = {r['sample_id']: r for r in rows}
    if len(annotation) != len(rows):
        raise ValueError('Duplicate sample annotations.')
    detail = []; summary = []
    for dataset, spec in settings['panel_directories'].items():
        for method, value in spec.items():
            panels = sorted(path_for(settings, value).glob('*.txt'))
            if not panels:
                raise ValueError('No panel lists found for ' + dataset + '/' + method)
            for path in panels:
                names = read_names(path)
                if not set(names) <= set(annotation):
                    raise ValueError('Selected IDs missing from category annotations.')
                wild = sum(truth_flag(annotation[n]['wild_boar']) for n in names)
                other = sum(truth_flag(annotation[n]['other_species']) for n in names)
                detail.append(dict(dataset=dataset, method=method, target=path.stem, panel_size=len(names),
                                   wild_boar_count=wild, other_species_count=other))
            subset = [r for r in detail if r['dataset'] == dataset and r['method'] == method]
            summary.append(dict(dataset=dataset, method=method, panels=len(subset),
                                panels_with_wild_boar=sum(r['wild_boar_count'] > 0 for r in subset),
                                panels_with_other_species=sum(r['other_species_count'] > 0 for r in subset)))
    write_tsv(root / 'panel_categories.tsv', detail); write_tsv(root / 'category_summary.tsv', summary)
