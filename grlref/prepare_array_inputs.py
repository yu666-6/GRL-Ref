"""Prepare visible array inputs and feature SNPs; never access held-out truth."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .load_analysis_settings import path_for, tool, new_output, run_command, write_json, write_names, checksum
from .read_variant_dosages import sample_names, read_feature_matrix, iter_variants, write_tsv

def prepare(settings, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    source = path_for(settings, settings['inputs']['resource_vcf'])
    observed = path_for(settings, settings['inputs']['observed_bed'])
    visible = folder / 'visible_array.vcf.gz'
    run_command([tool(settings, 'bcftools'), 'view', '-R', observed, '-m2', '-M2', '-v', 'snps', '-Oz', '-o', visible, source])
    run_command([tool(settings, 'bcftools'), 'index', '-f', visible])
    names = sample_names(settings, visible)
    if len(names) != len(set(names)):
        raise ValueError('Duplicate source samples.')
    expected = settings.get('protocol', {})
    if expected.get('samples') is not None and len(names) != expected['samples']:
        raise ValueError('Source sample count differs from configuration.')
    # Matching, strand resolution and deduplication are frozen in observed_bed.
    # The file is a REQUIRED upstream input, not inferred from withheld genotypes.
    feature_bed = settings['inputs'].get('feature_bed')
    if feature_bed:
        features = path_for(settings, feature_bed)
    else:
        prefix = folder / 'array_features'
        run_command([tool(settings, 'plink'), '--vcf', visible, '--double-id', '--chr-set', '18',
                     '--maf', str(expected.get('feature_maf', 0.05)), '--indep-pairwise', '50', '5', '0.2', '--out', prefix])
        ids = set((folder / 'array_features.prune.in').read_text().splitlines())
        # Retain exact variants selected by PLINK, not an approximate interval subset.
        text = __import__('subprocess').check_output([tool(settings, 'bcftools'), 'query', '-f', '%CHROM\t%POS\t%ID\n', str(visible)], text=True)
        records = [r.split('\t') for r in text.splitlines()]
        selected = [r for r in records if r[2] in ids]
        if len(selected) != len(ids) or '.' in ids:
            raise ValueError('PLINK-selected variant IDs must be unique and nonmissing; supply an exact feature_bed otherwise.')
        features = folder / 'selected_features.bed'
        features.write_text(''.join(f'{ch}\t{int(pos)-1}\t{pos}\n' for ch, pos, _ in selected), encoding='utf-8')
    matrix, keys = read_feature_matrix(settings, visible, names, features)
    if expected.get('feature_snps') is not None and matrix.shape[1] != expected['feature_snps']:
        raise ValueError('Feature SNP count differs from the frozen study configuration.')
    observed_keys = [k for k, _ in iter_variants(settings, visible, [names[0]], 'GT')]
    if len(observed_keys) != len(set(observed_keys)):
        raise ValueError('Duplicate visible array variants.')
    if expected.get('observed_snps') is not None and len(observed_keys) != expected['observed_snps']:
        raise ValueError('Visible array SNP count differs from configuration.')
    np.save(folder / 'feature_genotypes.npy', matrix)
    write_names(folder / 'sample_names.txt', names)
    write_tsv(folder / 'feature_keys.tsv', [dict(chrom=k[0], pos=k[1], ref=k[2], alt=k[3]) for k in keys])
    write_tsv(folder / 'observed_keys.tsv', [dict(chrom=k[0], pos=k[1], ref=k[2], alt=k[3]) for k in observed_keys])
    write_json(folder / 'input_description.json', dict(samples=len(names), observed_snps=len(observed_keys),
               feature_snps=len(keys), observed_bed_sha256=checksum(observed), feature_bed_sha256=checksum(features),
               information_scope='visible array genotypes from all existing samples; no truth VCF read'))
    return dict(names=names, genotypes=matrix, keys=keys, observed_keys=observed_keys, visible=visible)

def load_prepared(settings):
    root = path_for(settings, settings['inputs']['prepared_directory'])
    from .load_analysis_settings import read_names
    from .read_variant_dosages import read_key_file
    names = read_names(root / 'sample_names.txt')
    matrix = np.load(root / 'feature_genotypes.npy', mmap_mode='r')
    keys = read_key_file(root / 'feature_keys.tsv')
    observed = read_key_file(root / 'observed_keys.tsv')
    if matrix.shape != (len(names), len(keys)) or not set(keys) <= set(observed):
        raise ValueError('Prepared feature shape or observed-site membership mismatch.')
    finite = np.isfinite(matrix)
    if not np.isin(matrix[finite], [-1, 0, 1, 2]).all():
        raise ValueError('Feature genotypes must be ALT dosages 0/1/2; missing values are -1 or NaN.')
    if np.any(matrix == -1):
        matrix = np.where(matrix < 0, np.nan, matrix).astype(np.float32)
    return dict(names=names, genotypes=matrix, keys=keys, observed_keys=observed, visible=root / 'visible_array.vcf.gz')

def run(settings):
    prepare(settings, new_output(settings))
