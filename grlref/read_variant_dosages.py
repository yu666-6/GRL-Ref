"""Exact-key biallelic diploid GT/DS reading through bcftools."""
from __future__ import annotations
import csv
import subprocess
from pathlib import Path
import numpy as np
from .load_analysis_settings import tool, query_text

def sample_names(settings, vcf):
    return query_text([tool(settings, 'bcftools'), 'query', '-l', vcf]).splitlines()

def gt_dosage(value):
    alleles = value.replace('|', '/').split('/')
    return float(sum(map(int, alleles))) if len(alleles) == 2 and all(a in ('0', '1') for a in alleles) else np.nan

def iter_variants(settings, vcf, samples=None, field='GT', regions=None):
    if field not in ('GT', 'DS'):
        raise ValueError('Only GT and DS are supported.')
    argv = [tool(settings, 'bcftools'), 'query']
    if samples is not None:
        argv += ['-s', ','.join(samples)]
    if regions is not None:
        argv += ['-R', str(regions)]
    argv += ['-f', '%CHROM\t%POS\t%REF\t%ALT[\t%' + field + ']\n', str(vcf)]
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True)
    try:
        for line in process.stdout:
            fields = line.rstrip('\n').split('\t')
            if len(fields) < 5 or ',' in fields[3] or len(fields[2]) != 1 or len(fields[3]) != 1:
                continue
            key = (fields[0], int(fields[1]), fields[2], fields[3])
            if samples is not None and len(fields) != len(samples) + 4:
                raise ValueError('Unexpected sample field count: ' + str(key))
            if field == 'GT':
                values = np.array([gt_dosage(v) for v in fields[4:]], dtype=np.float32)
            else:
                values = np.array([float(v) if v not in ('.', '') and ',' not in v else np.nan for v in fields[4:]], dtype=np.float32)
                if np.any(np.isfinite(values) & ((values < -1e-5) | (values > 2.00001))):
                    raise ValueError('DS outside diploid range at ' + str(key))
            yield key, values
        if process.wait() != 0:
            raise RuntimeError('bcftools query failed: ' + str(vcf))
    finally:
        if process.stdout is not None:
            process.stdout.close()
        if process.poll() is None:
            process.terminate()
            process.wait()

def read_feature_matrix(settings, vcf, names, regions):
    keys, values, seen = [], [], set()
    for key, dosage in iter_variants(settings, vcf, names, 'GT', regions):
        if key in seen:
            raise ValueError('Duplicate feature variant: ' + str(key))
        seen.add(key); keys.append(key); values.append(dosage)
    if not keys:
        raise ValueError('No feature variants matched.')
    return np.stack(values, axis=1), keys

def read_key_file(path):
    """Read the frozen evaluation TSV: chrom, pos, ref, alt (with header)."""
    import gzip
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as handle:
        rows = csv.DictReader(handle, delimiter='\t')
        keys = [(r['chrom'], int(r['pos']), r['ref'], r['alt']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate frozen evaluation keys.')
    return keys

def write_tsv(path, rows):
    rows = list(rows)
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader(); writer.writerows(rows)
