"""Common-record SNP and sample dosage r-squared, with coverage counts."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .load_analysis_settings import path_for
from .read_variant_dosages import iter_variants, read_key_file, write_tsv

def align_truth(settings, spec, targets, observed_keys, folder):
    keys = read_key_file(path_for(settings, spec['evaluation_keys']))
    if set(keys) & set(observed_keys):
        raise ValueError('Evaluation keys overlap visible array loci.')
    if any(len(k[2]) != 1 or len(k[3]) != 1 or ',' in k[3] for k in keys):
        raise ValueError('Frozen evaluation keys must be biallelic SNPs.')
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    regions = folder / 'evaluation_positions.bed'
    regions.write_text(''.join(f'{ch}\t{pos-1}\t{pos}\n' for ch, pos in sorted({(k[0], k[1]) for k in keys})), encoding='utf-8')
    index = {k: j for j, k in enumerate(keys)}
    truth = np.lib.format.open_memmap(folder / 'truth.npy', mode='w+', dtype='float32', shape=(len(targets), len(keys)))
    truth[:] = np.nan; seen = set()
    for key, values in iter_variants(settings, path_for(settings, spec['truth_vcf']), targets, 'GT', regions):
        if key in index:
            if key in seen:
                raise ValueError('Duplicate truth variant.')
            truth[:, index[key]] = values; seen.add(key)
    truth.flush()
    return keys, index, truth, regions

def align_prediction(settings, predictions, targets, keys, index, regions, folder):
    result = np.lib.format.open_memmap(Path(folder) / 'dosages.npy', mode='w+', dtype='float32', shape=(len(targets), len(keys)))
    result[:] = np.nan
    for i, target in enumerate(targets):
        seen = set()
        for key, values in iter_variants(settings, predictions[target], [target], 'DS', regions):
            if key in index:
                if key in seen:
                    raise ValueError('Duplicate prediction variant.')
                result[i, index[key]] = values[0]; seen.add(key)
    result.flush()
    return result

def squared_correlation(x, y, mask, axis):
    n = mask.sum(axis=axis)
    safe = np.maximum(n, 1)
    sx = np.where(mask, x, 0).sum(axis=axis)
    sy = np.where(mask, y, 0).sum(axis=axis)
    mx = np.expand_dims(sx / safe, axis); my = np.expand_dims(sy / safe, axis)
    xc = np.where(mask, x - mx, 0); yc = np.where(mask, y - my, 0)
    vx, vy, cov = (xc * xc).sum(axis=axis), (yc * yc).sum(axis=axis), (xc * yc).sum(axis=axis)
    valid = (n >= 2) & (vx > 1e-12) & (vy > 1e-12)
    scores = np.full(n.shape, np.nan)
    scores[valid] = np.clip(cov[valid] ** 2 / (vx[valid] * vy[valid]), 0, 1)
    return scores, vx, vy

def score_common_records(truth, predictions, keys, targets, folder, minimum_targets=5, minimum_sites=1000):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    methods = list(predictions)
    t, m = truth.shape
    per_site = {method: np.lib.format.open_memmap(folder / (method + '.site_r2.npy'), mode='w+', dtype='float32', shape=(m,)) for method in methods}
    sums = {method: np.zeros((t, 6)) for method in methods}
    counts = {method: dict(nonfinite_dosages=0, constant_prediction_sites=0) for method in methods}
    common_sites = np.zeros(m, bool)
    truth_polymorphic = 0; insufficient_targets = 0
    maf_counts = np.zeros(4, int); maf_sums = {method: np.zeros(4) for method in methods}
    for start in range(0, m, 8192):
        end = min(start + 8192, m)
        g = np.asarray(truth[:, start:end], dtype=float)
        values = {method: np.asarray(array[:, start:end], dtype=float) for method, array in predictions.items()}
        mask = np.isfinite(g) & (g >= 0)
        for method, array in values.items():
            counts[method]['nonfinite_dosages'] += int((~np.isfinite(array)).sum())
            mask &= np.isfinite(array)
        n = mask.sum(axis=0); safe = np.maximum(n, 1)
        gx = np.where(mask, g, 0)
        centered = np.where(mask, g - gx.sum(axis=0) / safe, 0)
        truth_var = (centered ** 2).sum(axis=0)
        truth_valid = (n >= minimum_targets) & (truth_var > 1e-12)
        truth_polymorphic += int(truth_valid.sum()); insufficient_targets += int((n < minimum_targets).sum())
        scored = {}; valid = truth_valid.copy()
        for method, array in values.items():
            r2, _, variance = squared_correlation(g, array, mask, 0)
            counts[method]['constant_prediction_sites'] += int(((n >= minimum_targets) & (variance <= 1e-12)).sum())
            scored[method] = r2; valid &= np.isfinite(r2)
            y = np.where(mask, array, 0)
            s = sums[method]
            s[:, 0] += mask.sum(axis=1); s[:, 1] += gx.sum(axis=1); s[:, 2] += y.sum(axis=1)
            s[:, 3] += (gx * gx).sum(axis=1); s[:, 4] += (y * y).sum(axis=1); s[:, 5] += (gx * y).sum(axis=1)
        common_sites[start:end] = valid
        maf = gx.sum(axis=0) / (2 * safe); maf = np.minimum(maf, 1 - maf)
        strata = [(maf > lo) & (maf <= hi) & valid for lo, hi in [(0, .01), (.01, .05), (.05, .1), (.1, .5)]]
        for j, chosen in enumerate(strata):
            maf_counts[j] += int(chosen.sum())
        for method in methods:
            r = scored[method]; r[~valid] = np.nan
            per_site[method][start:end] = r
            for j, chosen in enumerate(strata):
                maf_sums[method][j] += float(np.nansum(r[chosen]))
    if not common_sites.any():
        raise ValueError('No common valid SNPs across configurations.')
    sample_scores = {}
    for method, s in sums.items():
        n, sx, sy, sxx, syy, sxy = s.T
        safe = np.maximum(n, 1); vx = sxx - sx * sx / safe; vy = syy - sy * sy / safe
        valid = (n >= minimum_sites) & (vx > 1e-12) & (vy > 1e-12)
        scores = np.full(t, np.nan)
        scores[valid] = np.clip((sxy[valid] - sx[valid] * sy[valid] / n[valid]) ** 2 / (vx[valid] * vy[valid]), 0, 1)
        sample_scores[method] = scores
        per_site[method].flush()
    common_targets = np.logical_and.reduce([np.isfinite(v) for v in sample_scores.values()])
    if not common_targets.any():
        raise ValueError('No common valid targets.')
    summaries, target_rows, frequency_rows = [], [], []
    for method in methods:
        snp = per_site[method][common_sites]
        target = sample_scores[method][common_targets]
        summaries.append(dict(method=method, mean_snp_r2=float(snp.mean(dtype=float)), mean_sample_r2=float(target.mean()),
               common_valid_snps=int(common_sites.sum()), common_valid_targets=int(common_targets.sum()),
               frozen_evaluation_sites=m, truth_polymorphic_with_minimum_targets=truth_polymorphic,
               insufficient_target_sites=insufficient_targets, **counts[method]))
        for i, name in enumerate(targets):
            target_rows.append(dict(method=method, target=name, dosage_r2=float(sample_scores[method][i]) if np.isfinite(sample_scores[method][i]) else '',
                                    common_finite_sites=int(sums[method][i, 0]), included=bool(common_targets[i])))
        for j, label in enumerate(['(0,0.01]', '(0.01,0.05]', '(0.05,0.1]', '(0.1,0.5]']):
            frequency_rows.append(dict(method=method, maf_bin=label, common_valid_snps=int(maf_counts[j]),
                     mean_snp_r2=float(maf_sums[method][j] / maf_counts[j]) if maf_counts[j] else 'NA'))
    write_tsv(folder / 'method_summary.tsv', summaries)
    write_tsv(folder / 'target_scores.tsv', target_rows)
    write_tsv(folder / 'maf_strata.tsv', frequency_rows)
    np.save(folder / 'common_snp_mask.npy', common_sites)
    np.save(folder / 'common_target_mask.npy', common_targets)
    return dict(summary=summaries, site_scores=per_site, sample_scores=sample_scores,
                common_sites=common_sites, common_targets=common_targets, keys=keys)

def evaluate_predictions(settings, spec, prepared, targets, predictions, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    keys, index, truth, regions = align_truth(settings, spec, targets, prepared['observed_keys'], folder)
    arrays = {}
    for method, output in predictions.items():
        sub = folder / method; sub.mkdir(exist_ok=True)
        arrays[method] = align_prediction(settings, output, targets, keys, index, regions, sub)
    return score_common_records(truth, arrays, keys, targets, folder,
                settings.get('evaluation', {}).get('minimum_targets', 5), settings.get('evaluation', {}).get('minimum_sites', 1000))
