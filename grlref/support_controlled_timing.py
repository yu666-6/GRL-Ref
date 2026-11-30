"""Support functions retained from the recorded cost workflow; not a command-line entry."""
from __future__ import annotations
import argparse
import concurrent.futures as futures
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
import numpy as np
LOCK = threading.RLock()
C = {}
ROOT = None
RUN_ID = None
LOG = None

def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)

def log(msg):
    line = f'[{now()}] {msg}'
    with LOCK:
        print(line, flush=True)
        if LOG is not None:
            with LOG.open('a', encoding='utf-8') as f:
                f.write(line + '\n')

def status(stage, **kw):
    with LOCK:
        dump(ROOT / 'status.json', dict(time=now(), pid=os.getpid(), run_id=RUN_ID, stage=stage, **kw))
    log('STAGE ' + stage + ' ' + json.dumps(kw))

def query(cmd):
    return subprocess.check_output([str(x) for x in cmd], text=True).strip()

def command(cmd, name):
    cmd = [str(x) for x in cmd]
    lp = ROOT / 'logs' / (name + '.log')
    lp.parent.mkdir(parents=True, exist_ok=True)
    rp = lp.with_suffix('.resources.txt')
    started = time.time()
    log('COMMAND ' + name)
    with lp.open('ab') as f:
        f.write(('\n' + now() + ' ' + json.dumps(cmd) + '\n').encode())
        subprocess.run(['/usr/bin/time', '-v', '-o', str(rp)] + cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    return time.time() - started

def file_stat(p):
    p = Path(p)
    s = p.stat()
    return dict(path=str(p.resolve()), bytes=s.st_size, mtime_ns=s.st_mtime_ns)

def checkpoint(name):
    return ROOT / 'checkpoints' / (name + '.json')

def done(name):
    p = checkpoint(name)
    if not p.exists():
        return False
    j = json.loads(p.read_text())
    if j['run_id'] != RUN_ID:
        raise RuntimeError('Incompatible checkpoint: ' + name)
    for f in j['files']:
        if file_stat(f['path']) != f:
            raise RuntimeError('Completed output changed: ' + f['path'])
    return True

def complete(name, paths, **details):
    dump(checkpoint(name), dict(run_id=RUN_ID, completed=now(), files=[file_stat(p) for p in paths], **details))

def memory_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1024 ** 2
    raise RuntimeError('Cannot read MemAvailable')

def resource_gate(label, extra_gib=8):
    start = time.time()
    while True:
        disk = shutil.disk_usage(ROOT).free / 1024 ** 3
        if disk < C['min_disk_free_gib'] + extra_gib:
            raise RuntimeError(f"Disk stop {label}: {disk:.1f} GiB free, reserve {C['min_disk_free_gib']} + {extra_gib}")
        mem, load = (memory_available(), os.getloadavg()[0])
        if mem >= C['min_memory_available_gib'] and load <= C['max_load1']:
            return
        if time.time() - start > C['max_resource_wait_hours'] * 3600:
            raise RuntimeError('Resource wait timeout: ' + label)
        log(f'WAIT {label} available_memory={mem:.1f}GiB load={load:.1f}')
        time.sleep(C['resource_wait_seconds'])

def names(path):
    return Path(path).read_text().splitlines()

def vcf_samples(path):
    return query(['bcftools', 'query', '-l', path]).splitlines()

def index_vcf(path, label):
    command(['bcftools', 'index', '-f', path], label)
    return int(query(['bcftools', 'index', '-n', path]))

def temp_reference_cleanup(path):
    path = Path(path)
    allowed = (ROOT / 'tmp' / 'references').resolve()
    if path.resolve().parent != allowed:
        raise RuntimeError('Refusing cleanup outside new temporary references')
    for p in (path, Path(str(path) + '.csi')):
        if p.exists():
            p.unlink()

def initialize():
    global RUN_ID
    for d in ('logs', 'tmp/references', 'checkpoints', 'inputs', 'features', 'models', 'jobs', 'results', 'sample_lists'):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    prep = Path(C['prepared_root'])
    for name, expected in (('observed_chip_positions.bed', C['observed_bed_sha256']), ('observed_chip_loci.tsv', C['observed_loci_sha256'])):
        source = prep / '02_coordinate_matching/step4_marker_matching' / name
        if sha(source) != expected:
            raise RuntimeError('Frozen chip marker hash mismatch: ' + name)
        dest = ROOT / 'inputs' / name
        if dest.exists() and sha(dest) != expected:
            raise RuntimeError('Local chip marker copy mismatch')
        if not dest.exists():
            shutil.copyfile(source, dest)
    for name in ('targets.txt', 'reference_pool.txt'):
        source = prep / '03_sample_lists' / C['dataset'] / name
        dest = ROOT / 'sample_lists' / name
        if dest.exists() and sha(dest) != sha(source):
            raise RuntimeError('Sample lists changed')
        if not dest.exists():
            shutil.copyfile(source, dest)
    targets = names(ROOT / 'sample_lists/targets.txt')
    refs = names(ROOT / 'sample_lists/reference_pool.txt')
    all_names = vcf_samples(C['source_vcf'])
    assert len(targets) == len(set(targets)) == C['target_count']
    assert len(refs) == len(set(refs)) == C['reference_count']
    assert not set(targets).intersection(refs)
    assert set(targets + refs) == set(all_names) and len(all_names) == len(set(all_names))
    assert set(C['pilot_targets']).issubset(targets)
    assert vcf_samples(C['truth_vcf']) == targets
    assert len(C['random_seeds']) == len(C['training_seeds']) == 5
    for tool in ('bcftools', 'bgzip', 'tabix', 'plink2', 'java', '/usr/bin/time'):
        if shutil.which(tool) is None:
            raise RuntimeError('Missing software: ' + tool)
    import torch, torch_geometric, scipy, cyvcf2
    version = dict(python=sys.version, numpy=np.__version__, torch=torch.__version__, torch_geometric=torch_geometric.__version__, scipy=scipy.__version__, cyvcf2=cyvcf2.__version__, bcftools=query(['bcftools', '--version']).splitlines()[0], plink=query(['plink2', '--version']).splitlines()[0])
    fingerprint = dict(config=C, script_sha256=sha(__file__), source=file_stat(C['source_vcf']), source_index=file_stat(C['source_vcf'] + '.csi'), truth=file_stat(C['truth_vcf']), jar_sha256=sha(C['beagle_jar']), versions=version, target_sha256=sha(ROOT / 'sample_lists/targets.txt'), reference_sha256=sha(ROOT / 'sample_lists/reference_pool.txt'))
    RUN_ID = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    fp = ROOT / 'frozen_run.json'
    if fp.exists():
        if json.loads(fp.read_text())['run_id'] != RUN_ID:
            raise RuntimeError('Run fingerprint changed; use a new directory')
    else:
        dump(fp, dict(run_id=RUN_ID, started_at=now(), **fingerprint))
    status('READY', targets=len(targets), references=len(refs), random_repeats=5, grl_repeats=5, device='cpu')
    return (targets, refs, all_names)

def prepare_chip(all_names, targets):
    if done('chip_inputs'):
        return
    status('PREPARING_CHIP_INPUTS')
    resource_gate('chip preparation')
    bed = ROOT / 'inputs/observed_chip_positions.bed'
    chip = ROOT / 'inputs/chip_all.vcf.gz'
    part = ROOT / 'inputs/chip_all.partial.vcf.gz'
    command(['bcftools', 'view', '-R', bed, '-m2', '-M2', '-v', 'snps', '-Oz', '--threads', '2', '-o', part, C['source_vcf']], 'extract_chip')
    n = index_vcf(part, 'index_chip')
    assert n == C['observed_marker_count'] and vcf_samples(part) == all_names
    os.replace(part, chip)
    os.replace(str(part) + '.csi', str(chip) + '.csi')
    from cyvcf2 import VCF
    rows, keys = ([], [])
    expected = []
    with (ROOT / 'inputs/observed_chip_loci.tsv').open() as f:
        for r in csv.DictReader(f, delimiter='\t'):
            expected.append((r['CHROM'], int(r['POS']), r['REF'], r['ALT']))
    v = VCF(str(chip))
    for rec in v:
        keys.append((rec.CHROM, rec.POS, rec.REF, rec.ALT[0]))
        g = np.array(rec.genotypes, dtype=np.int16)[:, :2]
        dosage = g.sum(axis=1)
        dosage[(g < 0).any(axis=1)] = -1
        assert np.isin(dosage, [-1, 0, 1, 2]).all()
        rows.append(dosage.astype(np.int8))
    v.close()
    assert keys == expected
    D = np.stack(rows, axis=1)
    assert D.shape == (len(all_names), C['observed_marker_count'])
    np.save(ROOT / 'inputs/chip_dosage.npy', D)
    (ROOT / 'inputs/all_samples.txt').write_text('\n'.join(all_names) + '\n')
    paths = [chip, Path(str(chip) + '.csi'), ROOT / 'inputs/chip_dosage.npy', ROOT / 'inputs/all_samples.txt']
    for t in targets:
        raw = ROOT / 'tmp' / (t + '.raw.vcf.gz')
        out = ROOT / 'inputs' / (t + '.chip.vcf.gz')
        command(['bcftools', 'view', '-s', t, '-Oz', '-o', raw, chip], 'target_extract/' + t)
        command(['bcftools', '+setGT', raw, '-Oz', '-o', out, '--', '-t', 'a', '-n', 'u'], 'target_unphase/' + t)
        assert index_vcf(out, 'target_index/' + t) == C['observed_marker_count']
        assert vcf_samples(out) == [t]
        check = VCF(str(out))
        for i, rec in enumerate(check):
            g = rec.genotypes[0]
            assert not g[2], 'Dense-derived target phase must not enter chip experiment'
            actual = -1 if min(g[:2]) < 0 else sum(g[:2])
            assert actual == int(D[all_names.index(t), i])
        check.close()
        raw.unlink()
        paths.extend([out, Path(str(out) + '.csi')])
    complete('chip_inputs', paths, observed_markers=D.shape[1], target_input_unphased=True)

def compute_features():
    if done('features'):
        return
    status('COMPUTING_CHIP_PCA_IBS_GRAPH')
    resource_gate('features')
    pref = ROOT / 'features/chip'
    command(['plink2', '--vcf', ROOT / 'inputs/chip_all.vcf.gz', '--double-id', '--allow-extra-chr', '--set-all-var-ids', '@:#:$r:$a', '--maf', str(C['feature_maf']), '--indep-pairwise'] + list(map(str, C['ld_prune'])) + ['--threads', str(C['cpu_threads']), '--memory', '16000', '--out', pref], 'ld_pruning')
    keep = set(names(str(pref) + '.prune.in'))
    variants = []
    with (ROOT / 'inputs/observed_chip_loci.tsv').open() as f:
        for r in csv.DictReader(f, delimiter='\t'):
            variants.append(r)
    keepidx = [i for i, r in enumerate(variants) if f"{r['CHROM']}:{r['POS']}:{r['REF']}:{r['ALT']}" in keep]
    assert len(keepidx) == len(keep) and len(keepidx) > C['pc_components']
    D = np.load(ROOT / 'inputs/chip_dosage.npy')[:, keepidx]
    np.save(ROOT / 'features/feature_indices.npy', np.array(keepidx))
    visible = D >= 0
    denom = visible.sum(axis=0)
    means = np.where(visible, D, 0).sum(axis=0) / denom
    X = np.where(visible, D, means).astype(np.float64)
    X -= means
    gram = X @ X.T
    from scipy.linalg import eigh
    vals, vecs = eigh(gram, subset_by_index=(len(D) - C['pc_components'], len(D) - 1), driver='evr')
    vals, vecs = (vals[::-1], vecs[:, ::-1])
    assert vals[-1] > vals[0] * 1e-10, 'Insufficient rank for fixed PC dimension'
    pc = vecs * np.sqrt(np.maximum(vals, 0))
    for j in range(pc.shape[1]):
        if pc[np.argmax(np.abs(pc[:, j])), j] < 0:
            pc[:, j] *= -1
    mean, std = (pc.mean(axis=0), pc.std(axis=0))
    assert np.all(std > 0)
    pcs = ((pc - mean) / std).astype(np.float32)
    np.save(ROOT / 'features/pca.npy', pcs)
    np.savez(ROOT / 'features/pca_parameters.npz', genotype_means=means, pc_mean=mean, pc_std=std, eigenvalues=vals, sample_eigenvectors=vecs)
    log(f'PCA_COMPLETE feature_snps={len(keepidx)}')
    V = visible.astype(np.float32)
    jointly = V @ V.T
    assert (jointly > 0).all()
    same = np.zeros_like(jointly)
    for genotype in (0, 1, 2):
        indicator = (D == genotype).astype(np.float32)
        same += indicator @ indicator.T
        log('IBS_GENOTYPE_COMPLETED ' + str(genotype))
    dist = np.clip(1.0 - same / jointly, 0, 1)
    assert np.allclose(dist, dist.T) and np.all(np.diag(dist) == 0)
    for a, b in ((0, 1), (99, 100), (500, 501), (len(D) - 2, len(D) - 1)):
        m = (D[a] >= 0) & (D[b] >= 0)
        direct = 1.0 - np.mean(D[a, m] == D[b, m])
        assert abs(float(dist[a, b]) - direct) < 1e-06
    np.save(ROOT / 'features/ibs.npy', dist)
    graph = dist.copy()
    np.fill_diagonal(graph, np.inf)
    nn = np.argsort(graph, axis=1, kind='stable')[:, :C['neighbors']]
    edge = np.stack([np.repeat(np.arange(len(D)), C['neighbors']), nn.reshape(-1)])
    assert np.all(edge[0] != edge[1])
    np.save(ROOT / 'features/edge_index.npy', edge)
    report = dict(features=len(keepidx), pca_shape=list(pcs.shape), graph_shape=list(edge.shape), scope=C['feature_scope'], distance='1 - exact genotype match fraction on jointly observed chip feature sites', target_truth_used=False, direction=C['graph_direction'], missing_genotypes=int((D < 0).sum()))
    dump(ROOT / 'features/report.json', report)
    complete('features', [ROOT / 'features' / x for x in ('chip.prune.in', 'feature_indices.npy', 'pca.npy', 'pca_parameters.npz', 'ibs.npy', 'edge_index.npy', 'report.json')], **report)

def train(seed):
    key = f'training_{seed}'
    if done(key):
        return
    status('GRL_TRAINING', seed=seed)
    resource_gate('CPU training')
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
    torch.set_num_threads(C['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    class Block(nn.Module):

        def __init__(self, widths):
            super().__init__()
            self.convs = nn.ModuleList([GCNConv(a, b) for a, b in zip(widths[:-1], widths[1:])])
            self.bns = nn.ModuleList([nn.BatchNorm1d(n) for n in widths[1:-1]])

        def forward(self, x, e):
            for i, layer in enumerate(self.convs):
                x = layer(x, e)
                if i < len(self.bns):
                    x = F.relu(self.bns[i](x))
            return x

    class Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.encoder = Block([64, 512, 256, 64])
            self.decoder = Block([64, 256, 512, 64])

        def forward(self, x, e):
            z = self.encoder(x, e)
            return (self.decoder(z, e), z)
    folder = ROOT / 'models' / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    x = torch.tensor(np.load(ROOT / 'features/pca.npy'), dtype=torch.float32)
    edge = torch.tensor(np.load(ROOT / 'features/edge_index.npy'), dtype=torch.long)
    order = np.random.RandomState(C['split_seed']).permutation(len(x))
    cut = int(len(x) * C['training_fraction'])
    ti, vi = (torch.tensor(order[:cut]), torch.tensor(order[cut:]))
    np.savez(folder / 'node_split.npz', train=order[:cut], validation=order[cut:])
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=C['learning_rate'], weight_decay=C['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=150, T_mult=2)
    best, epoch_best, stale, history, started = (float('inf'), None, 0, [], time.time())
    for epoch in range(1, C['max_epochs'] + 1):
        model.train()
        optimizer.zero_grad()
        recon, z = model(x, edge)
        mse = F.mse_loss(recon[ti], x[ti])
        variance = F.relu(1.0 - z.std(dim=0)).mean()
        loss = mse + C['variance_weight'] * variance
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch == 1 or epoch % C['validation_every'] == 0:
            model.eval()
            with torch.no_grad():
                vr, vz = model(x, edge)
                val = float(F.mse_loss(vr[vi], x[vi]))
            history.append(dict(epoch=epoch, train_mse=float(mse), validation_mse=val))
            log(f'TRAIN seed={seed} epoch={epoch} validation_mse={val:.6g}')
            if val < best:
                best, epoch_best, stale = (val, epoch, 0)
                torch.save(model.state_dict(), folder / 'best_model.pt')
                np.save(folder / 'embedding.npy', vz.numpy())
            else:
                stale += 1
            if stale >= C['early_stop_checks']:
                break
    assert epoch_best is not None
    model.load_state_dict(torch.load(folder / 'best_model.pt', map_location='cpu', weights_only=True))
    model.eval()
    with torch.no_grad():
        _, checked = model(x, edge)
    embed = np.load(folder / 'embedding.npy')
    assert np.isfinite(embed).all() and embed.shape == tuple(x.shape)
    assert np.allclose(checked.numpy(), embed, atol=1e-06)
    report = dict(seed=seed, fixed_split_seed=C['split_seed'], device='cpu', best_epoch=epoch_best, best_validation_mse=best, epochs_run=epoch, elapsed_seconds=time.time() - started, selection='validation reconstruction only; no test accuracy or labels', history=history)
    dump(folder / 'report.json', report)
    complete(key, [folder / f for f in ('best_model.pt', 'embedding.npy', 'node_split.npz', 'report.json')])

def cosine_scores(embedding, target_idx, ref_idx):
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise RuntimeError('Zero-length similarity vector')
    unit = embedding / norm
    return unit[target_idx] @ unit[ref_idx].T

def child_seed(seed, target, size):
    return int.from_bytes(hashlib.sha256(f'{seed}|{target}|{size}'.encode()).digest()[:4], 'big')

def selections(targets, refs, all_names):
    p = ROOT / 'selections.json'
    if done('selections'):
        return json.loads(p.read_text())
    ri = np.array([all_names.index(n) for n in refs])
    ti = np.array([all_names.index(n) for n in targets])
    pcs = cosine_scores(np.load(ROOT / 'features/pca.npy'), ti, ri)
    ibs = np.load(ROOT / 'features/ibs.npy')[np.ix_(ti, ri)]
    embeddings = {s: cosine_scores(np.load(ROOT / f'models/{s}/embedding.npy'), ti, ri) for s in C['training_seeds']}
    jobs = []
    for i, target in enumerate(targets):
        jobs.append(dict(target=target, method='Full', size=len(refs), seed=None, reference_names=refs))
        for size in C['panel_sizes']:
            for method, score in (('PCA', -pcs[i]), ('IBS', ibs[i])):
                idx = ri[np.lexsort((ri, score))[:size]]
                jobs.append(dict(target=target, method=method, size=size, seed=None, reference_names=[all_names[j] for j in idx]))
            for seed in C['random_seeds']:
                derived = child_seed(seed, target, size)
                idx = np.random.RandomState(derived).choice(ri, size=size, replace=False)
                jobs.append(dict(target=target, method='Random', size=size, seed=seed, derived_seed=derived, reference_names=[all_names[j] for j in idx]))
            for seed, score in embeddings.items():
                idx = ri[np.lexsort((ri, -score[i]))[:size]]
                jobs.append(dict(target=target, method='GRL', size=size, seed=seed, reference_names=[all_names[j] for j in idx]))
    for j in jobs:
        assert len(j['reference_names']) == len(set(j['reference_names'])) == j['size']
        assert not set(j['reference_names']).intersection(targets)
        assert set(j['reference_names']).issubset(refs)
        j['config'] = f"{j['method']}_{(j['size'] if j['method'] != 'Full' else 'all')}" + (f"_seed{j['seed']}" if j['seed'] is not None else '')
        j['id'] = j['config'] + '/' + j['target']
    assert len(jobs) == C['target_count'] * 25
    dump(p, jobs)
    complete('selections', [p], jobs=len(jobs))
    return jobs

def prepare_evaluation(targets):
    if done('evaluation_input'):
        return
    status('PREPARING_EVALUATION_ONLY_TRUTH')
    from cyvcf2 import VCF
    out = ROOT / 'inputs/evaluation_truth.vcf.gz'
    command(['bcftools', 'view', '-T', '^' + str(ROOT / 'inputs/observed_chip_positions.bed'), '-m2', '-M2', '-v', 'snps', '-Oz', '-o', out, C['truth_vcf']], 'evaluation_truth')
    n = index_vcf(out, 'evaluation_truth_index')
    assert vcf_samples(out) == targets and n > C['minimum_eval_sites_per_target']
    truth = np.lib.format.open_memmap(ROOT / 'inputs/truth.npy', mode='w+', dtype='int8', shape=(n, len(targets)))
    code = np.empty(n, dtype=np.int64)
    alleles = np.empty((n, 2), dtype='S1')
    chippos = set()
    with (ROOT / 'inputs/observed_chip_loci.tsv').open() as f:
        for r in csv.DictReader(f, delimiter='\t'):
            chippos.add((int(r['CHROM']), int(r['POS'])))
    v = VCF(str(out))
    bed = ROOT / 'inputs/evaluation.bed'
    with bed.open('w') as f:
        for i, rec in enumerate(v):
            chrom = int(rec.CHROM)
            assert 1 <= chrom <= 18 and (chrom, rec.POS) not in chippos
            assert len(rec.REF) == len(rec.ALT[0]) == 1
            code[i] = chrom * 1000000000 + rec.POS
            alleles[i] = [rec.REF, rec.ALT[0]]
            g = np.array(rec.genotypes, dtype=np.int16)[:, :2]
            dosage = g.sum(axis=1)
            dosage[(g < 0).any(axis=1)] = -1
            truth[i] = dosage
            f.write(f'{chrom}\t{rec.POS - 1}\t{rec.POS}\n')
    v.close()
    assert i + 1 == n and np.all(np.diff(code) > 0), 'Evaluation keys not unique or sorted'
    truth.flush()
    np.save(ROOT / 'inputs/evaluation_codes.npy', code)
    np.save(ROOT / 'inputs/evaluation_alleles.npy', alleles)
    dump(ROOT / 'inputs/evaluation_report.json', dict(sites=n, targets=len(targets), scope=C['evaluation_scope'], observed_chip_positions_excluded=True, note='Truth is used only by scoring; not by features or selection'))
    complete('evaluation_input', [out, Path(str(out) + '.csi'), bed] + [ROOT / 'inputs' / f for f in ('truth.npy', 'evaluation_codes.npy', 'evaluation_alleles.npy', 'evaluation_report.json')])

def build_full_reference(refs):
    ref = ROOT / 'inputs/full_reference.vcf.gz'
    if done('full_reference'):
        return ref
    status('BUILDING_FULL_REFERENCE')
    resource_gate('full reference', 12)
    command(['bcftools', 'view', '-S', ROOT / 'sample_lists/reference_pool.txt', '-Oz', '--threads', '2', '-o', ref, C['source_vcf']], 'full_reference')
    n = index_vcf(ref, 'full_reference_index')
    assert vcf_samples(ref) == refs
    assert n == int(query(['bcftools', 'index', '-n', C['source_vcf']]))
    complete('full_reference', [ref, Path(str(ref) + '.csi')], variants=n)
    return ref

def score_one(job, path, folder, code, alleles):
    target = job['target']
    assert vcf_samples(path) == [target]
    data = np.full(len(code), np.nan, dtype=np.float32)
    cmd = ['bcftools', 'query', '-R', str(ROOT / 'inputs/evaluation.bed'), '-f', '%CHROM\t%POS\t%REF\t%ALT[\t%DS]\n', str(path)]
    count, previous = (0, -1)
    with (folder / 'query.stderr.log').open('wb') as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=2 ** 20)
        try:
            for line in proc.stdout:
                chrom, pos, ref, alt, ds = line.rstrip('\n').split('\t')
                key = int(chrom) * 1000000000 + int(pos)
                k = previous + 1
                if k >= len(code) or code[k] != key:
                    k = int(np.searchsorted(code, key))
                if k >= len(code) or code[k] != key:
                    raise RuntimeError('Unexpected evaluation key')
                assert k > previous, 'Duplicate/conflicting evaluation rows'
                assert ref.encode() == alleles[k, 0] and alt.encode() == alleles[k, 1], 'Alleles differ'
                previous = k
                if ds != '.':
                    value = float(ds)
                    if not math.isfinite(value) or not -1e-05 <= value <= 2.00001:
                        raise RuntimeError('Invalid dosage: ' + ds)
                    data[k] = value
                count += 1
            rc = proc.wait()
            if rc:
                raise RuntimeError('Dosage query failed: ' + job['id'])
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    assert count == len(code) and np.isfinite(data).sum() >= C['minimum_eval_sites_per_target'], (count, len(code))
    ds_path = folder / 'evaluation_ds.npy'
    np.save(ds_path, data)
    return (ds_path, int(np.isfinite(data).sum()))

def run_job(job, fullref, code, alleles):
    cp = 'jobs/' + job['id']
    folder = ROOT / 'jobs' / job['id']
    folder.mkdir(parents=True, exist_ok=True)
    if done(cp):
        return json.loads((folder / 'result.json').read_text())
    resource_gate(job['id'], 12)
    listfile = folder / 'reference_names.txt'
    listfile.write_text('\n'.join(job['reference_names']) + '\n')
    temp = ROOT / 'tmp/references' / (job['id'].replace('/', '__') + '.vcf.gz')
    ref = fullref
    started = time.time()
    log('JOB_START ' + job['id'])
    if job['method'] != 'Full':
        command(['bcftools', 'view', '-S', listfile, '-Oz', '--threads', '2', '-o', temp, fullref], 'reference/' + job['id'])
        assert index_vcf(temp, 'reference_index/' + job['id']) == len_ref_variants()
        got = vcf_samples(temp)
        assert len(got) == job['size'] and set(got) == set(job['reference_names'])
        ref = temp
    prefix = folder / 'imputed.partial'
    out = folder / 'imputed.vcf.gz'
    cmd = ['java', f"-Xmx{C['java_heap_gib']}g", '-Djava.io.tmpdir=' + str(ROOT / 'tmp'), '-jar', C['beagle_jar'], 'gt=' + str(ROOT / 'inputs' / (job['target'] + '.chip.vcf.gz')), 'ref=' + str(ref), f"ne={C['ne']}", f"nthreads={C['beagle_threads']}", f"seed={C['beagle_seed']}", 'out=' + str(prefix)]
    elapsed = command(cmd, 'beagle/' + job['id'])
    part = Path(str(prefix) + '.vcf.gz')
    count = index_vcf(part, 'imputed_index/' + job['id'])
    assert count == len_ref_variants(), (count, len_ref_variants())
    ds, valid = score_one(job, part, folder, code, alleles)
    os.replace(part, out)
    os.replace(str(part) + '.csi', str(out) + '.csi')
    report = dict(id=job['id'], config=job['config'], target=job['target'], method=job['method'], size=job['size'], seed=job['seed'], derived_seed=job.get('derived_seed'), completed=now(), elapsed_seconds=time.time() - started, beagle_seconds=elapsed, variants=count, finite_evaluation_dosages=valid, imputed_bytes=out.stat().st_size, dosage_bytes=ds.stat().st_size, panel_sha256=sha(listfile), temporary_reference_bytes=ref.stat().st_size if job['method'] != 'Full' else 0)
    dump(folder / 'result.json', report)
    complete(cp, [out, Path(str(out) + '.csi'), ds, listfile, folder / 'result.json'])
    if job['method'] != 'Full' and C['delete_new_temporary_reference_after_validation']:
        temp_reference_cleanup(temp)
    log('JOB_PASS ' + job['id'] + f' elapsed_minutes={(time.time() - started) / 60:.1f}')
    return report
_REF_COUNT = None

def len_ref_variants():
    global _REF_COUNT
    if _REF_COUNT is None:
        _REF_COUNT = int(query(['bcftools', 'index', '-n', ROOT / 'inputs/full_reference.vcf.gz']))
    return _REF_COUNT

def run_jobs(jobs, fullref):
    code = np.load(ROOT / 'inputs/evaluation_codes.npy', mmap_mode='r')
    alleles = np.load(ROOT / 'inputs/evaluation_alleles.npy', mmap_mode='r')
    reports, errors = ([], [])
    for offset in range(0, len(jobs), C['beagle_workers']):
        batch = jobs[offset:offset + C['beagle_workers']]
        with futures.ThreadPoolExecutor(max_workers=C['beagle_workers']) as pool:
            fs = [pool.submit(run_job, j, fullref, code, alleles) for j in batch]
            for f in fs:
                try:
                    reports.append(f.result())
                except Exception as e:
                    errors.append(str(e))
        if errors:
            raise RuntimeError('Job batch failed: ' + '; '.join(errors))
        status('IMPUTING', scheduled_in_phase=len(jobs), processed_in_phase=min(offset + C['beagle_workers'], len(jobs)))
    return reports

def r2_masked(truth, predicted, mask, axis):
    x = np.where(mask, truth, 0).astype(np.float64)
    y = np.where(mask, predicted, 0).astype(np.float64)
    n = mask.sum(axis=axis)
    safe = np.maximum(n, 1)
    sx, sy = (x.sum(axis=axis), y.sum(axis=axis))
    cov = (x * y).sum(axis=axis) - sx * sy / safe
    vx = (x * x).sum(axis=axis) - sx * sx / safe
    vy = (y * y).sum(axis=axis) - sy * sy / safe
    den = vx * vy
    result = np.full(np.shape(cov), np.nan, dtype=np.float64)
    good = (n >= 2) & (vx > 1e-12) & (vy > 1e-12)
    result[good] = np.clip(cov[good] ** 2 / den[good], 0, 1)
    return result

def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind='stable')
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return result

def aggregate(jobs, targets):
    if done('summaries'):
        return
    status('UNIFIED_SCORING_AND_SUMMARIES')
    resource_gate('final scoring', 20)
    config_names = list(dict.fromkeys((j['config'] for j in jobs)))
    N = len(np.load(ROOT / 'inputs/evaluation_codes.npy', mmap_mode='r'))
    T, K = (len(targets), len(config_names))
    gt = np.load(ROOT / 'inputs/truth.npy', mmap_mode='r')
    arrays = {}
    for config in config_names:
        path = ROOT / 'results' / (config + '.dosage.npy')
        matrix = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(T, N))
        for i, target in enumerate(targets):
            matrix[i] = np.load(ROOT / 'jobs' / config / target / 'evaluation_ds.npy', mmap_mode='r')
        matrix.flush()
        arrays[config] = matrix
    common = gt.T >= 0
    for matrix in arrays.values():
        common &= np.isfinite(matrix)
    counts_target = common.sum(axis=1)
    assert np.all(counts_target >= C['minimum_eval_sites_per_target'])
    sample_scores = {}
    site_scores = {c: np.lib.format.open_memmap(ROOT / 'results' / (c + '.per_snp_r2.npy'), mode='w+', dtype='float32', shape=(N,)) for c in config_names}
    for config, matrix in arrays.items():
        sample_scores[config] = r2_masked(gt.T, matrix, common, axis=1)
        assert np.isfinite(sample_scores[config]).all()
        for start in range(0, N, 25000):
            end = min(start + 25000, N)
            mask = common[:, start:end]
            r2 = r2_masked(gt[start:end].T, matrix[:, start:end], mask, axis=0)
            r2[mask.sum(axis=0) < C['minimum_eval_targets_per_snp']] = np.nan
            site_scores[config][start:end] = r2
        site_scores[config].flush()
    common_sites = np.ones(N, dtype=bool)
    for x in site_scores.values():
        common_sites &= np.isfinite(x)
    assert common_sites.sum() > 0
    np.save(ROOT / 'results/common_valid_snp_mask.npy', common_sites)
    np.save(ROOT / 'results/common_valid_target_site_mask.npy', common)
    rows = []
    for config in config_names:
        r = site_scores[config][common_sites]
        rows.append(dict(configuration=config, per_snp_mean_r2=float(r.mean(dtype=np.float64)), per_snp_median_r2=float(np.median(r)), valid_snps=int(common_sites.sum()), per_target_mean_r2=float(sample_scores[config].mean()), per_target_median_r2=float(np.median(sample_scores[config]))))
    dump(ROOT / 'results/run_summary.json', rows)
    with (ROOT / 'results/per_target_scores.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['configuration', 'target', 'r2', 'common_valid_sites'])
        for config in config_names:
            for i, target in enumerate(targets):
                w.writerow([config, target, sample_scores[config][i], counts_target[i]])
    stability = []
    for size in C['panel_sizes']:
        for target in targets:
            panels = [set(j['reference_names']) for j in jobs if j['method'] == 'GRL' and j['size'] == size and (j['target'] == target)]
            overlap, jaccard = ([], [])
            for a in range(len(panels)):
                for b in range(a + 1, len(panels)):
                    intersection = len(panels[a] & panels[b])
                    overlap.append(intersection / size)
                    jaccard.append(intersection / len(panels[a] | panels[b]))
            stability.append(dict(target=target, size=size, mean_fraction_shared=float(np.mean(overlap)), mean_jaccard=float(np.mean(jaccard))))
    dump(ROOT / 'results/grl_panel_stability.json', stability)
    from scipy.stats import wilcoxon
    code = np.load(ROOT / 'inputs/evaluation_codes.npy')
    valid_idx = np.flatnonzero(common_sites)
    chrom = code[valid_idx] // 1000000000
    pos = code[valid_idx] % 1000000000
    block = chrom * 10000 + (pos - 1) // C['genomic_block_bp']
    _, block_idx = np.unique(block, return_inverse=True)
    block_counts = np.bincount(block_idx)
    rng = np.random.RandomState(C['bootstrap_seed'])
    boot_t = rng.randint(0, T, size=(C['target_bootstrap_replicates'], T))
    boot_b = rng.randint(0, len(block_counts), size=(C['snp_block_bootstrap_replicates'], len(block_counts)))
    contrasts = []

    def matching(method, size):
        return list(dict.fromkeys((j['config'] for j in jobs if j['method'] == method and (method == 'Full' or j['size'] == size))))
    for size in C['panel_sizes']:
        gc = matching('GRL', size)
        gtarget = np.mean([sample_scores[c] for c in gc], axis=0)
        gsnp = np.mean([site_scores[c][common_sites] for c in gc], axis=0, dtype=np.float64)
        for method in ('Random', 'PCA', 'IBS', 'Full'):
            bc = matching(method, size)
            diff = gtarget - np.mean([sample_scores[c] for c in bc], axis=0)
            dsnp = gsnp - np.mean([site_scores[c][common_sites] for c in bc], axis=0, dtype=np.float64)
            ci = np.quantile(diff[boot_t].mean(axis=1), [0.025, 0.975])
            p = 1.0 if np.all(diff == 0) else float(wilcoxon(diff, zero_method='wilcox', alternative='two-sided', method='auto').pvalue)
            sums = np.bincount(block_idx, weights=dsnp)
            bmeans = sums[boot_b].sum(axis=1) / block_counts[boot_b].sum(axis=1)
            sci = np.quantile(bmeans, [0.025, 0.975])
            contrasts.append(dict(contrast=f'GRL-{size} minus {method}' + (f'-{size}' if method != 'Full' else ''), target_mean_difference=float(diff.mean()), target_median_difference=float(np.median(diff)), target_bootstrap_ci=ci.tolist(), wilcoxon_p=p, per_snp_mean_difference=float(dsnp.mean()), snp_block_bootstrap_ci=sci.tolist(), genomic_block_bp=C['genomic_block_bp'], note='Seeds averaged within target; SNP block CI conditional on these targets and trained runs'))
    for r, p in zip(contrasts, holm([r['wilcoxon_p'] for r in contrasts])):
        r['holm_p_Hybrid_8_comparisons'] = float(p)
    dump(ROOT / 'results/contrasts.json', contrasts)
    dump(ROOT / 'results/statistics_scope.json', dict(holm_family=C['holm_family'], target_bootstrap=C['target_bootstrap_replicates'], snp_block_bootstrap=C['snp_block_bootstrap_replicates'], bootstrap_seed=C['bootstrap_seed'], target_records=T, raw_evaluation_sites=N, common_valid_snps=int(common_sites.sum()), configurations=K, evaluation_scope=C['evaluation_scope']))
    complete('summaries', [ROOT / 'results' / f for f in ('run_summary.json', 'per_target_scores.csv', 'grl_panel_stability.json', 'contrasts.json', 'statistics_scope.json')])
