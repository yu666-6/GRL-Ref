#!/usr/bin/env python3
"""Controlled Hybrid timings; scientific inputs are mounted read-only by convention."""
import csv
import hashlib
import importlib.util
import json
import os
import resource
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MAIN = None
FORMAL = None
IDENTITY = None
ENGINE_HASH = '3b741c5a2586854dcc6765d03efe946ad7f9b9eed84772118481272a73f42ebd'
METHODS = {'Full_all': [], 'Random_200_seed101': [], 'PCA_200': ['feature_dosage', 'ld', 'pca'],
           'IBS_200': ['feature_dosage', 'ld', 'ibs'],
           'GRL_200_seed201': ['feature_dosage', 'ld', 'pca', 'ibs', 'graph', 'train']}
TARGETS = ('Hybrid44', 'Hybrid95')
HOST_LIMIT = 0.75
BENCHMARK_CPUS = 8
RAM_BUDGET_GIB = 48
DISK_BUDGET_GIB = 32
FILES = ROOT / 'inputs'
FEATURES = ROOT / 'features'
RESULTS = ROOT / 'results'
MEASURE = ROOT / 'measurements'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()


def stamp(path):
    stat = path.stat()
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def proc_rss_kib(parent):
    ps = subprocess.check_output(['ps', '-eo', 'pid=,ppid=,rss='], text=True)
    processes = [tuple(map(int, line.split())) for line in ps.splitlines() if line.strip()]
    tree = {parent}
    while True:
        updated = tree | {pid for pid, pp, _ in processes if pp in tree}
        if updated == tree:
            break
        tree = updated
    return sum(rss for pid, _, rss in processes if pid in tree)


def footprint():
    # Existing inputs and validation data are read from their original paths.
    # Count new physical allocation only. Keep logging and receipts outside it.
    total = 0
    for folder in ('inputs', 'features', 'models', 'jobs', 'tmp', 'results', 'sample_lists'):
        for path in (ROOT / folder).rglob('*'):
            if not path.is_symlink() and path.is_file():
                try:
                    total += path.stat().st_blocks * 512
                except FileNotFoundError:
                    continue
    return total


def inventory():
    require(MAIN.joinpath('status.json').exists(), 'Hybrid results unavailable')
    require(read(MAIN / 'status.json')['stage'] == 'COMPLETE', 'Hybrid repeat study incomplete')
    require(read(IDENTITY / 'status.json')['stage'] == 'COMPLETE', 'Identity study incomplete')
    formal = read(FORMAL / '12_evaluation/chip_comparison/results/COMPLETE.json')
    require(formal['pass'] and formal['all950_jobs_verified'], 'Formal study incomplete')
    config = read(MAIN / 'config.json')
    bed = Path(config['prepared_root']) / '02_coordinate_matching/step4_marker_matching'
    engine = Path(__file__).with_name('support_controlled_timing.py')
    require(sha(engine) == ENGINE_HASH, 'Original workflow code changed')
    small_inputs = [engine, MAIN / 'config.json', MAIN / 'selections.json',
                    MAIN / 'sample_lists/targets.txt', MAIN / 'sample_lists/reference_pool.txt',
                    Path(config['beagle_jar']), Path(__file__).resolve(),
                    bed / 'observed_chip_positions.bed', bed / 'observed_chip_loci.tsv']
    main_stats = [MAIN / 'results/run_summary.json', MAIN / 'inputs/evaluation_report.json',
                  MAIN / 'inputs/evaluation_codes.npy', MAIN / 'inputs/evaluation_alleles.npy',
                  MAIN / 'inputs/evaluation.bed', MAIN / 'inputs/chip_dosage.npy',
                  *(MAIN / 'inputs' / (t + '.chip.vcf.gz') for t in TARGETS),
                  *(MAIN / 'features' / n for n in ('feature_indices.npy', 'pca.npy', 'ibs.npy', 'edge_index.npy')),
                  MAIN / 'models/201/report.json', MAIN / 'models/201/embedding.npy',
                  *(MAIN / 'jobs' / method / t / 'evaluation_ds.npy' for method in METHODS for t in TARGETS)]
    large_inputs = [Path(config['source_vcf']), Path(config['source_vcf'] + '.csi')] + main_stats
    frozen = {'start': 'existing QC VCF and frozen chip-marker map', 'targets': TARGETS,
              'methods': list(METHODS), 'workers': 1, 'beagle_threads': config['beagle_threads'],
              'feature_threads': config['cpu_threads'], 'maximum_host_cpu_and_memory_fraction': HOST_LIMIT,
              'benchmark_cpu_limit': BENCHMARK_CPUS, 'benchmark_rss_limit_gib': RAM_BUDGET_GIB,
              'hashes': {str(path): sha(path) for path in small_inputs},
              'stamps': {str(path): stamp(path) for path in large_inputs},
              'host': subprocess.check_output(['hostname'], text=True).strip(),
              'versions': {tool: subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines()[0]
                           for tool, cmd in {'bcftools': ['bcftools', '--version'], 'plink2': ['plink2', '--version']}.items()}}
    return json.loads(json.dumps(frozen)), config


def engine(config):
    path = Path(__file__).with_name('support_controlled_timing.py')
    spec = importlib.util.spec_from_file_location('hybrid_workflow', path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    core.ROOT = ROOT
    core.C = config.copy()
    core.C.update(root=str(ROOT), beagle_workers=1, min_memory_available_gib=100, max_load1=65)
    core.LOG = ROOT / 'logs/engine.log'
    core.RUN_ID = sha(ROOT / 'frozen.json')
    core.status = lambda stage, **fields: core.log(f'{stage} {fields}')
    core.done = lambda key: False
    core.complete = lambda *args, **kwargs: None
    return core


def paths_for(stage):
    common = {
        'chip': [FILES / n for n in ('chip_all.vcf.gz', 'chip_all.vcf.gz.csi', 'all_samples.txt')],
        'feature_dosage': [FEATURES / 'chip_dosage.npy'],
        'ld': [FEATURES / n for n in ('chip.prune.in', 'feature_indices.npy')],
        'pca': [FEATURES / n for n in ('pca.npy', 'pca_parameters.npz')],
        'ibs': [FEATURES / 'ibs.npy'], 'graph': [FEATURES / 'edge_index.npy'],
        'train': [ROOT / 'models/201' / n for n in ('best_model.pt', 'embedding.npy', 'node_split.npz', 'report.json')],
        'full_reference': [FILES / n for n in ('full_reference.vcf.gz', 'full_reference.vcf.gz.csi')],
        'summary': [RESULTS / n for n in ('stages.csv', 'methods.csv', 'accuracy_context.json', 'validation.json')],
    }
    if stage in common:
        return common[stage]
    kind, name = stage.split(':', 1)
    if kind == 'target':
        return [FILES / (name + suffix) for suffix in ('.chip.vcf.gz', '.chip.vcf.gz.csi')]
    if kind == 'select':
        return [ROOT / 'sample_lists' / (name + '.json')]
    name = name.replace(':', '/', 1)
    return [ROOT / 'jobs' / name / f for f in ('imputed.vcf.gz', 'imputed.vcf.gz.csi', 'evaluation_ds.npy',
                                              'reference_names.txt', 'result.json', 'evaluation_timing.json')]


def feature_dosages():
    return np.load(FEATURES / 'chip_dosage.npy')[:, np.load(FEATURES / 'feature_indices.npy')]


def stage_work(stage, c):
    b = engine(c)
    b.resource_gate(stage, 20)
    source = Path(c['source_vcf'])
    directory = Path(c['prepared_root']) / '02_coordinate_matching/step4_marker_matching'
    chip = FILES / 'chip_all.vcf.gz'
    targets = b.names(MAIN / 'sample_lists/targets.txt')
    refs = b.names(MAIN / 'sample_lists/reference_pool.txt')
    require(len(targets) == len(set(targets)) == 48 and len(refs) == len(set(refs)) == 1554 and
            set(TARGETS) <= set(targets) and set(targets).isdisjoint(refs), 'Unexpected Hybrid sample lists')
    if stage == 'chip':
        bed = directory / 'observed_chip_positions.bed'
        loci = directory / 'observed_chip_loci.tsv'
        require(sha(bed) == c['observed_bed_sha256'] and sha(loci) == c['observed_loci_sha256'], 'Frozen chip markers changed')
        b.command(['bcftools', 'view', '-R', bed, '-m2', '-M2', '-v', 'snps', '-Oz', '--threads', '2', '-o', chip, source], 'chip/extract')
        count = b.index_vcf(chip, 'chip/index')
        samples = b.vcf_samples(chip)
        with loci.open() as f:
            expected = [(r['CHROM'], r['POS'], r['REF'], r['ALT']) for r in csv.DictReader(f, delimiter='\t')]
        keys = [tuple(line.split('\t')) for line in b.query(['bcftools', 'query', '-f', '%CHROM\t%POS\t%REF\t%ALT\n', chip]).splitlines()]
        require(keys == expected and count == len(expected) == c['observed_marker_count'], 'Chip keys or count differ')
        require(samples == b.vcf_samples(source) and set(samples) == set(targets + refs), 'Chip sample order or membership differs')
        (FILES / 'all_samples.txt').write_text('\n'.join(samples) + '\n')
    elif stage.startswith('target:'):
        target = stage.split(':')[1]
        require(target in TARGETS, 'Unexpected benchmark target')
        raw = ROOT / 'tmp' / (target + '.raw.vcf.gz')
        out = paths_for(stage)[0]
        b.command(['bcftools', 'view', '-s', target, '-Oz', '-o', raw, chip], 'target_extract/' + target)
        b.command(['bcftools', '+setGT', raw, '-Oz', '-o', out, '--', '-t', 'a', '-n', 'u'], 'target_unphase/' + target)
        require(b.index_vcf(out, 'target_index/' + target) == c['observed_marker_count'] and b.vcf_samples(out) == [target], 'Malformed target VCF')
        fmt = '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n'
        observed = b.query(['bcftools', 'query', '-f', fmt, out])
        expected = b.query(['bcftools', 'query', '-f', fmt, MAIN / 'inputs' / out.name])
        require(observed == expected and '|' not in observed, 'Target genotypes differ or are phased')
        raw.unlink()
    elif stage == 'full_reference':
        ref = paths_for(stage)[0]
        b.command(['bcftools', 'view', '-S', MAIN / 'sample_lists/reference_pool.txt', '-Oz', '--threads', '2', '-o', ref, source], 'full/build')
        count = b.index_vcf(ref, 'full/index')
        require(b.vcf_samples(ref) == refs and count == int(b.query(['bcftools', 'index', '-n', source])), 'Full reference membership or record count differs')
    elif stage == 'feature_dosage':
        from cyvcf2 import VCF
        samples = b.names(FILES / 'all_samples.txt')
        dosages = np.empty((len(samples), c['observed_marker_count']), dtype=np.int8)
        reader = VCF(str(chip))
        for ix, record in enumerate(reader):
            gt = np.asarray(record.genotypes, dtype=np.int16)[:, :2]
            dosage = np.where(np.any(gt < 0, axis=1), -1, gt.sum(axis=1))
            require(np.isin(dosage, [-1, 0, 1, 2]).all(), 'Invalid chip dosage')
            dosages[:, ix] = dosage
        reader.close()
        require(ix + 1 == dosages.shape[1] and np.array_equal(dosages, np.load(MAIN / 'inputs/chip_dosage.npy', mmap_mode='r')), 'Chip dosage differs from verified workflow')
        np.save(paths_for(stage)[0], dosages)
    elif stage == 'ld':
        pref = FEATURES / 'chip'
        b.command(['plink2', '--vcf', chip, '--double-id', '--allow-extra-chr', '--set-all-var-ids', '@:#:$r:$a',
                   '--maf', str(c['feature_maf']), '--indep-pairwise', *map(str, c['ld_prune']),
                   '--threads', str(c['cpu_threads']), '--memory', '16000', '--out', pref], 'features/ld')
        keep = set(b.names(FEATURES / 'chip.prune.in'))
        with (directory / 'observed_chip_loci.tsv').open() as f:
            indices = [i for i, r in enumerate(csv.DictReader(f, delimiter='\t'))
                       if f"{r['CHROM']}:{r['POS']}:{r['REF']}:{r['ALT']}" in keep]
        require(len(indices) == len(keep) > c['pc_components'] and np.array_equal(indices, np.load(MAIN / 'features/feature_indices.npy')), 'LD-selected markers differ')
        np.save(paths_for(stage)[1], indices)
    elif stage == 'pca':
        from scipy.linalg import eigh
        dosage = feature_dosages()
        visible = dosage >= 0
        means = np.where(visible, dosage, 0).sum(axis=0) / visible.sum(axis=0)
        x = np.where(visible, dosage, means).astype(np.float64)
        x -= means
        values, vectors = eigh(x @ x.T, subset_by_index=(len(x) - c['pc_components'], len(x) - 1), driver='evr')
        values, vectors = values[::-1], vectors[:, ::-1]
        require(values[-1] > values[0] * 1e-10, 'Insufficient PCA rank')
        pc = vectors * np.sqrt(values)
        for column in range(pc.shape[1]):
            if pc[np.argmax(np.abs(pc[:, column])), column] < 0:
                pc[:, column] *= -1
        mean, std = pc.mean(axis=0), pc.std(axis=0)
        standardized = ((pc - mean) / std).astype(np.float32)
        require(np.allclose(standardized, np.load(MAIN / 'features/pca.npy'), atol=1e-5, rtol=1e-5), 'PCA differs from verified workflow')
        np.save(paths_for(stage)[0], standardized)
        np.savez(paths_for(stage)[1], genotype_means=means, pc_mean=mean, pc_std=std, eigenvalues=values, sample_eigenvectors=vectors)
    elif stage == 'ibs':
        dosage = feature_dosages()
        visible = (dosage >= 0).astype(np.float32)
        jointly = visible @ visible.T
        require(np.all(jointly > 0), 'No jointly observed markers')
        same = np.zeros_like(jointly)
        for genotype in (0, 1, 2):
            indicator = (dosage == genotype).astype(np.float32)
            same += indicator @ indicator.T
        dist = np.clip(1.0 - same / jointly, 0, 1)
        require(np.array_equal(dist, np.load(MAIN / 'features/ibs.npy')), 'IBS distance differs from verified workflow')
        np.save(paths_for(stage)[0], dist)
    elif stage == 'graph':
        dist = np.load(FEATURES / 'ibs.npy')
        np.fill_diagonal(dist, np.inf)
        neighbors = np.argsort(dist, axis=1, kind='stable')[:, :c['neighbors']]
        edge = np.stack([np.repeat(np.arange(len(dist)), c['neighbors']), neighbors.reshape(-1)])
        require(np.array_equal(edge, np.load(MAIN / 'features/edge_index.npy')), 'Graph differs from verified workflow')
        np.save(paths_for(stage)[0], edge)
    elif stage == 'train':
        b.train(201)
        current = read(ROOT / 'models/201/report.json')
        prior = read(MAIN / 'models/201/report.json')
        require(current['best_epoch'] == prior['best_epoch'] and np.isclose(current['best_validation_mse'], prior['best_validation_mse'], rtol=1e-4), 'Model checkpoint differs from original training')
        require(np.allclose(np.load(ROOT / 'models/201/embedding.npy'), np.load(MAIN / 'models/201/embedding.npy'), atol=1e-4, rtol=1e-4), 'Model embedding differs from original training')
    elif stage.startswith('select:'):
        select(b, stage.split(':')[1], refs, targets)
    elif stage.startswith('job:'):
        _, method, target = stage.split(':')
        job = next(j for j in read(ROOT / 'sample_lists' / (method + '.json')) if j['target'] == target)
        # score_one consumes exact previously verified allele keys. These links
        # are created by the controller and refer to the original validation set.
        codes = np.load(MAIN / 'inputs/evaluation_codes.npy', mmap_mode='r')
        alleles = np.load(MAIN / 'inputs/evaluation_alleles.npy', mmap_mode='r')
        score = b.score_one

        def timed_score(*args):
            started = time.monotonic()
            result = score(*args)
            save(args[2] / 'evaluation_timing.json', {'elapsed_seconds': time.monotonic() - started})
            return result

        b.score_one = timed_score
        out = b.run_job(job, FILES / 'full_reference.vcf.gz', codes, alleles)
        require(out['target'] == target and out['finite_evaluation_dosages'] >= c['minimum_eval_sites_per_target'], 'Imputation or scoring validation failed')
        verified = np.load(MAIN / 'jobs' / job['id'] / 'evaluation_ds.npy', mmap_mode='r')
        observed = np.load(paths_for(stage)[2], mmap_mode='r')
        require(np.array_equal(observed, verified, equal_nan=True), 'Benchmark dosages differ from verified main result')
    else:
        require(stage == 'summary', f'Unknown stage {stage}')
        report()


def select(b, method, refs, targets):
    samples = b.names(FILES / 'all_samples.txt')
    refs_index = np.array([samples.index(x) for x in refs])
    target_index = np.array([samples.index(x) for x in TARGETS])
    prior = {job['id']: job for job in read(MAIN / 'selections.json') if job['config'] == method}
    name = method.split('_')[0]
    if name in ('PCA', 'GRL'):
        embedding = np.load(FEATURES / 'pca.npy' if name == 'PCA' else ROOT / 'models/201/embedding.npy')
        scores = -b.cosine_scores(embedding, target_index, refs_index)
    elif name == 'IBS':
        scores = np.load(FEATURES / 'ibs.npy')[np.ix_(target_index, refs_index)]
    jobs = []
    for i, target in enumerate(TARGETS):
        old = prior[f'{method}/{target}']
        if name == 'Full':
            panel = refs
        elif name == 'Random':
            seed = b.child_seed(101, target, 200)
            panel = [samples[j] for j in np.random.RandomState(seed).choice(refs_index, size=200, replace=False)]
        else:
            panel = [samples[j] for j in refs_index[np.lexsort((refs_index, scores[i]))[:200]]]
        require(panel == old['reference_names'] and len(set(panel)) == old['size'] and
                set(panel).isdisjoint(targets), f'Panel differs for {old["id"]}')
        jobs.append(dict(old, reference_names=panel))
    save(ROOT / 'sample_lists' / (method + '.json'), jobs)


def plan():
    return [
        'chip', 'full_reference', 'feature_dosage', 'ld', 'pca', 'ibs', 'graph', 'train',
        *(f'target:{target}' for target in TARGETS),
        *(f'select:{method}' for method in METHODS),
        *(f'job:{method}:{target}' for target in TARGETS for method in METHODS), 'summary',
    ]


def receipt_path(stage):
    return MEASURE / (stage.replace(':', '__') + '.json')


def verified_receipt(stage):
    path = receipt_path(stage)
    if not path.exists():
        return None
    receipt = read(path)
    require(receipt['run_id'] == sha(ROOT / 'frozen.json') and receipt['pass'] and receipt['stage'] == stage,
            f'Incompatible receipt for {stage}')
    require([item['file'] for item in receipt['outputs']] == [str(p.relative_to(ROOT)) for p in paths_for(stage)],
            f'Incorrect output list for {stage}')
    for item in receipt['outputs']:
        require(stamp(ROOT / item['file']) == item['stamp'], f'Validated output altered in {stage}: {item["file"]}')
    return receipt


def status(state, **fields):
    save(ROOT / 'status.json', {'state': state, 'time': time.strftime('%Y-%m-%d %H:%M:%S %z'), **fields})


def cpu_ticks():
    with Path('/proc/stat').open() as f:
        counts = [int(value) for value in f.readline().split()[1:9]]
    return sum(counts), counts[3] + counts[4]


def host_snapshot(previous_cpu):
    current_cpu = cpu_ticks()
    total_delta = current_cpu[0] - previous_cpu[0]
    idle_delta = current_cpu[1] - previous_cpu[1]
    require(total_delta > 0, 'No host CPU activity counters available')
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith(('MemAvailable:', 'MemTotal:')):
            name, value = line.split(':', 1)
            memory[name] = int(value.split()[0]) / 2**20
    sample = {'host_cpu_pct': 100 * (1 - idle_delta / total_delta),
              'host_memory_pct': 100 * (1 - memory['MemAvailable'] / memory['MemTotal']),
              'available_memory_gib': memory['MemAvailable'], 'total_memory_gib': memory['MemTotal'],
              'free_disk_gib': shutil.disk_usage(ROOT).free / 2**30}
    return sample, current_cpu


def wait_resources(stage):
    while True:
        previous = cpu_ticks()
        time.sleep(2)
        sample, _ = host_snapshot(previous)
        require(sample['free_disk_gib'] >= 170, f'Disk safety stop before {stage}')
        projected_cpu = sample['host_cpu_pct'] + 100 * BENCHMARK_CPUS / os.sysconf('SC_NPROCESSORS_ONLN')
        projected_memory = sample['host_memory_pct'] + 100 * RAM_BUDGET_GIB / sample['total_memory_gib']
        if (projected_cpu <= 100 * HOST_LIMIT and projected_memory <= 100 * HOST_LIMIT
                and sample['available_memory_gib'] >= 100 and os.getloadavg()[0] <= 65):
            return dict(sample, projected_cpu_pct=projected_cpu, projected_memory_pct=projected_memory)
        status('WAITING_RESOURCES', stage=stage, **sample)
        time.sleep(30)


def stop_stage(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def measure(stage):
    ambient = wait_resources(stage)
    # An unchecked stage may have output left over after a reboot. Files here
    # belong only to this benchmark. Never remove an existing validated output.
    for path in paths_for(stage):
        if path.exists():
            path.unlink()
    if stage.startswith('job:'):
        folder = paths_for(stage)[0].parent
        for f in ('imputed.partial.vcf.gz', 'imputed.partial.vcf.gz.csi', 'imputed.partial.log'):
            (folder / f).unlink(missing_ok=True)
        job_key = stage.removeprefix('job:').replace(':', '__')
        temporary = ROOT / 'tmp/references' / (job_key + '.vcf.gz')
        for f in (temporary, Path(str(temporary) + '.csi')):
            f.unlink(missing_ok=True)
    elif stage.startswith('target:'):
        (ROOT / 'tmp' / (stage.split(':')[1] + '.raw.vcf.gz')).unlink(missing_ok=True)
    before = footprint()
    peak_bytes, peak_rss = before, 0
    key = stage.replace(':', '__')
    cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    previous_cpu = cpu_ticks()
    high_cpu_samples = 0
    peak_host_cpu = ambient['host_cpu_pct']
    peak_host_memory = ambient['host_memory_pct']
    with (ROOT / 'logs' / (key + '.log')).open('ab') as log:
        status('RUNNING', stage=stage, **ambient)
        # Let the stage inherit the runner's flock. If the runner is killed, the
        # stage keeps the lock until it exits, so another runner cannot overlap.
        lock_fd = int(os.environ['BENCHMARK_LOCK_FD'])
        with subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--stage', stage],
                              stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,), start_new_session=True) as proc:
            while proc.poll() is None:
                peak_rss = max(peak_rss, proc_rss_kib(proc.pid))
                peak_bytes = max(peak_bytes, footprint())
                time.sleep(0.5)
                sample, previous_cpu = host_snapshot(previous_cpu)
                peak_host_cpu = max(peak_host_cpu, sample['host_cpu_pct'])
                peak_host_memory = max(peak_host_memory, sample['host_memory_pct'])
                high_cpu_samples = high_cpu_samples + 1 if sample['host_cpu_pct'] >= 100 * HOST_LIMIT else 0
                fatal = (peak_rss > RAM_BUDGET_GIB * 2**20 or peak_bytes > DISK_BUDGET_GIB * 2**30
                         or sample['free_disk_gib'] < 170)
                if fatal or high_cpu_samples >= 2 or sample['host_memory_pct'] >= 100 * HOST_LIMIT:
                    stop_stage(proc)
                    if fatal:
                        raise RuntimeError(f'Benchmark resource budget exceeded in {stage}')
                    status('WAITING_RESOURCES', stage=stage, interrupted_for_host_limit=True, **sample)
                    time.sleep(30)
                    return  # No receipt. Retry this stage when resources are free.
            code = proc.returncode
    elapsed = time.monotonic() - started
    cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    require(code == 0, f'{stage} exited with {code}; see logs/{key}.log')
    files = paths_for(stage)
    require(all(p.is_file() and p.stat().st_size > 0 for p in files), f'{stage} has missing or empty artifacts')
    for path in files:
        with path.open('rb') as f:
            os.fsync(f.fileno())
    for parent in {p.parent for p in files}:
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    after = footprint()
    stats = {'run_id': sha(ROOT / 'frozen.json'), 'pass': True, 'stage': stage, 'wall_seconds': elapsed,
             'user_cpu_seconds': cpu_after.ru_utime - cpu_before.ru_utime,
             'system_cpu_seconds': cpu_after.ru_stime - cpu_before.ru_stime,
             'sampled_process_tree_rss_kib': peak_rss, 'allocated_bytes_before': before,
             'allocated_bytes_after': after, 'sampled_peak_allocated_bytes': max(before, peak_bytes, after),
             'ambient_at_start': ambient, 'sampled_peak_host_cpu_pct': peak_host_cpu,
             'sampled_peak_host_memory_pct': peak_host_memory,
             'outputs': [{'file': str(path.relative_to(ROOT)), 'stamp': stamp(path)} for path in files]}
    require(elapsed > 0 and peak_rss > 0, f'Missing measurements for {stage}')
    save(receipt_path(stage), stats)


def gnu_elapsed(path):
    for line in path.read_text().splitlines():
        if 'Elapsed (wall clock)' in line:
            parts = line.split('):', 1)[1].strip().split(':')
            return sum(float(p) * 60**i for i, p in enumerate(reversed(parts)))
    raise RuntimeError(f'No GNU time elapsed in {path}')


def report():
    records = {stage: verified_receipt(stage) for stage in plan() if stage != 'summary'}
    require(all(records.values()), 'An upstream receipt is missing')
    stages = []
    for stage, rec in records.items():
        row = {key: rec[key] for key in ('stage', 'wall_seconds', 'user_cpu_seconds', 'system_cpu_seconds',
                                         'sampled_process_tree_rss_kib', 'sampled_peak_allocated_bytes')}
        row['net_new_allocated_bytes'] = rec['allocated_bytes_after'] - rec['allocated_bytes_before']
        stages.append(row)
    table(RESULTS / 'stages.csv', stages)
    accuracy_rows = {row['configuration']: row for row in read(MAIN / 'results/run_summary.json')}
    accuracy = {method: accuracy_rows[method] for method in METHODS}
    methods = []
    for method, extra in METHODS.items():
        preparation = ['chip', 'full_reference', *extra]
        jobs = [f'job:{method}:{target}' for target in TARGETS]
        batch = [*(f'target:{t}' for t in TARGETS), f'select:{method}', *jobs]
        selected = preparation + batch
        start_seconds = sum(records[k]['wall_seconds'] for k in preparation)
        batch_seconds = sum(records[k]['wall_seconds'] for k in batch)
        validation_seconds = sum(read(paths_for(job)[-1])['elapsed_seconds'] for job in jobs)
        panel, beagle = 0.0, 0.0
        for target in TARGETS:
            if method != 'Full_all':
                for label in ('reference', 'reference_index'):
                    panel += gnu_elapsed(ROOT / 'logs' / label / method / (target + '.resources.txt'))
            beagle += read(ROOT / 'jobs' / method / target / 'result.json')['beagle_seconds']
        attributed = peak = 0
        for key in selected:
            rec = records[key]
            peak = max(peak, attributed + rec['sampled_peak_allocated_bytes'] - rec['allocated_bytes_before'])
            attributed += rec['allocated_bytes_after'] - rec['allocated_bytes_before']
        methods.append({'method': method, 'benchmark_targets': len(TARGETS),
                        'preparation_seconds': start_seconds, 'batch_seconds_including_dosage_validation': batch_seconds,
                        'end_to_end_seconds_including_dosage_validation': start_seconds + batch_seconds,
                        'end_to_end_seconds_excluding_timed_dosage_extraction': start_seconds + batch_seconds - validation_seconds,
                        'beagle_seconds': beagle, 'personalized_panel_build_and_index_seconds': panel,
                        'dosage_extraction_and_validation_seconds': validation_seconds,
                        'max_sampled_tree_rss_kib': max(records[k]['sampled_process_tree_rss_kib'] for k in selected),
                        'attributed_retained_bytes': attributed, 'attributed_sampled_peak_bytes': peak,
                        'accuracy_targets': 48, 'prior_hybrid_per_snp_mean_r2': accuracy[method]['per_snp_mean_r2']})
    require(all(r['preparation_seconds'] > 0 and r['batch_seconds_including_dosage_validation'] >= r['beagle_seconds'] > 0 for r in methods), 'Invalid cost totals')
    table(RESULTS / 'methods.csv', methods)
    save(RESULTS / 'accuracy_context.json', {'source': str(MAIN / 'results/run_summary.json'), 'cohort_targets': 48,
         'benchmark_targets': TARGETS, 'fixed_configuration_accuracy': accuracy,
         'note': 'Accuracy comes from the completed 48-target Hybrid study; controlled timing covers the two prespecified targets.'})
    save(RESULTS / 'validation.json', {'pass': True, 'verified_stages': len(records), 'methods': len(methods),
         'benchmark_targets': TARGETS, 'total_benchmark_sampled_peak_allocated_bytes': max(r['sampled_peak_allocated_bytes'] for r in records.values()),
         'method_elapsed_note': 'Sum of measured serial stages required by this implementation, excluding recovery downtime and resource admission waits outside stages.',
         'preparation_reuse': 'Applicable to this fixed cohort and prepared inputs; new target batches may require rebuilding features.',
         'memory_note': 'Sampled sum of RSS for each stage and its subprocesses; shared pages may count more than once and brief peaks may be missed.',
         'disk_note': 'New allocated bytes only, sampled about every 0.5 seconds. Per-method peak is attributed from its required stages, not an independently observed whole-directory peak.',
         'load_note': 'Same shared host, fixed settings, one worker capped at eight logical CPUs. Background workloads could coexist under the host resource limits.'})


def controller():
    allowed = sorted(os.sched_getaffinity(0))
    require(len(allowed) >= BENCHMARK_CPUS, 'Fewer than eight CPUs available to benchmark')
    os.sched_setaffinity(0, allowed[:BENCHMARK_CPUS])
    frozen, _ = inventory()
    path = ROOT / 'frozen.json'
    if path.exists():
        require(read(path) == frozen, 'Original inputs, implementation or tool versions changed')
    else:
        save(path, frozen)
    for name in ('evaluation.bed',):
        link = FILES / name
        source = MAIN / 'inputs' / name
        if not link.is_symlink() and not link.exists():
            link.symlink_to(source)
        require(link.is_symlink() and link.resolve() == source, f'Unexpected evaluation path {link}')
    for stage in plan():
        while verified_receipt(stage) is None:
            measure(stage)
    status('COMPLETE', validated_stages=len(plan()), results=str(RESULTS))




def _configure(settings=None):
    global ROOT, MAIN, FORMAL, IDENTITY, FILES, FEATURES, RESULTS, MEASURE
    # The measured workers execute this file directly, so make the package root
    # available without relying on a particular working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from grlref.load_analysis_settings import load_settings, path_for
    if settings is None:
        settings = load_settings(os.environ['GRLREF_SETTINGS'])
    ROOT = path_for(settings, settings['output'])
    MAIN = path_for(settings, settings['source_runs']['replicate_run'])
    FORMAL = path_for(settings, settings['source_runs']['low_density_run'])
    IDENTITY = path_for(settings, settings['source_runs']['restricted_run'])
    FILES, FEATURES, RESULTS, MEASURE = (ROOT / n for n in ('inputs', 'features', 'results', 'measurements'))
    for name in ('inputs', 'features', 'results', 'measurements', 'logs', 'models', 'tmp', 'jobs'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)

def run(settings):
    from grlref.load_analysis_settings import new_output
    new_output(settings)
    _configure(settings)
    controller()

if __name__ == '__main__':
    _configure()
    if sys.argv[1:2] == ['--stage']:
        require(len(sys.argv) == 3 and sys.argv[2] in plan(), 'Invalid stage')
        stage_work(sys.argv[2], read(MAIN / 'config.json'))
    else:
        try:
            controller()
        except Exception as exc:
            status('FAILED', error=str(exc))
            raise
