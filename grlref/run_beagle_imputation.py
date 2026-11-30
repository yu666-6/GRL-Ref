"""Generate each target's reference VCF and impute its observed array genotypes."""
from __future__ import annotations
import subprocess
from pathlib import Path
from .load_analysis_settings import path_for, tool, run_command, write_names
from .read_variant_dosages import sample_names

def impute_panel(settings, visible_vcf, target, references, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    source = path_for(settings, settings['inputs']['resource_vcf'])
    ref_names = folder / 'reference_names.txt'
    write_names(ref_names, references)
    reference = folder / 'reference.vcf.gz'
    target_vcf = folder / 'observed.vcf.gz'
    run_command([tool(settings, 'bcftools'), 'view', '-S', ref_names, '-Oz', '-o', reference, source])
    actual = sample_names(settings, reference)
    if len(actual) != len(references) or set(actual) != set(references) or target in actual:
        raise ValueError('Reference VCF sample identities differ from the selected panel.')
    # bcftools may keep source order rather than requested ranking order. Record
    # both orders: Beagle uses the VCF's actual sample order, not ranking position.
    write_names(folder / 'reference_vcf_order.txt', actual)
    run_command([tool(settings, 'bcftools'), 'index', '-f', reference])
    raw_target = folder / 'phased_array.vcf.gz'
    run_command([tool(settings, 'bcftools'), 'view', '-s', target, '-Oz', '-o', raw_target, visible_vcf])
    run_command([tool(settings, 'bcftools'), '+setGT', raw_target, '-Oz', '-o', target_vcf, '--', '-t', 'a', '-n', 'u'])
    run_command([tool(settings, 'bcftools'), 'index', '-f', target_vcf])
    beagle = settings.get('beagle', {})
    prefix = folder / 'imputed'
    args = [tool(settings, 'java'), '-Xmx' + str(beagle.get('heap_gib', 32)) + 'g', '-jar',
            str(path_for(settings, settings['tools']['beagle_jar'])), 'gt=' + str(target_vcf),
            'ref=' + str(reference), 'out=' + str(prefix), 'ne=' + str(beagle.get('ne', 150)),
            'seed=' + str(beagle.get('seed', 42)), 'nthreads=' + str(beagle.get('threads', 4))]
    if beagle.get('genetic_map'):
        args.append('map=' + str(path_for(settings, beagle['genetic_map'])))
    run_command(args)
    result = folder / 'imputed.vcf.gz'
    if not result.is_file() or sample_names(settings, result) != [target]:
        raise ValueError('Imputed output missing or has unexpected target identity.')
    run_command([tool(settings, 'bcftools'), 'index', '-f', result])
    return result

def run_panels(settings, prepared, panels, folder):
    """Serial execution keeps execution order explicit and avoids hidden workers."""
    return {target: impute_panel(settings, prepared['visible'], target, refs, Path(folder) / target)
            for target, refs in panels.items()}
