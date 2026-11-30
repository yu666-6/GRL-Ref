"""Configuration, file handling and explicit external-tool invocation."""
from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path

def load_settings(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig') as handle:
        settings = json.load(handle)
    settings['_base'] = str(path.parent)
    settings['_settings_file'] = str(path)
    return settings

def path_for(settings, value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (Path(settings['_base']) / p).resolve()

def read_names(path):
    names = [line.strip() for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate sample identifiers: ' + str(path))
    return names

def write_names(path, names):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(names) + '\n', encoding='utf-8')

def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def run_command(argv):
    subprocess.run([str(x) for x in argv], check=True)

def query_text(argv):
    return subprocess.check_output([str(x) for x in argv], text=True)

def new_output(settings):
    root = path_for(settings, settings['output'])
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Use a new empty output directory: ' + str(root))
    root.mkdir(parents=True, exist_ok=True)
    return root

def tool(settings, name):
    value = settings['tools'][name]
    return str(path_for(settings, value)) if '/' in value or '\\' in value else value

def dataset_lists(settings, spec, all_names):
    targets = read_names(path_for(settings, spec['targets']))
    references = read_names(path_for(settings, spec['references']))
    known = set(all_names)
    if not targets or not references or set(targets) & set(references):
        raise ValueError('Targets and candidate references must be nonempty and disjoint.')
    if not set(targets + references) <= known:
        raise ValueError('Dataset contains identifiers absent from the source sample registry.')
    for field, actual in [('expected_targets', len(targets)), ('expected_references', len(references))]:
        if spec.get(field) is not None and spec[field] != actual:
            raise ValueError('Dataset count mismatch: ' + field)
    return targets, references
