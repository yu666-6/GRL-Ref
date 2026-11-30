"""Command-line entry point for the GRL-Ref workflow."""
from __future__ import annotations
import argparse
import importlib
import os
from pathlib import Path

TASKS = {
    'prepare': 'prepare_array_inputs',
    'main': 'compare_reference_methods',
    'repeat': 'repeat_reference_selection',
    'restrict': 'compare_restricted_candidates',
    'sensitivity': 'sweep_graph_parameters',
    'cost': 'measure_computational_cost',
    'composition': 'summarize_panel_categories',
    'exploratory': 'analyze_exploratory_pairs',
}

def main():
    parser = argparse.ArgumentParser(description='GRL-Ref reference-panel selection and analysis.')
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('--config', type=Path, required=True, help='JSON configuration; paths resolve relative to this file.')
    args = parser.parse_args()
    from grlref.load_analysis_settings import load_settings
    settings = load_settings(args.config)
    os.environ['GRLREF_SETTINGS'] = str(args.config.resolve())
    module = importlib.import_module('grlref.' + TASKS[args.task])
    module.run(settings)

if __name__ == '__main__':
    main()
