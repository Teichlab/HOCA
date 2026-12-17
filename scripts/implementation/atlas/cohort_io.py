from pathlib import Path
import os
import copy
import json
import ast
import runpy
import sys
import subprocess

import pandas as pd

output_root = None
_source_directories = {}
_table_cache = {}
_native_cache = {}
_packaged_code_inputs = {}


def results_directory(source_directory, panel, analysis_sha256):
    source_directory = Path(source_directory).expanduser().resolve()
    destination = Path(output_root) / panel
    assert destination != source_directory
    destination.mkdir(parents=True, exist_ok=True)
    contract = {'source_directory': str(source_directory), 'analysis_sha256': analysis_sha256}
    receipt = destination / 'source_identity.json'
    if receipt.exists():
        assert json.loads(receipt.read_text()) == contract, 'Use a separate output for a different input or analysis.'
    else:
        assert not any(destination.iterdir()), 'The output directory has no matching input contract.'
        receipt.write_text(json.dumps(contract, indent=2))
    _source_directories[destination] = source_directory
    register_packaged_code(destination, Path(__file__).parent / 'code', panel)
    for name in ['figures', 'tables', 'receipts', 'logs', 'analysis', 'data', 'arrays', 'representations', 'metrics', 'runtime_cache']:
        (destination / name).mkdir(parents=True, exist_ok=True)
    return destination


def input_path(path):
    path = Path(os.path.expandvars(str(path)))
    if path.suffix.lower() in [".ttf", ".otf"] and not path.exists():
        from hoca_current_io import font_file
        return font_file(path.name)
    if path.exists():
        return path
    if path in _packaged_code_inputs:
        return _packaged_code_inputs[path]
    for destination, source in _source_directories.items():
        if path.is_relative_to(destination):
            return source / path.relative_to(destination)
    return path


def source_directory(destination):
    return _source_directories[Path(destination)]


def register_backend_directory(destination, source):
    destination = Path(destination).resolve()
    source = Path(source).resolve()
    assert destination != source and not destination.is_relative_to(source)
    _source_directories[destination] = source


def register_packaged_code(destination, code_directory, panel=None):
    manifest_path = Path(code_directory) / 'backend_manifest.json'
    if not manifest_path.is_file():
        return
    for entry in json.loads(manifest_path.read_text()):
        if panel is None or entry['panel'] == panel:
            _packaged_code_inputs[Path(destination) / entry['registered_relative_path']] = Path(code_directory) / entry['packaged_name']


def read_table(kind, path, *args, **kwargs):
    path = input_path(path)
    status = path.stat()
    identity = (kind, str(path.resolve()), status.st_size, status.st_mtime_ns,
                repr(args), repr(sorted(kwargs.items())))
    if identity not in _table_cache:
        reader = pd.read_csv if kind == 'csv' else pd.read_excel
        _table_cache[identity] = reader(path, *args, **kwargs)
    return _table_cache[identity].copy(deep=True)


def native_values(node):
    from anndata.io import read_elem
    source = Path(node.file.filename)
    status = source.stat()
    identity = (str(source.resolve()), status.st_size, status.st_mtime_ns, node.name)
    if identity not in _native_cache:
        _native_cache[identity] = read_elem(node)
    return copy.deepcopy(_native_cache[identity])


def run_backend(command, **kwargs):
    paths = [Path(value) for value in command if str(value).endswith(('.py', '.R'))]
    for path in paths:
        source = input_path(path)
        text = source.read_text()
        assignments = [node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Assign)] if source.suffix == '.py' else []
        output_values = [ast.unparse(node.value) for node in assignments
                         if any(isinstance(target, ast.Name) and target.id in ['P', 'out', 'OUT', 'output']
                                for target in node.targets)]
        if not output_values or any('HOCA_OUTPUT' not in value and 'HOCA_ANALYSIS_OUTPUT' not in value for value in output_values):
            raise RuntimeError('The external program needs an explicit result-directory binding before execution.')
    resolved = [str(input_path(value)) if str(value).endswith(('.py', '.R')) else value for value in command]
    return subprocess.run(resolved, **kwargs)


def run_python_backend(path, **kwargs):
    source = input_path(path)
    assignments = [node for node in ast.walk(ast.parse(source.read_text())) if isinstance(node, ast.Assign)]
    output_values = [ast.unparse(node.value) for node in assignments
                     if any(isinstance(target, ast.Name) and target.id in ['P', 'out', 'OUT', 'output']
                            for target in node.targets)]
    if not output_values or any('HOCA_OUTPUT' not in value and 'HOCA_ANALYSIS_OUTPUT' not in value for value in output_values):
        raise RuntimeError('The Python backend needs an explicit result-directory binding before execution.')
    return runpy.run_path(str(source), **kwargs)


def run_analysis_script(script, input_directory, output_directory):
    command = [sys.executable, str(Path(__file__).parent / 'code/execute_backend.py'),
               '--script', str(script), '--input', str(input_directory), '--output', str(output_directory)]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    if completed.stdout:
        print(completed.stdout, end='')
    return completed
