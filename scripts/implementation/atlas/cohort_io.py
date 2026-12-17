from pathlib import Path
import copy
import json
import os
import subprocess
import sys

import pandas as pd

output_root = None
_source_directories = {}
_table_cache = {}
_native_cache = {}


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
        assert not any(destination.iterdir()), 'Output directory is non-empty and missing source_identity.json.'
        receipt.write_text(json.dumps(contract, indent=2))
    _source_directories[destination] = source_directory
    for name in [
        'figures', 'tables', 'receipts', 'logs', 'analysis',
        'data', 'arrays', 'representations', 'metrics', 'runtime_cache',
    ]:
        (destination / name).mkdir(parents=True, exist_ok=True)
    return destination


def input_path(path):
    path = Path(os.path.expandvars(str(path)))
    if path.suffix.lower() in ['.ttf', '.otf'] and not path.exists():
        from hoca_current_io import font_file
        return font_file(path.name)
    if path.exists():
        return path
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


def read_table(kind, path, *args, **kwargs):
    path = input_path(path)
    status = path.stat()
    identity = (
        kind, str(path.resolve()), status.st_size, status.st_mtime_ns,
        repr(args), repr(sorted(kwargs.items())),
    )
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


def run_analysis_script(script, input_directory, output_directory):
    command = [
        sys.executable,
        str(script),
        '--input',
        str(input_directory),
        '--output',
        str(output_directory),
    ]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    if completed.stdout:
        print(completed.stdout, end='')
    return completed
