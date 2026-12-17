from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True


class InputOutputPaths(ast.NodeTransformer):
    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ['P', 'OUT'] and '__file__' in ast.unparse(node.value):
                node.value = ast.parse('Path(os.environ["HOCA_ANALYSIS_OUTPUT"]).resolve()', mode='eval').body
        if 'JAX_COMPILATION_CACHE_DIR' in ast.unparse(node.targets):
            node.value = ast.parse('str(Path(os.environ["HOCA_ANALYSIS_OUTPUT"]) / "runtime_cache/jax")', mode='eval').body
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        function = node.func
        if isinstance(function, ast.Attribute):
            if function.attr in ['read_text', 'read_bytes', 'stat', 'exists', 'is_file', 'is_dir', 'glob', 'rglob', 'iterdir']:
                function.value = ast.Call(func=ast.Name(id='input_path', ctx=ast.Load()), args=[function.value], keywords=[])
            if function.attr == 'open' and isinstance(function.value, ast.Name) and function.value.id == 'pymupdf' and node.args:
                node.args[0] = ast.Call(func=ast.Name(id='input_path', ctx=ast.Load()), args=[node.args[0]], keywords=[])
            elif function.attr == 'open' and not (isinstance(function.value, ast.Name) and function.value.id == 'pymupdf'):
                mode = ast.unparse(node.args[0]) if node.args else "'r'"
                if not any(value in mode for value in ["'w", '"w', "'a", '"a', '+']):
                    function.value = ast.Call(func=ast.Name(id='input_path', ctx=ast.Load()), args=[function.value], keywords=[])
            owner = function.value.id if isinstance(function.value, ast.Name) else ''
            if (owner in ['pd', 'np', 'h5py'] and function.attr in ['read_csv', 'read_excel', 'load', 'File']) and node.args:
                mode = ast.unparse(node.args[1]) if len(node.args) > 1 else "'r'"
                if not (function.attr == 'File' and any(value in mode for value in ["'w", '"w', "'a", '"a', '+'])):
                    node.args[0] = ast.Call(func=ast.Name(id='input_path', ctx=ast.Load()), args=[node.args[0]], keywords=[])
        if isinstance(function, ast.Name) and function.id == 'TTFont' and node.args:
            node.args[0] = ast.Call(func=ast.Name(id='input_path', ctx=ast.Load()), args=[node.args[0]], keywords=[])
        for keyword in node.keywords:
            if keyword.arg in ['fname', 'fontfile', 'filename']:
                resolved = ast.Call(func=ast.Name(id='input_path', ctx=ast.Load()), args=[keyword.value], keywords=[])
                keyword.value = ast.Call(func=ast.Name(id='str', ctx=ast.Load()), args=[resolved], keywords=[])
        return node


parser = argparse.ArgumentParser()
parser.add_argument('--script', required=True)
parser.add_argument('--input', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
script = Path(args.script).resolve()
input_directory = Path(args.input).resolve()
output_directory = Path(args.output).resolve()
code_directory = Path(__file__).resolve().parent
assert script.parent == code_directory
assert output_directory != input_directory and not output_directory.is_relative_to(input_directory)
manifest = json.loads((code_directory / 'backend_manifest.json').read_text())
registration = next(row for row in manifest if row['packaged_name'] == script.name)
source = script.read_bytes()
assert hashlib.sha256(source).hexdigest() == registration['packaged_sha256']
for name in ['figures', 'tables', 'receipts', 'metrics', 'arrays', 'runtime_cache']:
    (output_directory / name).mkdir(parents=True, exist_ok=True)
os.environ['HOCA_ANALYSIS_INPUT'] = str(input_directory)
os.environ['HOCA_ANALYSIS_OUTPUT'] = str(output_directory)
os.environ['MPLCONFIGDIR'] = str(output_directory / 'runtime_cache/matplotlib')
os.environ['NUMBA_CACHE_DIR'] = str(output_directory / 'runtime_cache/numba')
sys.path.insert(0, str(code_directory))
sys.path.insert(0, str(code_directory.parent))
import cohort_io
from cohort_io import input_path
cohort_io.register_backend_directory(output_directory, input_directory)
cohort_io.register_packaged_code(output_directory, code_directory)
tree = InputOutputPaths().visit(ast.parse(source.decode()))
ast.fix_missing_locations(tree)
namespace = {'__name__': '__main__', '__file__': str(script), 'input_path': input_path, 'os': os}
exec(compile(tree, str(script), 'exec'), namespace)
(output_directory / 'receipts/backend_path_binding.json').write_text(json.dumps({
    'registered_source_sha256': registration['registered_source_sha256'],
    'packaged_code_sha256': registration['packaged_sha256'],
    'path_adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'adaptation': registration['adaptation'],
    'input_and_output_directories_separate': True,
    'scientific_parameters_changed': False,
}, indent=2) + '\n')
