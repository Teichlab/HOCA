from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import scib_metrics.utils._diffusion_nn as diffusion_module

@contextmanager
def kbet_diffusion_seed100(audit_path):
    original_neighbors = diffusion_module.nearest_neighbors.pynndescent
    original_eigsh = diffusion_module.scipy.sparse.linalg.eigsh
    calls = []

    def diffusion_neighbors_seed100(X, n_neighbors, random_state=100, n_jobs=1):
        assert random_state == 100
        calls.append({'function': 'pynndescent', 'shape': list(X.shape), 'n_neighbors': int(n_neighbors), 'random_state': 100, 'n_jobs': int(n_jobs)})
        return original_neighbors(X, n_neighbors=n_neighbors, random_state=100, n_jobs=n_jobs)

    def diffusion_eigsh_seed100(A, k=6, which='LM', ncv=None, **kwargs):
        assert 'rng' not in kwargs
        calls.append({'function': 'eigsh', 'shape': list(A.shape), 'k': int(k), 'which': which, 'ncv': ncv, 'rng': 100})
        return original_eigsh(A, k=k, which=which, ncv=ncv, rng=100, **kwargs)

    try:
        with patch.object(diffusion_module.nearest_neighbors, 'pynndescent', diffusion_neighbors_seed100):
            with patch.object(diffusion_module.scipy.sparse.linalg, 'eigsh', diffusion_eigsh_seed100):
                yield calls
    finally:
        Path(audit_path).write_text(json.dumps({'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'calls': calls, 'all_internal_seeds_100': all(item.get('random_state', item.get('rng')) == 100 for item in calls), 'official_namespace_restored': diffusion_module.nearest_neighbors.pynndescent is original_neighbors and diffusion_module.scipy.sparse.linalg.eigsh is original_eigsh}, indent=2)+'\n')
