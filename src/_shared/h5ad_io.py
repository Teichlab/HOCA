"""Read obs columns, var names and CSR rows straight out of an h5ad, and normalize counts.

The NMF screens hold the whole fibroblast count matrix in memory, so they read the
pieces they need out of the file rather than loading an AnnData.
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def decode_values(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "O"}:
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])
    return arr


def read_obs_col(obs_group: h5py.Group, col: str) -> np.ndarray:
    obj = obs_group[col]
    if isinstance(obj, h5py.Group) and {"codes", "categories"}.issubset(obj.keys()):
        codes = np.asarray(obj["codes"])
        cats = decode_values(obj["categories"])
        return np.array(["nan" if code < 0 else str(cats[int(code)]) for code in codes], dtype=object)
    if isinstance(obj, h5py.Dataset):
        return decode_values(obj)
    raise TypeError(f"Unsupported obs column encoding for {col}: {type(obj)}")


def read_var_names(h5: h5py.File) -> np.ndarray:
    return decode_values(h5["var"]["_index"])


def read_csr_rows(group: h5py.Group, rows: np.ndarray) -> sparse.csr_matrix:
    rows = np.asarray(rows, dtype=np.int64)
    shape = tuple(int(x) for x in group.attrs["shape"])
    n_vars = shape[1]
    full_indptr = np.asarray(group["indptr"], dtype=np.int64)

    data_parts = []
    index_parts = []
    new_indptr = np.zeros(rows.size + 1, dtype=np.int64)
    offset = 0
    pos = 0

    if rows.size == 0:
        return sparse.csr_matrix((0, n_vars), dtype=np.float32)

    breaks = np.where(np.diff(rows) != 1)[0] + 1
    runs = np.split(rows, breaks)
    for run in runs:
        start_row = int(run[0])
        end_row = int(run[-1])
        start = int(full_indptr[start_row])
        end = int(full_indptr[end_row + 1])
        data_chunk = np.asarray(group["data"][start:end], dtype=np.float32)
        index_chunk = np.asarray(group["indices"][start:end], dtype=np.int32)
        local_ptr = full_indptr[start_row : end_row + 2] - start

        data_parts.append(data_chunk)
        index_parts.append(index_chunk)
        new_indptr[pos + 1 : pos + 1 + run.size] = offset + local_ptr[1:]

        offset += data_chunk.size
        pos += run.size

    data = np.concatenate(data_parts) if data_parts else np.array([], dtype=np.float32)
    indices = np.concatenate(index_parts) if index_parts else np.array([], dtype=np.int32)
    return sparse.csr_matrix((data, indices, new_indptr), shape=(rows.size, n_vars), dtype=np.float32)


def normalize_counts(counts: sparse.csr_matrix) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
    totals[totals <= 0] = 1.0
    norm = counts.multiply((1.0e4 / totals)[:, None]).tocsr().astype(np.float32)
    log_norm = norm.copy()
    log_norm.data = np.log1p(log_norm.data)
    return norm, log_norm, totals
