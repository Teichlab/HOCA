from pathlib import Path
import hashlib
import os


def result_path(path, create=True):
    data_root = Path(os.environ["HOCA_DATA"]).expanduser().resolve()
    output_root = Path(os.environ["HOCA_OUTPUT"]).expanduser().resolve()
    path = Path(os.path.expandvars(os.fspath(path))).expanduser()
    if not path.is_absolute():
        path = data_root / path
    path = path.absolute()
    if path == output_root or output_root in path.parents:
        target = path
    elif path == data_root or data_root in path.parents:
        target = output_root / "genetic_association" / path.relative_to(data_root)
    else:
        raise ValueError("Result destination must be inside HOCA_DATA or HOCA_OUTPUT")
    target = target.resolve()
    if target != output_root and output_root not in target.parents:
        raise ValueError("Result path escapes HOCA_OUTPUT")
    if create:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def existing_result(path):
    data_root = Path(os.environ["HOCA_DATA"]).expanduser().resolve()
    output_root = Path(os.environ["HOCA_OUTPUT"]).expanduser().resolve()
    path = Path(os.path.expandvars(os.fspath(path))).expanduser()
    if not path.is_absolute():
        path = data_root / path
    path = path.absolute()
    if path == output_root or output_root in path.parents:
        return path
    if path == data_root or data_root in path.parents:
        target = result_path(path, create=False)
        if target.exists():
            return target
    return path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
