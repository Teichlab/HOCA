from pathlib import Path
import csv
import hashlib
import os

def prepare_runtime(repository, data_root, output_root):
    repository = Path(repository).resolve()
    data_root = Path(data_root).resolve()
    output_root = Path(output_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    os.environ["HOCA_REPO"] = str(repository)
    os.environ["HOCA_DATA"] = str(data_root)
    os.environ["HOCA_OUTPUT"] = str(output_root)
    manifest = repository / "metadata/runtime_files.tsv"
    with manifest.open() as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    for record in records:
        relative = Path(record["data_relative_path"])
        source_relative = Path(record["packaged_file"])
        if relative.is_absolute() or source_relative.is_absolute() or ".." in relative.parts or ".." in source_relative.parts:
            raise ValueError("Invalid code-resource path")
        source = repository / source_relative
        expected = record["sha256"]
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise RuntimeError("Bundled code resource failed its checksum")
        target = data_root / relative
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise RuntimeError("A different file already exists at a code-resource destination")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp-" + str(os.getpid()))
        temporary.write_bytes(payload)
        os.replace(temporary, target)
    return data_root, output_root
