from pathlib import Path
import os
import shutil


def data_root():
    return Path(os.environ['HOCA_DATA']).expanduser().resolve()


def output_root():
    return Path(os.environ['HOCA_OUTPUT']).expanduser().resolve()


def input_path(value):
    if not isinstance(value, (str, os.PathLike)):
        return value
    path = Path(os.path.expandvars(os.fspath(value))).expanduser()
    if path.suffix.lower() in ['.ttf', '.otf'] and not path.exists():
        return font_file(path.name)
    if not path.is_absolute():
        return path
    data = data_root()
    output = output_root()
    if path.is_relative_to(output):
        alternative = data / path.relative_to(output)
        return path if path.exists() else alternative
    if path.is_relative_to(data):
        alternative = output / path.relative_to(data)
        return alternative if alternative.exists() else path
    return path


def output_path(value):
    if not isinstance(value, (str, os.PathLike)):
        return value
    path = Path(os.path.expandvars(os.fspath(value))).expanduser()
    if path.is_absolute() and path.is_relative_to(data_root()):
        path = output_root() / path.relative_to(data_root())
    elif not path.is_absolute():
        path = output_root() / path
    if not path.is_relative_to(output_root()):
        raise ValueError('Write location must be inside HOCA_OUTPUT.')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def workflow_open(file, mode='r', *args, **kwargs):
    writing = any(flag in mode for flag in ['w', 'a', 'x', '+'])
    path = output_path(file) if writing else input_path(file)
    return open(path, mode, *args, **kwargs)


def workflow_glob(directory, pattern, recursive=False):
    directory = Path(os.path.expandvars(str(directory))).expanduser()
    roots = [directory]
    if directory.is_relative_to(data_root()):
        roots.append(output_root() / directory.relative_to(data_root()))
    elif directory.is_relative_to(output_root()):
        roots.insert(0, data_root() / directory.relative_to(output_root()))
    found = {}
    for root in roots:
        values = root.rglob(pattern) if recursive else root.glob(pattern)
        for path in values:
            found[str(path.relative_to(root))] = path
    return iter(found.values())


def expand_paths(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [expand_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_paths(item) for key, item in value.items()}
    return value


def workflow_command(arguments):
    if isinstance(arguments, str):
        return os.path.expandvars(arguments)
    result = []
    for value in arguments:
        if not isinstance(value, (str, os.PathLike)):
            result.append(value)
            continue
        text = os.path.expandvars(str(value))
        path = Path(text)
        if path.is_absolute() and path.is_relative_to(data_root()):
            if path.is_dir() and 'analyses' in path.relative_to(data_root()).parts:
                path = output_path(path)
                path.mkdir(parents=True, exist_ok=True)
            else:
                path = input_path(path)
            result.append(str(path))
        else:
            result.append(text)
    return result


def workflow_h5file(path, mode='r', *args, **kwargs):
    import h5py
    if mode == 'r':
        return h5py.File(input_path(path), mode, *args, **kwargs)
    destination = output_path(path)
    if mode in ['r+', 'a'] and not destination.exists():
        source = Path(input_path(path))
        if source.exists() and source != destination:
            shutil.copyfile(source, destination)
    return h5py.File(destination, mode, *args, **kwargs)


def verify_h5ad(guard):
    import hashlib
    import h5py
    import numpy as np
    from anndata.io import read_elem
    path = input_path(guard['path'])
    if path.stat().st_size != guard['bytes']:
        raise ValueError('H5AD size differs from the registered input.')
    with h5py.File(path, 'r') as handle:
        for field, expected in guard['ordered_fields_sha256'].items():
            values = np.asarray(read_elem(handle[field])).astype(str)
            observed = hashlib.sha256('\n'.join(values.tolist()).encode()).hexdigest()
            if observed != expected:
                raise ValueError('H5AD ordered identities differ: ' + field)



def font_file(name):
    from matplotlib import font_manager
    configured = os.environ.get('HOCA_FONT_DIR')
    if configured:
        for candidate in Path(configured).glob('*'):
            if candidate.name.lower() == name.lower():
                return candidate
    suffix = Path(name).stem.lower()
    weight = 'bold' if suffix.endswith(('bd', 'bi', 'bold', 'bolditalic')) else 'normal'
    style = 'italic' if suffix.endswith(('i', 'bi', 'italic', 'bolditalic')) else 'normal'
    properties = font_manager.FontProperties(family='Arial', weight=weight, style=style)
    return Path(font_manager.findfont(properties, fallback_to_default=False))


def font_directory(value):
    directory = Path(value)
    if directory.is_dir():
        return directory
    directory = output_path('resources/fonts')
    directory.mkdir(parents=True, exist_ok=True)
    for name in ['Arial.TTF', 'Arialbd.TTF', 'Ariali.TTF', 'Arialbi.TTF']:
        destination = directory / name
        if not destination.exists():
            shutil.copyfile(font_file(name), destination)
    return directory


def show_figure(path, width=900):
    from io import BytesIO
    from PIL import Image as PILImage
    from IPython.display import Image, display

    path = Path(os.path.expandvars(os.fspath(path))).expanduser()
    if not path.is_file():
        path = input_path(path)
    with PILImage.open(path) as image:
        dpi = image.info.get("dpi", (600, 600))[0]
        width = min(image.width, 900, width, max(180, round(image.width * 144 / dpi)))
        preview = image.copy()
        preview.thumbnail(
            (width * 2, round(width * 2 * image.height / image.width)),
            PILImage.Resampling.LANCZOS,
        )
    buffer = BytesIO()
    preview.save(buffer, format="PNG", optimize=True)
    display(Image(data=buffer.getvalue(), width=width))
