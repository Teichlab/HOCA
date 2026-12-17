from pathlib import Path
import hashlib
import os
import subprocess
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR / "rendering/fibroblast"
PYTHON = Path(os.environ.get("HOCA_PDF_PYTHON", sys.executable))
EXPORTED_PDFS = set()
WORKER_ENV = os.environ.copy()
if os.environ.get("HOCA_PDF_PYTHONPATH"):
    WORKER_ENV["PYTHONPATH"] = os.environ["HOCA_PDF_PYTHONPATH"]


def _apply_orientation(path, panel):
    axis_runtime = SCRIPTS_DIR / "rendering/umap_axes"
    if str(axis_runtime) not in sys.path:
        sys.path.insert(0, str(axis_runtime))
    from apply_umap_axes import apply_umap_axes
    apply_umap_axes(path, path, panel)


def enable_readable_fonts(panel='', target_size=5.5):
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from hoca_figure_fonts import enable_arial
    enable_arial()
    EXPORTED_PDFS.clear()
    from matplotlib.figure import Figure
    Figure._hoca_typography_panel = panel
    Figure._hoca_typography_target = target_size
    if getattr(Figure, '_hoca_readable_fonts', False):
        return
    original_save = Figure.savefig
    exported = {}

    def canvas_signature(figure):
        figure.canvas.draw()
        if hasattr(figure.canvas, 'buffer_rgba'):
            return hashlib.sha256(figure.canvas.buffer_rgba()).hexdigest()
        return None

    def save(figure, filename, *args, **kwargs):
        if not isinstance(filename, (str, os.PathLike)):
            return original_save(figure, filename, *args, **kwargs)
        for axis in figure.axes:
            axis.grid(False)
        kwargs['transparent'] = True
        path = Path(filename).resolve()
        suffix = path.suffix.lower()
        related = path.with_suffix('.pdf')
        signature = canvas_signature(figure)
        if suffix in ['.png', '.svg'] and related.exists() and exported.get(str(related)) == (id(figure), signature):
            result = original_save(figure, path, *args, **kwargs)
            subprocess.run([str(PYTHON), str(ROOT / 'render_formats_cli.py'), str(related)], check=True, capture_output=True, env=WORKER_ENV)
            return result
        result = original_save(figure, path, *args, **kwargs)
        if suffix == '.pdf':
            EXPORTED_PDFS.add(path)
            subprocess.run([str(PYTHON), str(ROOT / 'export_typography.py'), str(path), Figure._hoca_typography_panel, str(Figure._hoca_typography_target)], check=True, capture_output=True, env=WORKER_ENV)
            _apply_orientation(path, Figure._hoca_typography_panel)
            exported[str(path)] = (id(figure), canvas_signature(figure))
        return result

    Figure.savefig = save
    Figure._hoca_readable_fonts = True
    try:
        import pymupdf
        original_document_save = pymupdf.Document.save
        pymupdf.Document._hoca_original_document_save = original_document_save
        def save_document(document, filename, *args, **kwargs):
            result = original_document_save(document, filename, *args, **kwargs)
            if isinstance(filename, (str, os.PathLike)) and Path(filename).suffix.lower() == '.pdf':
                path = Path(filename).resolve()
                EXPORTED_PDFS.add(path)
                subprocess.run([str(PYTHON), str(ROOT / 'export_typography.py'), str(path), Figure._hoca_typography_panel, str(Figure._hoca_typography_target)], check=True, capture_output=True, env=WORKER_ENV)
                _apply_orientation(path, Figure._hoca_typography_panel)
            return result
        pymupdf.Document.save = save_document
    except ImportError:
        pass
    from matplotlib.backends.backend_pdf import PdfPages
    original_pages_close = PdfPages.close
    def close_pages(pages):
        filename = getattr(pages, '_filename', None)
        result = original_pages_close(pages)
        if isinstance(filename, (str, os.PathLike)) and Path(filename).exists():
            path = Path(filename).resolve()
            EXPORTED_PDFS.add(path)
            subprocess.run([str(PYTHON), str(ROOT / 'export_typography.py'), str(path), Figure._hoca_typography_panel, str(Figure._hoca_typography_target)], check=True, capture_output=True, env=WORKER_ENV)
            _apply_orientation(path, Figure._hoca_typography_panel)
        return result
    PdfPages.close = close_pages


def finalize_exports():
    from matplotlib.figure import Figure
    axis_runtime = SCRIPTS_DIR / "rendering/umap_axes"
    if str(axis_runtime) not in sys.path:
        sys.path.insert(0, str(axis_runtime))
    from apply_umap_axes import apply_umap_axes
    panel = getattr(Figure, '_hoca_typography_panel', '')
    for path in sorted(EXPORTED_PDFS):
        if path.exists():
            apply_umap_axes(path, path, panel)
            subprocess.run([str(PYTHON), str(ROOT / 'render_formats_cli.py'), str(path)], check=True, capture_output=True, env=WORKER_ENV)
