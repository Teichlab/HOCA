from pathlib import Path
import os

HOCA_REPO = Path(os.environ.get("HOCA_REPO", Path.cwd())).expanduser().resolve()
HOCA_DATA = Path(os.environ.get("HOCA_DATA", HOCA_REPO / "data")).expanduser().resolve()
HOCA_OUTPUT = Path(os.environ.get("HOCA_OUTPUT", HOCA_REPO / "results")).expanduser().resolve()

from pathlib import Path
import functools
import hashlib
import json
import os
import re

ROOT = Path(__file__).resolve().parent
FONT_FILES = {}
FONTS = None


def get_arial_fonts():
    global FONTS
    if FONT_FILES:
        return FONT_FILES
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font
    directory = os.environ.get('HOCA_FONT_DIR')
    if directory:
        folder = Path(directory).expanduser().resolve()
        if not folder.is_dir():
            raise RuntimeError('HOCA_FONT_DIR must point to an installed Arial font directory.')
        for candidate in sorted(folder.iterdir()):
            if candidate.suffix.lower() in {'.ttf', '.otf'}:
                face = FT2Font(str(candidate))
                if face.family_name.lower() == 'arial':
                    font_manager.fontManager.addfont(str(candidate))
    found = {}
    for bold, italic in [(False, False), (True, False), (False, True), (True, True)]:
        properties = font_manager.FontProperties(
            family='Arial',
            weight='bold' if bold else 'normal',
            style='italic' if italic else 'normal',
        )
        try:
            filename = Path(font_manager.findfont(properties, fallback_to_default=False))
        except ValueError as error:
            raise RuntimeError('Install Arial regular/bold/italic/bold-italic, or set HOCA_FONT_DIR. No font-family fallback is applied.') from error
        face = FT2Font(str(filename))
        style_flags = getattr(face.style_flags, 'value', face.style_flags)
        if face.family_name.lower() != 'arial' or bool(style_flags & 2) != bold or bool(style_flags & 1) != italic:
            raise RuntimeError('All four genuine Arial font faces are required; a substituted style is not accepted.')
        found[bold, italic] = filename
    FONT_FILES.update(found)
    FONTS = FONT_FILES[False, False].parent
    return FONT_FILES

class ArialFontDirectory:
    def __truediv__(self, filename):
        names = {
            'arial.ttf': (False, False), 'arialbd.ttf': (True, False),
            'ariali.ttf': (False, True), 'arialbi.ttf': (True, True),
        }
        key = str(filename).lower()
        if key not in names:
            raise ValueError('Unsupported Arial face name: ' + str(filename))
        return get_arial_fonts()[names[key]]

@functools.lru_cache(maxsize=256)
def arial_file(source='', weight='normal', style='normal'):
    from matplotlib.ft2font import FT2Font
    get_arial_fonts()
    name = str(source).lower()
    face_style = ''
    if source and Path(source).is_file():
        face = FT2Font(source)
        face_style = (face.family_name + ' ' + face.style_name).lower()
    bold = str(weight).lower() in {'bold', 'heavy', 'semibold', 'demibold', 'black'}
    if isinstance(weight, (int, float)):
        bold = weight >= 600
    bold = bold or 'bold' in name or 'bold' in face_style or 'arialbd' in name or 'arialbi' in name
    italic = style in {'italic', 'oblique'} or any(t in name + face_style for t in ['italic', 'oblique', 'ariali.', 'arialbi.'])
    return str(FONT_FILES[bold, italic])

def enable_arial():
    get_arial_fonts()
    if os.environ.get('HOCA_FONTCONFIG'):
        configuration = Path(os.environ['HOCA_FONTCONFIG']).expanduser().resolve()
        if not configuration.is_file():
            raise RuntimeError('HOCA_FONTCONFIG must point to an existing fontconfig file.')
        os.environ['FONTCONFIG_FILE'] = str(configuration)
    os.environ['HOCA_ARIAL_ONLY'] = '1'
    runtime_path = str(ROOT)
    if runtime_path not in os.environ.get('PYTHONPATH','').split(os.pathsep):
        os.environ['PYTHONPATH'] = runtime_path + os.pathsep + os.environ.get('PYTHONPATH','')
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.font_manager import FontProperties
    from matplotlib.text import Text
    from matplotlib.figure import Figure
    if getattr(Text, '_hoca_arial_enabled', False):
        return
    for path in FONT_FILES.values():
        font_manager.fontManager.addfont(str(path))
    resolved_files = {p.resolve() for p in FONT_FILES.values()}
    current = [v for v in font_manager.fontManager.ttflist if Path(v.fname).resolve() in resolved_files]
    others = [v for v in font_manager.fontManager.ttflist if 'arial' not in v.name.lower()]
    font_manager.fontManager.ttflist[:] = current + others
    font_manager.fontManager._findfont_cached.cache_clear()
    original_family = FontProperties.set_family
    original_file = FontProperties.set_file
    original_draw = Text.draw
    original_extent = Text.get_window_extent
    original_save = Figure.savefig

    def set_family(self, family):
        original_family(self, ['Arial'])

    def set_file(self, filename):
        original_file(self, arial_file(str(filename)) if filename else None)

    def normalize(text):
        fp = text._fontproperties
        target = arial_file(fp.get_file() or '', fp.get_weight(), fp.get_style())
        original_family(fp, ['Arial'])
        original_file(fp, target)

    def math_symbols(value):
        superscript = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾', '0123456789+-=()')
        subscript = str.maketrans('₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎', '0123456789+-=()')
        value = re.sub('[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾]+', lambda m: '$^{'+m[0].translate(superscript)+'}$', value)
        return re.sub('[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎]+', lambda m: '$_{'+m[0].translate(subscript)+'}$', value)

    def draw(self, renderer):
        normalize(self)
        original_text = self._text
        self._text = math_symbols(original_text)
        try:
            return original_draw(self, renderer)
        finally:
            self._text = original_text

    def extent(self, *args, **kwargs):
        normalize(self)
        original_text = self._text
        self._text = math_symbols(original_text)
        try:
            return original_extent(self, *args, **kwargs)
        finally:
            self._text = original_text

    def save(self, filename, *args, **kwargs):
        for item in self.findobj(Text):
            normalize(item)
        before = None
        path = Path(filename).resolve() if isinstance(filename, (str, os.PathLike)) else None
        if path is not None and path.exists():
            before = hashlib.sha256(path.read_bytes()).hexdigest()
        frame_file = HOCA_OUTPUT / 'typography/REGISTERED_EXPORT_FRAMES.json'
        if path is not None and frame_file.exists():
            frames = json.loads(frame_file.read_text())
            frame = frames.get(str(path))
            if frame and kwargs.get('bbox_inches', mpl.rcParams.get('savefig.bbox')) == 'tight':
                from matplotlib.transforms import Bbox
                self.canvas.draw()
                bounds = self.get_tightbbox(self.canvas.get_renderer(), bbox_extra_artists=kwargs.get('bbox_extra_artists'))
                width = frame[0] / 72
                height = frame[1] / 72
                kwargs['bbox_inches'] = Bbox.from_bounds(
                    bounds.x0 + (bounds.width-width)/2,
                    bounds.y0 + (bounds.height-height)/2,
                    width, height)
                kwargs['pad_inches'] = 0
        with mpl.rc_context({
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
            'svg.fonttype': 'none',
        }):
            result = original_save(self, filename, *args, **kwargs)
        log = os.environ.get('HOCA_ARIAL_EXPORT_LOG')
        if path is not None and path.exists() and log:
            item = {'path': str(path), 'before_sha256': before,
                    'after_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'font_family': 'Arial'}
            with open(log, 'a') as stream:
                stream.write(json.dumps(item) + '\n')
        return result

    FontProperties.set_family = set_family
    FontProperties.set_file = set_file
    Text.draw = draw
    Text.get_window_extent = extent
    Figure.savefig = save
    try:
        import sys
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        original_pdf_font = pymupdf.Page.insert_font
        def insert_pdf_font(self, *args, **kwargs):
            if kwargs.get('fontfile'):
                kwargs['fontfile'] = arial_file(str(kwargs['fontfile']))
            return original_pdf_font(self, *args, **kwargs)
        pymupdf.Page.insert_font = insert_pdf_font
    except ImportError:
        pass
    Text._hoca_arial_enabled = True
    mpl.rcParams.update({
        'font.family': 'Arial', 'font.sans-serif': ['Arial'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
        'mathtext.fallback': None,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.grid': False, 'savefig.transparent': True,
    })
