from pathlib import Path
import os
import sys
HOCA_REPO = Path(os.environ.get("HOCA_REPO", Path.cwd())).expanduser().resolve()
HOCA_DATA = Path(os.environ.get("HOCA_DATA", HOCA_REPO / "data")).expanduser().resolve()
HOCA_OUTPUT = Path(os.environ.get("HOCA_OUTPUT", HOCA_REPO / "results")).expanduser().resolve()

import os
if os.environ.get('HOCA_ARIAL_ONLY') == '1':
    try:
        from hoca_figure_fonts import enable_arial
        enable_arial()
    except ModuleNotFoundError:
        pass
