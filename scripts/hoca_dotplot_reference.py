from pathlib import Path
import os

HOCA_REPO = Path(os.environ.get("HOCA_REPO", Path.cwd())).expanduser().resolve()
HOCA_DATA = Path(os.environ.get("HOCA_DATA", HOCA_REPO / "data")).expanduser().resolve()
HOCA_OUTPUT = Path(os.environ.get("HOCA_OUTPUT", HOCA_REPO / "results")).expanduser().resolve()

from pathlib import Path
import hashlib, json, textwrap
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_hex, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.text import Text
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
from hoca_figure_fonts import ArialFontDirectory
FONT_DIRECTORY = ArialFontDirectory()

def scientific_marks(axis):
    digest = hashlib.sha256()
    for collection in axis.collections:
        for method in ['get_offsets', 'get_sizes', 'get_array', 'get_facecolors']:
            values = getattr(collection, method)()
            if values is not None: digest.update(np.asarray(values, dtype=np.float64).tobytes())
        digest.update(np.asarray(collection.get_clim(), dtype=float).tobytes())
    return digest.hexdigest()

def format_dotplot_reference(dotplot, gene_blocks, row_palette, text_palette,
                             cell_counts, label_size=14, legend_size=11, audit_path=None):
    figure = dotplot.fig
    axes = dotplot.get_axes()
    main = axes['mainplot_ax']
    figure.canvas.draw()
    before = scientific_marks(main)
    original_values = [{method: np.array(getattr(collection, method)(), copy=True) for method in ['get_offsets', 'get_sizes', 'get_array', 'get_facecolors']} for collection in main.collections]
    genes = [tick.get_text() for tick in main.get_xticklabels()]
    labels = [tick.get_text() for tick in main.get_yticklabels()]
    owners = [owner for owner, block in gene_blocks.items() for gene in block]
    assert genes == [gene for block in gene_blocks.values() for gene in block]
    assert len(set(genes)) == len(genes)
    assert set(labels) <= set(row_palette) and set(labels) <= set(text_palette)
    counts = cell_counts.reindex(labels)
    assert counts.notna().all() and (counts > 0).all()
    for filename in ['Arial.TTF', 'Ariali.TTF']:
        font_manager.fontManager.addfont(str(FONT_DIRECTORY / filename))
    regular = font_manager.FontProperties(fname=str(FONT_DIRECTORY / 'Arial.TTF'))
    italic = font_manager.FontProperties(fname=str(FONT_DIRECTORY / 'Ariali.TTF'), style='italic')
    gene_colours = [text_palette.get(owner, '#555555') for owner in owners]
    for tick, colour in zip(main.get_xticklabels(), gene_colours):
        tick.set_fontproperties(italic)
        tick.set_fontsize(label_size)
        tick.set_fontstyle('italic')
        tick.set_color(colour)
        tick.set_rotation(45)
        tick.set_rotation_mode('anchor')
        tick.set_ha('right')
        tick.set_va('top')
    wrapped = [textwrap.fill(label, 38, break_long_words=False, break_on_hyphens=False) for label in labels]
    main.set_yticklabels(wrapped)
    for tick, label in zip(main.get_yticklabels(), labels):
        tick.set_fontproperties(regular)
        tick.set_fontsize(label_size)
        tick.set_color(text_palette[label])
        tick.set_linespacing(1.08)
    main.tick_params(axis='both', length=0, pad=6)
    main.set_xlim(0, len(genes))
    main.set_ylim(len(labels), 0)
    for spine in main.spines.values(): spine.set_visible(False)
    for collection in main.collections:
        collection.set_edgecolor('#D4D4D4')
        collection.set_linewidth(0.55)
    for name in ['size_legend_ax', 'color_legend_ax', 'gene_group_ax']:
        if name in axes: axes[name].set_visible(False)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    left = max(tick.get_window_extent(renderer).width for tick in main.get_yticklabels()) / figure.dpi + 0.24
    bottom = max(tick.get_window_extent(renderer).height for tick in main.get_xticklabels()) / figure.dpi + 0.28
    row_lines = max(len(label.splitlines()) for label in wrapped)
    column_width = label_size * 1.65 / 72
    main_width = max(2.6, len(genes) * column_width)
    main_height = max(1.15, len(labels) * (label_size * 1.08 * row_lines + 7) / 72)
    legend_labels = [textwrap.fill(label, 44, break_long_words=False, break_on_hyphens=False) for label in labels]
    line_heights = [(len(label.splitlines()) * legend_size * 1.1 + 3) / 72 for label in legend_labels]
    legend_height = sum(line_heights)
    body_height = max(main_height, 2.0 + legend_height)
    count_width = 0.72
    legend_width = 3.8
    width = left + main_width + 0.14 + count_width + 0.48 + legend_width + 0.18
    height = bottom + body_height + 0.32
    figure.set_size_inches(width, height, forward=True)
    main_y = bottom + (body_height - main_height) / 2
    main.set_position([left / width, main_y / height, main_width / width, main_height / height])
    strip = figure.add_axes([left / width, (main_y + main_height + 0.06) / height, main_width / width, 0.10 / height])
    strip.set_xlim(0, len(genes)); strip.set_ylim(0, 1); strip.set_axis_off()
    start = 0
    block_records = []
    for owner, block in gene_blocks.items():
        length = len(block)
        main.add_patch(Rectangle((start + 0.045, 0.025), length - 0.09, len(labels) - 0.05,
                                 fill=False, edgecolor='#242424', linewidth=0.7, clip_on=False))
        colour = row_palette.get(owner, '#909090')
        strip.add_patch(Rectangle((start + 0.045, 0), length - 0.09, 1, facecolor=colour, edgecolor='none'))
        block_records.append({'owner': owner, 'genes': block, 'strip_colour': colour})
        start += length
    count_x = left + main_width + 0.14
    count_axis = figure.add_axes([count_x / width, main_y / height, count_width / width, main_height / height])
    count_axis.barh(np.arange(len(labels)) + 0.5, counts.to_numpy(), height=0.64,
                    color='#B9B9B9', edgecolor='none')
    count_axis.set_ylim(len(labels), 0)
    count_axis.set_yticks([])
    count_axis.xaxis.set_major_locator(MaxNLocator(nbins=2, min_n_ticks=2))
    count_axis.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value / 1000:g}k' if value >= 1000 else f'{value:g}'))
    count_axis.tick_params(axis='x', length=2, width=0.6, labelsize=legend_size - 1, pad=2)
    count_axis.set_xlabel('Count', fontsize=legend_size, fontproperties=regular, labelpad=3)
    for side in ['left', 'top', 'right']: count_axis.spines[side].set_visible(False)
    count_axis.spines['bottom'].set_linewidth(0.6)
    legend_x = count_x + count_width + 0.48
    top = bottom + body_height
    sizes = figure.add_axes([legend_x / width, (top - 0.81) / height, legend_width / width, 0.76 / height])
    sizes.set_xlim(0, 1); sizes.set_ylim(0, 1); sizes.set_axis_off()
    sizes.text(0, 1, 'Fraction of cells\nin group (%)', fontproperties=regular,
               fontsize=legend_size, va='top', linespacing=1.05)
    for index, fraction in enumerate([0.2, 0.4, 0.6, 0.8, 1.0]):
        x = 0.035 + index % 3 * 0.32
        y = 0.40 - index // 3 * 0.37
        area = dotplot.smallest_dot + fraction ** dotplot.size_exponent * (dotplot.largest_dot - dotplot.smallest_dot)
        sizes.scatter([x], [y], s=area, facecolors='#C8C8C8', edgecolors='#D4D4D4', linewidths=0.55, clip_on=False)
        sizes.text(x + 0.065, y, f'{int(fraction * 100)}%', va='center', fontproperties=regular, fontsize=legend_size)
    colour_axis = figure.add_axes([legend_x / width, (top - 1.62) / height,
                                   (legend_width - 0.4) / width, 0.18 / height])
    bar = figure.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=dotplot.cmap), cax=colour_axis, orientation='horizontal', ticks=np.linspace(0, 1, 6))
    bar.outline.set_visible(False)
    colour_axis.xaxis.set_ticks_position('top')
    colour_axis.tick_params(length=0, labelsize=legend_size - 1, pad=2)
    colour_axis.set_title('Scaled mean expression\nlog1p(CP10K)', loc='left', fontsize=legend_size,
                          fontproperties=regular, pad=18, linespacing=1.05)
    category_axis = figure.add_axes([legend_x / width, (top - 1.91 - legend_height) / height,
                                     legend_width / width, legend_height / height])
    category_axis.set_xlim(0, 1); category_axis.set_ylim(0, legend_height); category_axis.set_axis_off()
    position = legend_height
    for label, text, line_height in zip(labels, legend_labels, line_heights):
        position -= line_height
        category_axis.add_patch(Rectangle((0, position + line_height - 0.12), 0.035, 0.10,
                                         facecolor=row_palette[label], edgecolor='none'))
        category_axis.text(0.055, position + line_height, text, va='top',
                           fontproperties=regular, fontsize=legend_size, linespacing=1.08)
    for axis in figure.axes:
        axis.grid(False)
        axis.set_facecolor('none')
    for axis in figure.axes:
        if axis is not main:
            for text in axis.findobj(Text):
                size = text.get_fontsize()
                text.set_fontproperties(regular)
                text.set_fontsize(size)
    figure.patch.set_alpha(0)
    figure.canvas.draw()
    differences = [(i, method, str(old.shape), str(np.asarray(getattr(collection, method)()).shape)) for i, (collection, saved) in enumerate(zip(main.collections, original_values)) for method, old in saved.items() if not np.array_equal(old, np.asarray(getattr(collection, method)()))]
    assert not differences, ('Formatting changed measured marks or expression colours', differences)
    after = scientific_marks(main)
    assert all(tick.get_fontstyle() == 'italic' for tick in main.get_xticklabels())
    actual_colours = [to_hex(tick.get_color()) for tick in main.get_xticklabels()]
    assert actual_colours == [to_hex(colour) for colour in gene_colours]
    renderer = figure.canvas.get_renderer()
    boxes = [tick.get_window_extent(renderer) for tick in main.get_yticklabels()]
    assert all(not a.overlaps(b) for a, b in zip(boxes[:-1], boxes[1:])), 'Cell labels overlap'
    assert column_width * 72 * np.sin(np.pi / 4) > label_size * 1.08, 'Angled gene labels lack clearance'
    result = {'status': 'PASS', 'scientific_marks_unchanged': True, 'scientific_marks_sha256': after, 'marks_hash_before': before,
              'font_size_pt': label_size, 'gene_fontstyle': 'italic', 'gene_rotation_degrees': 45,
              'gene_colours_match_physical_owner': True, 'genes': genes, 'labels': labels,
              'gene_owners': owners, 'gene_text_colours': actual_colours,
              'row_palette': {label: to_hex(row_palette[label]) for label in labels},
              'row_text_palette': {label: to_hex(text_palette[label]) for label in labels},
              'cell_counts': counts.astype(int).to_dict(), 'blocks': block_records,
              'canvas_inches': [width, height], 'background': 'transparent', 'background_grids': False, 'expression_cmap': str(dotplot.cmap)}
    if audit_path is not None:
        Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
        Path(audit_path).write_text(json.dumps(result, indent=2) + '\n')
    return result
