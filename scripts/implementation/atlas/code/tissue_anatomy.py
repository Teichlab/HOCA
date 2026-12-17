from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle
from fontTools.ttLib import TTFont
OUT=Path(__file__).resolve().parents[1]
umap=np.load(OUT/'tables/registered_UMAP.npy',allow_pickle=False)
obs=pd.read_csv(OUT/'tables/current_cell_metadata.tsv.gz',sep='\t')
palette=pd.read_csv(OUT/'tables/Tier5_palette_and_counts.tsv',sep='\t')
category_draw_order=pd.read_csv(OUT/'tables/group_draw_order.tsv',sep='\t').tier_5.tolist()
order=np.load(OUT/'tables/cell_draw_order_seed100.npy',allow_pickle=False)
group_positions={label:order[obs.tier_5.to_numpy()[order]==label] for label in category_draw_order}
spans=json.loads((OUT/'reference/original_text_geometry.json').read_text())
REGULAR_FONT=OUT/'reference/Arial_regular.ttf'
regular=FontProperties(fname=REGULAR_FONT)
bold=FontProperties(fname=OUT/'reference/Arial_bold.ttf')
minimum=umap.min(axis=0)
maximum=umap.max(axis=0)
center=(minimum+maximum)/2
half=float(np.max(maximum-minimum))*.525
x_limits=[float(center[0]-half),float(center[0]+half)]
y_limits=[float(center[1]-half),float(center[1]+half)]
mpl.rcParams.update({'axes.grid':False,'figure.facecolor':'none','axes.facecolor':'none','savefig.facecolor':'none','savefig.transparent':True,'pdf.fonttype':42,'svg.fonttype':'none'})
viewport_side = 117.276184
viewport_left = (142.03469848632812 + 263.68267822265625) / 2 - 140 - viewport_side / 2
viewport_top = (423.57196044921875 + 541.0201416015625) / 2 - 409 - viewport_side / 2
point_size = 1.15 * (viewport_side / 841.919983) ** 2
legend_rows = []
legend_start = 435.8938903808594 - 409
legend_end = 538.5478515625 - 409
legend_palette = palette.loc[palette.tier_5.ne("not_reported")].copy()
legend_baselines = np.linspace(legend_start, legend_end, 21)[:20]
for mode in ['paper']:
    logical_height = 141 if mode == 'paper' else 185
    top_offset = 0 if mode == 'paper' else 22
    physical_scale = 1 if mode == 'paper' else 2520 / 185
    size_inches = (185 / 72, 141 / 72) if mode == 'paper' else (35, 35)
    fig = plt.figure(figsize=size_inches, dpi=150 if mode == 'paper' else 100)
    ax = fig.add_axes([viewport_left / 185,
                      (logical_height - top_offset - viewport_top - viewport_side) / logical_height,
                      viewport_side / 185, viewport_side / logical_height])
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
    ax.set_aspect('equal', adjustable='box')
    ax.set_axis_off()
    ax.grid(False)
    for tissue in category_draw_order:
        positions = group_positions[tissue]
        colour = palette.set_index('tier_5').loc[tissue, 'colour_hex']
        ax.scatter(umap[positions, 0], umap[positions, 1],
                   s=point_size * physical_scale ** 2,
                   color=colour, alpha=0.82, linewidths=0, rasterized=True, zorder=1)
    decor = fig.add_axes([0, 0, 1, 1], frameon=False)
    decor.set_xlim(0, 185)
    decor.set_ylim(logical_height, 0)
    decor.set_axis_off()
    decor.grid(False)
    texts = []
    for text in ['Tissue']:
        span = next(row for row in spans if row['text'] == text)
        texts.append(decor.text(span['origin'][0] - 140, span['origin'][1] - 409 + top_offset,
                                ('Tier5' if text == 'Tissue' else text), fontproperties=bold if text == 'd' else regular,
                                fontsize=span['size'] * physical_scale, ha='left', va='baseline'))
    for row, baseline in zip(legend_palette.itertuples(index=False), legend_baselines):
        marker = Circle((127.22, baseline - 2.20 + top_offset), radius=1.504,
                        facecolor=row.colour_hex, edgecolor='white', linewidth=physical_scale)
        decor.add_patch(marker)
        text = decor.text(130.80, baseline + top_offset, row.display_label,
                          fontproperties=regular, fontsize=5.5 * physical_scale, ha='left', va='baseline')
        texts.append(text)
        if mode == 'paper':
            legend_rows.append({'legend_order': row.legend_order, 'tier_5': row.tier_5,
                                'display_label': row.display_label, 'colour_hex': row.colour_hex,
                                'text_x_pt': 130.80, 'baseline_y_pt': float(baseline),
                                'marker_center_x_pt': 127.22, 'marker_center_y_pt': float(baseline - 2.20),
                                'fontsize_pt': 5.4})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in texts:
        box = text.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), text.get_text()
    font = TTFont(REGULAR_FONT)
    glyph_set = font.getGlyphSet()
    unit_scale = 5.4 / font['head'].unitsPerEm
    ink_top_bottom = []
    cmap = font.getBestCmap()
    for row, baseline in zip(legend_palette.itertuples(index=False), legend_baselines):
        bounds = [font['glyf'][cmap[ord(character)]] for character in set(row.display_label) - {' '}]
        ink_top_bottom.append((baseline - max(g.yMax for g in bounds) * unit_scale,
                               baseline - min(g.yMin for g in bounds) * unit_scale))
    for previous, current in zip(ink_top_bottom, ink_top_bottom[1:]):
        assert previous[1] < current[0], (previous, current)
    for axis in fig.axes:
        axis.grid(False)
    assert all(not line.get_visible() for axis in fig.axes for line in axis.get_xgridlines() + axis.get_ygridlines())
    suffix = '' if mode == 'paper' else '_square_35in'
    for extension in (['pdf', 'svg', 'png'] if mode == 'paper' else ['pdf', 'png']):
        fig.savefig(OUT / f'figures/HOCA_Figure2c_Tier5_UMAP{suffix}.{extension}',
                    dpi=600 if mode == 'paper' else (150 if extension == 'pdf' else 100), transparent=True, facecolor='none', edgecolor='none')
    plt.close(fig)
pd.DataFrame(legend_rows).to_csv(OUT / 'tables/current_legend_geometry.tsv', sep='\t', index=False)

