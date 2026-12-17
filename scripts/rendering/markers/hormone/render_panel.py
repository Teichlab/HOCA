from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import argparse
from hoca_figure_fonts import get_arial_fonts
parser = argparse.ArgumentParser()
parser.add_argument('--tiles', type=Path, required=True)
parser.add_argument('--colour-ramp', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
OUT = args.output.expanduser().resolve()
assert args.tiles.resolve() != OUT
for folder in ['tables', 'figures']:
    (OUT / folder).mkdir(parents=True, exist_ok=True)
fonts = get_arial_fonts()
tiles=pd.read_csv(args.tiles,sep='\t')
hormones=['cgrp_beta','prokineticin_2','cnp','natriuretic_peptides_all','vip','follistatin','adm','bdnf','cck_sulfated','pacap']
display_labels=['cgrp_beta','prokineticin_2','cnp','NPs','vip','follistatin','adm','bdnf','cck_sulfated','pacap']
tissues=['Hard Palatal Mucosa','Gingival Mucosa']
ramp=pd.read_csv(args.colour_ramp,sep='\t')
original_ramp=ramp[['R','G','B']].to_numpy(dtype=np.uint8)
cmap=LinearSegmentedColormap.from_list('HOCA_original_Figure2g',original_ramp/255,N=2048)
vmax=max(6.0,float(tiles.pooled_tissue_producer_strength.max()))
norm=Normalize(vmin=0,vmax=vmax)
low_colour=ramp.iloc[0].colour_hex
regular=FontProperties(fname=fonts[False, False])
bold=FontProperties(fname=fonts[True, False])
mpl.rcParams.update({'axes.grid':False,'figure.facecolor':'none','axes.facecolor':'none','savefig.facecolor':'none','savefig.transparent':True,'pdf.fonttype':42,'svg.fonttype':'none'})
gene_origins = [(214.090805, 713.121155), (225.586807, 723.663208), (234.340805, 695.679199),
                (244.624802, 697.395142), (254.368805, 693.627197), (264.022797, 709.485168),
                (272.878784, 697.539185), (282.502777, 698.2052), (291.790771, 719.78717), (301.114777, 702.53717)]
tile_geometry = []
for mode in ['paper', 'large']:
    scale = 1 if mode == 'paper' else 576 / 154
    fig = plt.figure(figsize=(154 * scale / 72, 88 * scale / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 154)
    ax.set_ylim(88, 0)
    ax.set_axis_off()
    ax.grid(False)
    ax.text(96.442711, 12.872192, 'Merkel hormone programme score', fontproperties=regular,
            fontsize=5.8641 * scale, ha='center', va='baseline')
    ax.text(14.820297, 25.301270, 'Hard palate', fontproperties=regular, fontsize=6 * scale, va='baseline')
    ax.text(2.694305, 39.701294, 'Gingival Mucosa', fontproperties=regular, fontsize=6 * scale, va='baseline')
    for row_index, tissue in enumerate(tissues):
        for column_index, hormone in enumerate(hormones):
            tile = tiles.loc[tiles.tissue.eq(tissue) & tiles.hormone.eq(hormone)].iloc[0]
            x = 48.518005 + column_index * 9.5185
            y = 16.598999 + row_index * 15.0875
            score = tile.pooled_tissue_producer_strength
            colour = to_hex(cmap(norm(score))) if np.isfinite(score) else low_colour
            ax.add_patch(Rectangle((x, y), 9.5185, 15.0875, facecolor=colour, edgecolor='white', linewidth=0.5 * scale))
            if not np.isfinite(score):
                ax.text(x + 9.5185 / 2, y + 15.0875 / 2, '-', ha='center', va='center',
                        fontproperties=regular, fontsize=5.5 * scale, color='#777777')
            if mode == 'paper':
                tile_geometry.append({'tissue': tissue, 'hormone': hormone, 'x_pt': x, 'y_pt': y,
                                      'width_pt': 9.5185, 'height_pt': 15.0875, 'colour_hex': colour,
                                      'pooled_tissue_producer_strength': score, 'marked_no_score': not np.isfinite(score)})
    for label, (x, y) in zip(display_labels, gene_origins):
        ax.text(x - 161, y - 638, label, fontproperties=regular, fontsize=6 * scale,
                rotation=90, rotation_mode='anchor', ha='left', va='baseline')
    for index in range(10):
        x = 48.518005 + (index + 0.5) * 9.5185
        ax.plot([x, x], [46.773999, 47.614999], color='black', linewidth=0.5 * scale)
    for y in [23.341309, 38.101990]:
        ax.plot([47.352997, 48.770004], [y, y], color='black', linewidth=0.5 * scale)
    bar_x = 25.276001
    bar_y = 56.673950
    bar_width = 3.317383
    bar_height = 16.428589
    ax.imshow(original_ramp[::-1, None, :],
              extent=[bar_x, bar_x + bar_width, bar_y + bar_height, bar_y],
              interpolation='none', aspect='auto', zorder=2)
    ax.text(19.793213, 52.990112, 'Strength', fontproperties=regular, fontsize=6 * scale, va='baseline')
    for value in [0, 2, 4, 6]:
        y = bar_y + bar_height * (1 - value / vmax)
        ax.plot([bar_x + bar_width, bar_x + bar_width + 1.466], [y, y], color='black', linewidth=0.5 * scale)
        ax.text(31.367203, y + 2.982, str(value), fontproperties=regular, fontsize=6 * scale, va='baseline')
    for axis in fig.axes:
        axis.grid(False)
        assert not any(line.get_visible() for line in axis.get_xgridlines() + axis.get_ygridlines())
    suffix = '' if mode == 'paper' else '_large'
    stem = OUT / 'figures' / ('HOCA_Figure2g_Merkel_hormone_programmes' + suffix)
    fig.savefig(str(stem) + '.pdf', transparent=True, facecolor='none', edgecolor='none')
    fig.savefig(str(stem) + '.png', dpi=600, transparent=True, facecolor='none', edgecolor='none')
    fig.savefig(str(stem) + '.svg', transparent=True, facecolor='none', edgecolor='none')
    plt.close(fig)
pd.DataFrame(tile_geometry).to_csv(OUT / 'tables/current_tile_geometry_and_colours.tsv', sep='\t', index=False)
