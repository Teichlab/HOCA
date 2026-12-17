from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from marker_panel_plotting import draw_marker_dotplot

assert marker_plot_kind in {'umap', 'dotplot'}
plt.rcParams['font.family'] = 'Arial'

if marker_plot_kind == 'umap':
    anchors = []
    plot_xy = display_coordinates if inputs['code'] == 'H11' else coordinates
    for row in palette.itertuples(index=False):
        positions = np.flatnonzero(labels.eq(row.celltype_level4).to_numpy())
        number, components = connected_components(graph[positions][:,positions], directed=False)
        core = positions[components == np.argmax(np.bincount(components))]
        median = np.median(plot_xy[core],axis=0)
        nearest = int(core[np.argmin(np.sum((plot_xy[core]-median)**2,axis=1))])
        anchors.append({'celltype_level4':row.celltype_level4,'display_label':row.umap_label,
                        'anchor_cell_id':str(atlas.obs_names[nearest]),'anchor_x':float(plot_xy[nearest,0]),
                        'anchor_y':float(plot_xy[nearest,1]),'cells':len(positions),
                        'largest_component_cells':len(core)})
    anchors = pd.DataFrame(anchors)
    span = float(np.ptp(plot_xy,axis=0).max())*1.08
    center = (plot_xy.max(axis=0)+plot_xy.min(axis=0))/2
    x_limits = [float(center[0]-span/2),float(center[0]+span/2)]
    y_limits = [float(center[1]-span/2),float(center[1]+span/2)]

    formal, formal_axis = plt.subplots(figsize=(7, 7), facecolor='none')
    formal.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
    for row in palette.assign(cells=palette.celltype_level4.map(cell_counts)).sort_values('cells', ascending=False, kind='stable').itertuples(index=False):
        selection = labels.eq(row.celltype_level4).to_numpy()
        formal_axis.scatter(coordinates[selection, 0], coordinates[selection, 1], s=1.0,
                            c=row.point_color, alpha=1.0, edgecolors='none', rasterized=True)
    for row in anchors.itertuples(index=False):
        color = palette.loc[palette.celltype_level4.eq(row.celltype_level4), 'text_color'].iloc[0]
        formal_axis.text(row.anchor_x, row.anchor_y, textwrap.fill(row.celltype_level4, width=24, break_long_words=False, break_on_hyphens=False), fontsize=12, weight='bold',
                         ha='center', va='center', color=color,
                         path_effects=[path_effects.withStroke(linewidth=0.75, foreground='white')])
    formal_axis.set_xlim(x_limits)
    formal_axis.set_ylim(y_limits)
    formal_axis.invert_xaxis()
    formal_axis.invert_yaxis()
    formal_axis.set_aspect('equal')
    formal_axis.set_axis_off()
    formal_axis.grid(False)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hoca_umap_layout_compact_labels import separate_umap_labels
    companion_axes_positions = [(axis, axis.get_position().bounds) for axis in formal.axes]
    formal_layout = separate_umap_labels(
        formal_axis, list(formal_axis.texts), anchors[['anchor_x','anchor_y']].to_numpy(), max_shift_pixels=12,
    )
    for fixed_axis,position in companion_axes_positions:
        fixed_axis.set_position(position)
    for extension in ['pdf', 'png']:
        formal.savefig(out / 'figures' / ('HOCA_ExtendedData3g_square_UMAP.' + extension), dpi=600, transparent=True, facecolor='none', edgecolor='none')
    plt.close(formal)
    exported_pdf = out / 'figures/HOCA_ExtendedData3g_square_UMAP.pdf'
    exported_png = exported_pdf.with_suffix('.png')

elif marker_plot_kind == 'dotplot':
    exported_pdf = out / 'figures/HOCA_ExtendedData3g_marker_dotplot.pdf'
    exported_png = exported_pdf.with_suffix('.png')
    draw_marker_dotplot(
        scaled_expression=scaled_expression.loc[:, gene_columns.gene],
        detection_fraction=detection_fraction.loc[:, gene_columns.gene],
        palette=palette,
        gene_columns=gene_columns,
        matrix_size_pt=(176.8576, 146),
        largest_dot=40 * (5.5 / 6) ** 2,
        output=exported_pdf,
    )
