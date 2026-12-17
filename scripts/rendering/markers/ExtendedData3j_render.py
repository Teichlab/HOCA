from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from marker_panel_plotting import draw_marker_dotplot

assert marker_plot_kind in {'umap', 'dotplot'}
plt.rcParams['font.family'] = 'Arial'

if marker_plot_kind == 'umap':
    anchors = []
    for row in palette.itertuples(index=False):
        indices = np.flatnonzero(labels.eq(row.celltype_level4).to_numpy())
        component_number, components = connected_components(graph[indices][:, indices], directed=False)
        largest_component = int(np.argmax(np.bincount(components)))
        core = indices[components == largest_component]
        component_median = np.median(coordinates[core], axis=0)
        nearest = int(core[np.argmin(np.sum((coordinates[core] - component_median) ** 2, axis=1))])
        anchors.append({
            'celltype_level4': row.celltype_level4,
            'display_label': row.umap_label,
            'cells': len(indices),
            'graph_components': int(component_number),
            'largest_component_cells': len(core),
            'anchor_cell_index': nearest,
            'anchor_cell_id': str(atlas.obs_names[nearest]),
            'anchor_x': float(coordinates[nearest, 0]),
            'anchor_y': float(coordinates[nearest, 1]),
        })
    anchors = pd.DataFrame(anchors)
    span = float(np.ptp(coordinates, axis=0).max()) * 1.08
    coordinate_center = (coordinates.max(axis=0) + coordinates.min(axis=0)) / 2
    x_limits = [float(coordinate_center[0] - span / 2), float(coordinate_center[0] + span / 2)]
    y_limits = [float(coordinate_center[1] - span / 2), float(coordinate_center[1] + span / 2)]

    formal, formal_axis = plt.subplots(figsize=(7, 7), facecolor='none')
    formal.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
    for row in palette.itertuples(index=False):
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
    formal_axis.set_aspect('equal')
    formal_axis.set_axis_off()
    formal_axis.grid(False)
    np.random.seed(100)
    adjust_text(
        formal_axis.texts,
        target_x=anchors.anchor_x.to_numpy(),
        target_y=anchors.anchor_y.to_numpy(),
        ax=formal_axis,
        expand=(1.03, 1.10),
        force_text=(0.15, 0.2),
        force_static=(0.05, 0.05),
        iter_lim=2000,
        ensure_inside_axes=True,
        prevent_crossings=False,
    )
    connector_rows = []
    for row, text in zip(anchors.itertuples(index=False), formal_axis.texts):
        label_x, label_y = text.get_position()
        displacement = np.hypot(label_x - row.anchor_x, label_y - row.anchor_y)
        color = palette.loc[palette.celltype_level4.eq(row.celltype_level4), 'text_color'].iloc[0]
        connector_rows.append({
            'celltype_level4': row.celltype_level4,
            'anchor_x': row.anchor_x,
            'anchor_y': row.anchor_y,
            'label_x': label_x,
            'label_y': label_y,
            'color': color,
            'drawn': bool(displacement > 0.03 * span),
        })
        if displacement > 0.03 * span:
            formal_axis.plot(
                [row.anchor_x, label_x],
                [row.anchor_y, label_y],
                color=color,
                linestyle='-',
                linewidth=0.4,
                alpha=0.65,
                zorder=2,
            )
    pd.DataFrame(connector_rows).to_csv(out / 'tables/companion_label_connectors.tsv', sep='\t', index=False)

    for extension in ['pdf', 'png']:
        formal.savefig(out / 'figures' / ('HOCA_ExtendedData3j_square_UMAP.' + extension), dpi=600, transparent=True, facecolor='none', edgecolor='none')
    plt.close(formal)
    exported_pdf = out / 'figures/HOCA_ExtendedData3j_square_UMAP.pdf'
    exported_png = exported_pdf.with_suffix('.png')

elif marker_plot_kind == 'dotplot':
    exported_pdf = out / 'figures/HOCA_ExtendedData3j_marker_dotplot.pdf'
    exported_png = exported_pdf.with_suffix('.png')
    draw_marker_dotplot(
        scaled_expression=scaled_expression.loc[:, gene_columns.gene],
        detection_fraction=detection_fraction.loc[:, gene_columns.gene],
        palette=palette,
        gene_columns=gene_columns,
        matrix_size_pt=(108, 78.72),
        largest_dot=40 * (5.5 / 6) ** 2,
        output=exported_pdf,
    )
