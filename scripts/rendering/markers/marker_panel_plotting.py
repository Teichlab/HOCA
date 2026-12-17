import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


def draw_marker_dotplot(
    scaled_expression,
    detection_fraction,
    palette,
    gene_columns,
    matrix_size_pt,
    largest_dot,
    output,
):
    row_order = palette.celltype_level4.tolist()
    means = scaled_expression.reindex(index=row_order)
    fractions = detection_fraction.reindex(index=row_order)
    assert means.columns.tolist() == gene_columns.gene.tolist()
    assert fractions.columns.tolist() == gene_columns.gene.tolist()
    assert means.notna().all().all() and fractions.notna().all().all()
    assert means.ge(0).all().all() and means.le(1).all().all()
    assert fractions.ge(0).all().all() and fractions.le(1).all().all()

    left_pt = max(len(line) for name in palette.display_label for line in name.split('\n')) * 3 + 8
    bottom_pt = max(len(gene) for gene in gene_columns.gene) * 2.3 + 12
    width_pt = left_pt + matrix_size_pt[0] + 8
    height_pt = bottom_pt + matrix_size_pt[1] + 29
    figure = plt.figure(figsize=(width_pt / 72, height_pt / 72), facecolor='none')
    axis = figure.add_axes([
        left_pt / width_pt,
        bottom_pt / height_pt,
        matrix_size_pt[0] / width_pt,
        matrix_size_pt[1] / height_pt,
    ])
    x = np.tile(np.arange(len(gene_columns)) + 0.5, len(row_order))
    y = np.repeat(np.arange(len(row_order)) + 0.5, len(gene_columns))
    areas = largest_dot * fractions.to_numpy().ravel()
    dots = axis.scatter(
        x, y, s=areas, c=means.to_numpy().ravel(),
        cmap='Reds', vmin=0, vmax=1, edgecolors='none', linewidths=0,
    )
    axis.set_xlim(0, len(gene_columns))
    axis.set_ylim(len(row_order), 0)
    axis.set_xticks(np.arange(len(gene_columns)) + 0.5, gene_columns.gene)
    axis.set_yticks(np.arange(len(row_order)) + 0.5, palette.display_label)
    axis.tick_params(length=0, pad=1.1, labelsize=5.5)
    for label, color in zip(axis.get_xticklabels(), gene_columns.color):
        label.set(rotation=45, ha='right', rotation_mode='anchor', color=color,
                  fontfamily='Arial', fontstyle='italic')
    for label, color in zip(axis.get_yticklabels(), palette.text_color):
        label.set(color=color, fontfamily='Arial', linespacing=1.0)
    axis.spines[:].set_visible(False)

    legend_left = max(0, width_pt - 134)
    legend = figure.add_axes([
        legend_left / width_pt, (height_pt - 16) / height_pt,
        131 / width_pt, 14 / height_pt,
    ])
    legend.set(xlim=(0, 131), ylim=(0, 14))
    legend.set_axis_off()
    legend.text(0, 10, 'Cells (%)', fontsize=5.5, va='center', fontfamily='Arial')
    legend_fractions = np.array([0.25, 0.5, 1.0])
    legend.scatter([38, 51, 64], [10, 10, 10], s=largest_dot * legend_fractions,
                   c='#555555', edgecolors='none')
    for x, fraction in zip([38, 51, 64], legend_fractions):
        legend.text(x, 1.1, f'{fraction:.0%}', fontsize=5.5,
                    ha='center', va='bottom', fontfamily='Arial')
    legend.text(74, 11, 'Mean expr.', fontsize=5.5, va='center', fontfamily='Arial')
    legend.text(74, 4.8, '(gene-scaled)', fontsize=5.5, va='center', fontfamily='Arial')
    color_axis = figure.add_axes([
        (legend_left + 112) / width_pt, (height_pt - 7.8) / height_pt,
        19 / width_pt, 3.5 / height_pt,
    ])
    colorbar = figure.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap='Reds'),
        cax=color_axis, orientation='horizontal', ticks=[0, 1],
    )
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=5.5, length=0, pad=0.6)
    for item in figure.axes:
        item.grid(False)
        item.patch.set_alpha(0)
    figure.canvas.draw()
    np.testing.assert_array_equal(dots.get_sizes(), areas)
    np.testing.assert_allclose(
        dots.get_facecolors(), mpl.colormaps['Reds'](means.to_numpy().ravel()),
    )
    for extension in ['pdf', 'png']:
        figure.savefig(output.with_suffix('.' + extension), dpi=600,
                       transparent=True, facecolor='none', edgecolor='none')
    plt.close(figure)
