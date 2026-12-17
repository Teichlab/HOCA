from pathlib import Path
import hashlib
import textwrap

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from adjustText import adjust_text
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import colors, font_manager
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox

import hoca_current_io as hoca_io
from lineage_umap_labels import place_labels


def load_arial_fonts(repo_root: Path):
    for font_name in ["Arial.TTF", "Arialbd.TTF", "Ariali.TTF", "Arialbi.TTF"]:
        font_path = hoca_io.font_file(font_name)
        if Path(font_path).is_file():
            font_manager.fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.grid": False,
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.transparent": True,
        }
    )


def compute_raw_lineage_markers(h5ad_path: Path, record: dict, asset_root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    genes = list(record["display_genes"])
    row_order = list(record["row_order"])
    with h5py.File(h5ad_path, "r") as handle:
        obs = read_elem(handle["obs"])
        var = read_elem(handle["var"])
        labels = obs["celltype_level4"].astype(str).to_numpy()
        if "gene_symbol" in var.columns:
            gene_index = pd.Index(var["gene_symbol"].astype(str))
        elif "feature_name" in var.columns:
            gene_index = pd.Index(var["feature_name"].astype(str))
        else:
            gene_index = pd.Index(var.index.astype(str))
        positions = gene_index.get_indexer(genes)
        assert (positions >= 0).all(), f"{record['code']}: missing genes in H5AD"
        codes = pd.Index(row_order).get_indexer(labels)
        assert (codes >= 0).all(), f"{record['code']}: unmapped celltype_level4 labels"
        n_obs = len(obs)
        n_vars = len(var)
        X = handle["X"]
        indptr = X["indptr"][:]
        expr_sum = np.zeros((len(row_order), len(genes)), dtype=np.float64)
        det_sum = np.zeros((len(row_order), len(genes)), dtype=np.float64)
        n_per_label = np.bincount(codes, minlength=len(row_order)).astype(np.float64)
        assert (n_per_label > 0).all()
        for start in range(0, n_obs, 40000):
            stop = min(start + 40000, n_obs)
            left, right = int(indptr[start]), int(indptr[stop])
            raw_vals = X["data"][left:right]
            assert np.isfinite(raw_vals).all() and (raw_vals >= 0).all()
            assert np.equal(raw_vals, np.floor(raw_vals)).all()
            block = sparse.csr_matrix(
                (raw_vals, X["indices"][left:right], indptr[start : stop + 1] - left),
                shape=(stop - start, n_vars),
            )
            totals = np.asarray(block.sum(axis=1), dtype=np.float64).ravel()
            assert (totals > 0).all()
            sub = block[:, positions].toarray().astype(np.float64)
            log_expr = np.log1p(sub * (10000.0 / totals)[:, None])
            c_blk = codes[start:stop]
            np.add.at(expr_sum, c_blk, log_expr)
            np.add.at(det_sum, c_blk, (sub > 0).astype(np.float64))

    means = pd.DataFrame(expr_sum / n_per_label[:, None], index=row_order, columns=genes)
    fractions = pd.DataFrame(det_sum / n_per_label[:, None], index=row_order, columns=genes)
    span = means.max(axis=0) - means.min(axis=0)
    scaled = (means - means.min(axis=0)).div(span.replace(0, np.nan), axis=1).fillna(0.0)

    ref_means = pd.read_csv(asset_root / record["mean"], sep="\t", index_col=0)
    ref_fracs = pd.read_csv(asset_root / record["fraction"], sep="\t", index_col=0)
    ref_scaled = pd.read_csv(asset_root / record["scaled"], sep="\t", index_col=0)
    for key, frame in [("mean", ref_means), ("fraction", ref_fracs), ("scaled", ref_scaled)]:
        assert hashlib.sha256(frame.to_numpy().tobytes()).hexdigest() == record["numeric_hashes"][key]
    np.testing.assert_allclose(means.to_numpy(), ref_means.loc[row_order, genes].to_numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(fractions.to_numpy(), ref_fracs.loc[row_order, genes].to_numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(scaled.to_numpy(), ref_scaled.loc[row_order, genes].to_numpy(), rtol=1e-6, atol=1e-6)

    means.to_csv(out_dir / "mean_expression.tsv", sep="\t")
    fractions.to_csv(out_dir / "detection_fraction.tsv", sep="\t")
    scaled.to_csv(out_dir / "scaled_mean_expression.tsv", sep="\t")
    return means, fractions, scaled


def _separate_healthy_labels(axis, texts, anchors):
    figure = axis.figure
    renderer = figure.canvas.get_renderer()
    for _ in range(12):
        boxes = [text.get_window_extent(renderer) for text in texts]
        collisions = [
            sum((box.overlaps(other) for j, other in enumerate(boxes) if j != i))
            for i, box in enumerate(boxes)
        ]
        if not any(collisions):
            break
        i = int(np.argmax(collisions))
        text = texts[i]
        box = boxes[i]
        position = axis.transData.transform(text.get_position())
        anchor = axis.transData.transform([anchors[i]["anchor_x"], anchors[i]["anchor_y"]])
        candidates = [position]
        for radius in range(8, 105, 8):
            for theta in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                candidates.append(
                    anchor + radius * figure.dpi / 72 * np.array([np.cos(theta), np.sin(theta)])
                )
        scored = []
        for candidate in candidates:
            trial = box.translated(*candidate - position)
            outside_area = (
                max(0, axis.bbox.x0 - trial.x0)
                + max(0, trial.x1 - axis.bbox.x1)
                + max(0, axis.bbox.y0 - trial.y0)
                + max(0, trial.y1 - axis.bbox.y1)
            )
            count = 0
            area = 0.0
            for j, other in enumerate(boxes):
                if j == i:
                    continue
                intersection = Bbox.intersection(trial, other)
                if intersection is not None and intersection.width > 0 and intersection.height > 0:
                    count += 1
                    area += intersection.width * intersection.height
            distance = np.linalg.norm(candidate - anchor) * 72 / figure.dpi
            score = outside_area * 1e12 + count * 1e9 + area * 1e5 + distance ** 2
            scored.append((score, candidate))
        _, candidate = min(scored, key=lambda item: item[0])
        text.set_position(axis.transData.inverted().transform(candidate))
        figure.canvas.draw()


def plot_healthy_lineage_umap(h5ad_path: Path, entry: dict, out_dir: Path, data_root: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    code = entry["code"]
    with h5py.File(h5ad_path, "r") as handle:
        obs = read_elem(handle["obs"])
        xy = np.asarray(read_elem(handle["obsm/X_umap"]))
        graph = read_elem(handle["obsp/scvi_neighbors_connectivities"]).tocsr()
    labels = obs["celltype_level4"].astype(str)
    categories = obs["celltype_level4"].cat.categories.astype(str).tolist()
    palette = entry["point_colors"]
    text_palette = entry["text_colors"]
    if entry.get("display_source"):
        display_embedding = np.load(data_root / entry["display_source"])
        assert np.array_equal(display_embedding["cell_ids"].astype(str), obs.index.astype(str))
        xy = display_embedding["display_coordinates"].copy()
    assert np.isfinite(xy).all() and xy.shape == (len(obs), 2)
    assert set(labels).issubset(palette)
    draw = np.random.default_rng(100).permutation(len(obs))
    if entry["draw_order"] == "random100_largest_first":
        counts = labels.value_counts()
        draw = draw[np.argsort(-labels.iloc[draw].map(counts).to_numpy(), kind="stable")]
    figure, axis = plt.subplots(figsize=(7, 7), dpi=150, facecolor="none")
    figure.subplots_adjust(left=0.035, right=0.965, bottom=0.035, top=0.965)
    axis.set_box_aspect(1)
    point_size = 24.0 if code == "H11" else 6.0
    points = axis.scatter(
        xy[draw, 0],
        xy[draw, 1],
        c=labels.iloc[draw].map(palette),
        s=point_size,
        alpha=1.0,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    span = np.ptp(xy, axis=0)
    padding = entry["margin"]
    axis.set_xlim(xy[:, 0].min() - padding * span[0], xy[:, 0].max() + padding * span[0])
    axis.set_ylim(xy[:, 1].min() - padding * span[1], xy[:, 1].max() + padding * span[1])
    if entry["reverse_axes"]:
        axis.invert_xaxis()
        axis.invert_yaxis()
    axis.set_aspect("auto")
    axis.set_axis_off()
    axis.grid(False)
    axis.patch.set_alpha(0)
    texts, anchors = [], []
    for label in categories:
        indices = np.flatnonzero(labels.eq(label).to_numpy())
        if not len(indices):
            continue
        _, component = connected_components(graph[indices][:, indices], directed=False)
        largest = indices[component == np.argmax(np.bincount(component))]
        middle = np.median(xy[largest], axis=0)
        anchor = largest[np.argmin(np.sum((xy[largest] - middle) ** 2, axis=1))]
        label_text = textwrap.fill(
            entry["display_labels"][label],
            width=24,
            break_long_words=False,
            break_on_hyphens=False,
        )
        position = xy[anchor].copy()
        if len(indices) <= 500:
            anchor_pixel = axis.transData.transform(position)
            vertical = -16 if anchor_pixel[1] > axis.bbox.y1 - 55 else 16
            position = axis.transData.inverted().transform(
                anchor_pixel + np.array([0, vertical]) * figure.dpi / 72
            )
        texts.append(
            axis.text(
                *position,
                label_text,
                color=text_palette[label],
                fontsize=12,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=5,
            )
        )
        anchors.append(
            {
                "celltype_level4": label,
                "anchor_x": float(xy[anchor, 0]),
                "anchor_y": float(xy[anchor, 1]),
            }
        )
    np.random.seed(100)
    _, label_arrows = adjust_text(
        texts,
        x=[a["anchor_x"] for a in anchors],
        y=[a["anchor_y"] for a in anchors],
        target_x=[a["anchor_x"] for a in anchors],
        target_y=[a["anchor_y"] for a in anchors],
        ax=axis,
        expand=(1.04, 1.08),
        force_text=(0.2, 0.3),
        force_static=(0.1, 0.2),
        force_pull=(0.015, 0.015),
        max_move=(7, 7),
        iter_lim=1000,
        ensure_inside_axes=True,
        prevent_crossings=True,
        min_arrow_len=6,
        arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.4, "zorder": 3},
    )
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    _separate_healthy_labels(axis, texts, anchors)
    for arrow in label_arrows:
        arrow.remove()
    boxes = [text.get_window_extent(renderer) for text in texts]
    for text, box, anchor_record in zip(texts, boxes, anchors):
        point = axis.transData.transform([anchor_record["anchor_x"], anchor_record["anchor_y"]])
        if box.contains(*point):
            continue
        closest = np.array([np.clip(point[0], box.x0, box.x1), np.clip(point[1], box.y0, box.y1)])
        if np.linalg.norm(closest - point) < 5 * figure.dpi / 72:
            continue
        end = axis.transData.inverted().transform(closest)
        axis.plot(
            [anchor_record["anchor_x"], end[0]],
            [anchor_record["anchor_y"], end[1]],
            color=text_palette[anchor_record["celltype_level4"]],
            linewidth=0.45,
            zorder=3,
        )
    for text in texts:
        x, y = text.get_position()
        axis.text(
            x,
            y,
            text.get_text(),
            color="white",
            fontsize=12,
            fontweight="bold",
            ha=text.get_ha(),
            va=text.get_va(),
            path_effects=[pe.withStroke(linewidth=0.8, foreground="white")],
            zorder=4,
        )
    for ax in figure.axes:
        ax.grid(False)
        ax.patch.set_alpha(0)
    np.testing.assert_array_equal(np.asarray(points.get_offsets()), xy[draw])
    png_path = out_dir / f"{code}_UMAP.png"
    figure.savefig(out_dir / f"{code}_UMAP.pdf", dpi=600, transparent=True)
    figure.savefig(png_path, dpi=300, transparent=True)
    plt.close(figure)
    hoca_io.show_figure(str(png_path), width=650)


def plot_joint_lineage_umap(h5ad_path: Path, record: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    code = record["code"]
    with h5py.File(h5ad_path, "r") as atlas:
        labels = read_elem(atlas["obs/celltype_level4"])
        values = np.asarray(labels).astype(str)
        coordinates = atlas["obsm/X_umap"][:]
        graph = read_elem(atlas["obsp"][record["graph_key"]]).tocsr()
    assert len(coordinates) == record["cells"]
    assert hashlib.sha256(coordinates.tobytes()).hexdigest() == record["coordinates_sha256"]
    assert hashlib.sha256("\0".join(values).encode()).hexdigest() == record["labels_sha256"]
    order = [str(label) for label in labels.categories if np.any(values == str(label))]
    colours = record["point_palette"]
    text_colours = record["text_palette"]
    assert set(values) <= set(colours)
    figure, axis = plt.subplots(figsize=(7, 7), dpi=150, facecolor="none")
    figure.subplots_adjust(left=0.035, right=0.965, bottom=0.035, top=0.965)
    draw = np.random.default_rng(100).permutation(len(coordinates))
    rgb = np.asarray([to_rgb(colours[label]) for label in values])
    axis.scatter(
        coordinates[draw, 0],
        coordinates[draw, 1],
        c=rgb[draw],
        s=6.0,
        alpha=1.0,
        linewidths=0,
        rasterized=True,
    )
    coord_min = coordinates.min(axis=0)
    coord_max = coordinates.max(axis=0)
    coord_range = coord_max - coord_min
    axis.set_xlim(coord_min[0] - 0.05 * coord_range[0], coord_max[0] + 0.05 * coord_range[0])
    axis.set_ylim(coord_min[1] - 0.05 * coord_range[1], coord_max[1] + 0.05 * coord_range[1])
    axis.set_box_aspect(1)
    axis.set_aspect("auto")
    axis.set_axis_off()
    axis.grid(False)
    axis.patch.set_alpha(0)
    texts, anchors, counts = [], [], []
    for label in order:
        members = np.flatnonzero(values == label)
        _, components = connected_components(graph[members][:, members], directed=False)
        core = members[components == np.argmax(np.bincount(components))]
        centre = np.median(coordinates[core], axis=0)
        nearest = core[np.argmin(np.sum((coordinates[core] - centre) ** 2, axis=1))]
        anchor = coordinates[nearest].copy()
        initial = anchor.copy()
        projected_size = np.ptp(axis.transData.transform(coordinates[core]), axis=0)
        if len(members) < 500 or projected_size.max() < 100 or projected_size.min() < 30:
            pixel = axis.transData.transform(anchor)
            direction = 1 if pixel[1] + 55 < axis.bbox.y1 else -1
            initial = axis.transData.inverted().transform(pixel + [0, direction * 38])
        texts.append(
            axis.text(
                *initial,
                record["display_labels"][label],
                fontsize=12,
                fontweight="bold",
                color=text_colours[label],
                ha="center",
                va="center",
                linespacing=1.0,
                zorder=8,
            )
        )
        anchors.append(anchor)
        counts.append(len(members))
    anchors = np.asarray(anchors)
    place_labels(axis, texts, anchors)
    for label, text, anchor, count in zip(order, texts, anchors, counts):
        position = np.asarray(text.get_position())
        distance = np.linalg.norm(axis.transData.transform(position) - axis.transData.transform(anchor))
        axis.text(
            *position,
            text.get_text(),
            fontsize=12,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            linespacing=1.0,
            path_effects=[pe.withStroke(linewidth=0.8, foreground="white")],
            zorder=7,
        )
        if distance > 12 or count < 500:
            axis.annotate(
                "",
                xy=anchor,
                xytext=position,
                arrowprops={
                    "arrowstyle": "-",
                    "color": text_colours[label],
                    "lw": 0.5,
                    "shrinkA": 6,
                    "shrinkB": 3,
                },
                zorder=6,
            )
    png_path = out_dir / f"{code}_UMAP.png"
    figure.savefig(out_dir / f"{code}_UMAP.pdf", dpi=600, transparent=True)
    figure.savefig(png_path, dpi=300, transparent=True)
    plt.close(figure)
    hoca_io.show_figure(str(png_path), width=650)


def _format_row_label(label: str, short_labels: dict) -> str:
    text = short_labels.get(label, label).replace("\n", " ")
    if text.startswith("Salivary epithelial cell "):
        text = "Sal. epi. " + text[len("Salivary epithelial cell ") :]
    return text


def _measure_text_pt(text: str, fontsize: float, italic: bool = False) -> float:
    prop = font_manager.FontProperties(family="Arial", style="italic" if italic else "normal")
    return float(TextPath((0, 0), text, size=fontsize, prop=prop).get_extents().width)


def plot_grouped_marker_dotplot_v3(
    record: dict,
    short_labels: dict,
    fractions: pd.DataFrame,
    scaled: pd.DataFrame,
    out_dir: Path,
    title: str,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    code = record["code"]
    row_order = list(record["row_order"])
    row_labels = [_format_row_label(label, short_labels) for label in row_order]

    blocks = record["blocks"]
    comp_key = "Competing identity context"
    ordered_items = []
    if comp_key in blocks and len(blocks[comp_key]) > 0:
        ordered_items.append((comp_key, list(blocks[comp_key])))
    for owner, block_genes in blocks.items():
        if owner != comp_key:
            ordered_items.append((owner, list(block_genes)))

    block_gap = 0.28
    divider_gap = 1.25
    genes_ordered, x_pos, owners, block_edges = [], [], [], []
    divider_x = None
    pos = 0.0
    for idx, (owner, block_genes) in enumerate(ordered_items):
        start = pos
        end = pos + len(block_genes)
        block_edges.append((owner, start, end))
        for j, gene in enumerate(block_genes):
            genes_ordered.append(gene)
            x_pos.append(pos + j + 0.5)
            owners.append(owner)
        if idx < len(ordered_items) - 1:
            if owner == comp_key:
                divider_x = end + 0.5 * divider_gap
                pos = end + divider_gap
            else:
                pos = end + block_gap
        else:
            pos = end

    assert set(genes_ordered) == set(record["display_genes"])
    x_pos = np.asarray(x_pos, dtype=float)

    col_pitch_pt = 11.5
    row_pitch_pt = 13.5
    max_dot_diam = 9.2
    largest_dot_area = max_dot_diam ** 2
    y_fs = 8.8
    x_fs = 8.0

    mat_w = max(pos * col_pitch_pt, 160.0)
    mat_h = len(row_order) * row_pitch_pt
    left_pad = max(_measure_text_pt(lbl, y_fs) for lbl in row_labels) + 18.0
    right_pad = 16.0
    top_pad = 42.0
    bottom_pad = max(_measure_text_pt(g, x_fs, italic=True) for g in genes_ordered) * np.sin(np.deg2rad(52.0)) + 20.0

    fig_w_pt = max(left_pad + mat_w + right_pad, 430.0)
    fig_h_pt = top_pad + mat_h + bottom_pad
    fig = plt.figure(figsize=(fig_w_pt / 72.0, fig_h_pt / 72.0), facecolor="none")

    ax_x0 = left_pad / fig_w_pt
    ax_y0 = bottom_pad / fig_h_pt
    ax_w = mat_w / fig_w_pt
    ax_h = mat_h / fig_h_pt
    ax = fig.add_axes([ax_x0, ax_y0, ax_w, ax_h], facecolor="none")

    areas = fractions.loc[row_order, genes_ordered].to_numpy().ravel() * largest_dot_area
    cvals = scaled.loc[row_order, genes_ordered].to_numpy().ravel()
    ax.scatter(
        np.tile(x_pos, len(row_order)),
        np.repeat(np.arange(len(row_order)) + 0.5, len(genes_ordered)),
        s=areas,
        c=cvals,
        cmap="Reds",
        vmin=0.0,
        vmax=1.0,
        edgecolors="#D0D0D0",
        linewidths=0.25,
        clip_on=False,
    )
    for owner, start, end in block_edges:
        is_comp = owner == comp_key
        ax.add_patch(
            Rectangle(
                (start, 0.0),
                end - start,
                len(row_order),
                fill=False,
                edgecolor="#B8B8B8" if is_comp else "#D6D6D6",
                linewidth=0.55 if is_comp else 0.45,
                clip_on=False,
            )
        )
    if divider_x is not None:
        ax.add_line(
            Line2D(
                [divider_x, divider_x],
                [-0.3, len(row_order) + 0.5],
                color="#7A7A7A",
                linewidth=0.9,
                linestyle="-",
                clip_on=False,
            )
        )
    ax.set_xlim(0.0, pos)
    ax.set_ylim(len(row_order), 0.0)
    ax.set_yticks(np.arange(len(row_order)) + 0.5, row_labels, fontsize=y_fs)
    ax.set_xticks(x_pos, genes_ordered, fontsize=x_fs, rotation=52, ha="right", rotation_mode="anchor")
    for txt_obj, raw_lbl in zip(ax.get_yticklabels(), row_order):
        txt_obj.set_color(record["text_palette"][raw_lbl])
    for txt_obj, owner in zip(ax.get_xticklabels(), owners):
        txt_obj.set_fontstyle("italic")
        txt_obj.set_color("#4A4A4A" if owner == comp_key else record["text_palette"].get(owner, "#4A4A4A"))
    ax.tick_params(axis="y", length=0, pad=3.5)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.spines[:].set_visible(False)
    ax.grid(False)

    fig.text(
        10.0 / fig_w_pt,
        1.0 - 15.0 / fig_h_pt,
        title,
        fontsize=10.0,
        fontweight="bold",
        color="#222222",
        ha="left",
        va="center",
    )

    leg_w = 240.0
    leg_h = 26.0
    leg_x0 = fig_w_pt - leg_w - 8.0
    leg_y0 = 4.0
    leg_ax = fig.add_axes(
        [leg_x0 / fig_w_pt, (fig_h_pt - (leg_y0 + leg_h)) / fig_h_pt, leg_w / fig_w_pt, leg_h / fig_h_pt],
        facecolor="none",
    )
    leg_ax.set_xlim(0, leg_w)
    leg_ax.set_ylim(leg_h, 0)
    leg_ax.set_axis_off()
    leg_ax.text(42.0, 12.0, "Cells (%)", fontsize=7.5, color="#222222", ha="right", va="center")
    dot_xs = [56.0, 77.0, 100.0]
    dot_fracs = np.array([0.25, 0.50, 1.00])
    leg_ax.scatter(
        dot_xs,
        [8.5, 8.5, 8.5],
        s=dot_fracs * largest_dot_area,
        color="#777777",
        edgecolors="#CCCCCC",
        linewidths=0.3,
        clip_on=False,
    )
    for dx, lbl in zip(dot_xs, ["25%", "50%", "100%"]):
        leg_ax.text(dx, 20.5, lbl, fontsize=6.8, color="#222222", ha="center", va="center")
    leg_ax.text(174.0, 8.0, "Mean expr.", fontsize=7.5, color="#222222", ha="right", va="center")
    leg_ax.text(174.0, 17.5, "(gene-scaled)", fontsize=6.6, color="#444444", ha="right", va="center")
    cb_w, cb_h = 54.0, 7.0
    cb_ax = fig.add_axes(
        [
            (leg_x0 + 180.0) / fig_w_pt,
            (fig_h_pt - (leg_y0 + 4.5 + cb_h)) / fig_h_pt,
            cb_w / fig_w_pt,
            cb_h / fig_h_pt,
        ],
        facecolor="none",
    )
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="Reds"),
        cax=cb_ax,
        orientation="horizontal",
        ticks=[],
    )
    cbar.outline.set_edgecolor("#CCCCCC")
    cbar.outline.set_linewidth(0.4)
    leg_ax.text(180.0, 20.5, "0", fontsize=6.8, color="#222222", ha="center", va="center")
    leg_ax.text(180.0 + cb_w, 20.5, "1", fontsize=6.8, color="#222222", ha="center", va="center")

    png_path = out_dir / f"{code}_grouped_dotplot_v3.png"
    fig.savefig(out_dir / f"{code}_grouped_dotplot_v3.pdf", dpi=600, transparent=True)
    fig.savefig(png_path, dpi=300, transparent=True)
    plt.close(fig)
    hoca_io.show_figure(str(png_path), width=min(1000, int(fig_w_pt * 1.35)))
