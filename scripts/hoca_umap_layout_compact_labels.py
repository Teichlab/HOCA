import re
import numpy as np
from adjustText import adjust_text


def _initial_umap_label_positions(axis, texts, targets, max_shift_pixels=12):
    figure = axis.figure
    axis.set_box_aspect(1)
    figure.subplots_adjust(left=0.035, right=0.965, bottom=0.035, top=0.965)
    figure.canvas.draw()
    targets = np.asarray(targets, dtype=float).reshape(-1, 2)
    assert len(texts) == len(targets)
    if not len(texts):
        return dict(overlap_pairs=[], outside_labels=[], text_positions=[], original_targets=[], maximum_shift_pt=0.0)
    for text, target in zip(texts, targets):
        text.set_position(target)
        fraction = axis.transAxes.inverted().transform(axis.transData.transform(target))
        text.set_ha('left' if fraction[0] < 0.18 else 'right' if fraction[0] > 0.82 else 'center')
        text.set_va('bottom' if fraction[1] < 0.08 else 'top' if fraction[1] > 0.92 else 'center')
    np.random.seed(100)
    adjust_text(
        texts,
        ax=axis,
        force_text=(0.04, 0.06),
        force_static=(0.0, 0.0),
        force_pull=(0.4, 0.4),
        force_explode=(0.0, 0.0),
        explode_radius=0,
        max_move=(1, 1),
        expand=(1.0, 1.04),
        ensure_inside_axes=False,
        prevent_crossings=False,
        iter_lim=80,
    )
    limit = min(float(max_shift_pixels), 12.0) * figure.dpi / 100.0
    distances = []
    for text, target in zip(texts, targets):
        target_pixels = axis.transData.transform(target)
        shift = axis.transData.transform(text.get_position()) - target_pixels
        shift /= max(1.0, np.linalg.norm(shift) / max(limit, 1e-9))
        text.set_position(axis.transData.inverted().transform(target_pixels + shift))
        fraction = axis.transAxes.inverted().transform(target_pixels)
        text.set_ha('left' if fraction[0] < 0.18 else 'right' if fraction[0] > 0.82 else 'center')
        text.set_va('bottom' if fraction[1] < 0.08 else 'top' if fraction[1] > 0.92 else 'center')
        distances.append(float(np.linalg.norm(shift) * 72.0 / figure.dpi))
    figure.canvas.draw()
    boxes = [text.get_window_extent(figure.canvas.get_renderer()) for text in texts]
    for text, box in zip(texts, boxes):
        if box.x0 < 2:
            text.set_ha('left')
        elif box.x1 > figure.bbox.width - 2:
            text.set_ha('right')
        if box.y0 < 2:
            text.set_va('bottom')
        elif box.y1 > figure.bbox.height - 2:
            text.set_va('top')
    figure.canvas.draw()
    boxes = [text.get_window_extent(figure.canvas.get_renderer()) for text in texts]
    outside = [text.get_text() for text, box in zip(texts, boxes)
        if box.x0 < 2 or box.y0 < 2 or box.x1 > figure.bbox.width - 2 or box.y1 > figure.bbox.height - 2]
    overlaps = [(texts[i].get_text(), texts[j].get_text()) for i in range(len(boxes))
        for j in range(i + 1, len(boxes)) if boxes[i].overlaps(boxes[j])]
    assert max(distances) <= 8.640001
    return dict(overlap_pairs=overlaps, outside_labels=outside,
        text_positions=[list(map(float, text.get_position())) for text in texts],
        original_targets=targets.tolist(), maximum_shift_pt=max(distances), connector_lines=0)

import textwrap


def overlap_cost(bounds, others):
    width = np.maximum(0, np.minimum(bounds[:, None, 2], others[None, :, 2] + 3) -
                       np.maximum(bounds[:, None, 0], others[None, :, 0] - 3))
    height = np.maximum(0, np.minimum(bounds[:, None, 3], others[None, :, 3] + 3) -
                        np.maximum(bounds[:, None, 1], others[None, :, 1] - 3))
    areas = width * height
    return np.count_nonzero(areas, axis=1) * 1e6 + areas.sum(axis=1) * 1e3


def separate_umap_labels(axis, texts, targets, max_shift_pixels=12, node_label_fontsize=None):
    for text in texts:
        text.set_linespacing(1.05)
    numeric_nodes = bool(texts) and all(re.fullmatch(r'[\d,._ -]+', text.get_text()) for text in texts)
    if numeric_nodes and node_label_fontsize is not None:
        for text in texts:
            text.set_fontsize(node_label_fontsize)
    baseline = _initial_umap_label_positions(axis, texts, targets, max_shift_pixels=max_shift_pixels)
    if not texts or not baseline['overlap_pairs']:
        return dict(baseline, baseline_overlap_pairs=baseline['overlap_pairs'], alignment_optimization=True)
    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    initial_states = [(text.get_position(), text.get_ha(), text.get_va(), text.get_text()) for text in texts]
    targets = np.asarray(targets, dtype=float).reshape(-1, 2)
    target_pixels = axis.transData.transform(targets)
    limit = min(float(max_shift_pixels), 12.0) * figure.dpi / 100.0
    angles = np.arange(16) * (2 * np.pi / 16)
    offsets = np.vstack([np.zeros((1, 2)),
                         np.column_stack([np.cos(angles), np.sin(angles)]) * limit / 2,
                         np.column_stack([np.cos(angles), np.sin(angles)]) * limit])
    alignments = [(ha, va) for ha in ['center', 'left', 'right'] for va in ['center', 'bottom', 'top']]
    boxes = np.array([[text.get_window_extent(renderer).x0, text.get_window_extent(renderer).y0,
                       text.get_window_extent(renderer).x1, text.get_window_extent(renderer).y1] for text in texts])
    candidate_boxes = []
    candidate_points = []
    candidate_alignment = []
    candidate_penalties = []
    for i, text in enumerate(texts):
        points = []
        bounds = []
        choices = []
        initial_offset = axis.transData.transform(text.get_position()) - target_pixels[i]
        label_offsets = np.vstack([offsets, initial_offset])
        original_text = text.get_text()
        plain = ' '.join(original_text.split())
        variants = [original_text]
        if len(plain) > 22:
            for width in [18, 22, 26]:
                wrapped = textwrap.fill(plain, width=width, break_long_words=False, break_on_hyphens=False)
                if wrapped not in variants and wrapped.count('\n') <= 2:
                    variants.append(wrapped)
        for variant in variants:
            assert variant.split() == original_text.split()
            text.set_text(variant)
            measured = text.get_window_extent(renderer)
            width = measured.width
            height = measured.height
            for offset in label_offsets:
                point = target_pixels[i] + offset
                for ha, va in alignments:
                    x0 = point[0] - (width / 2 if ha == 'center' else width if ha == 'right' else 0)
                    y0 = point[1] - (height / 2 if va == 'center' else height if va == 'top' else 0)
                    points.append(point)
                    bounds.append([x0, y0, x0 + width, y0 + height])
                    choices.append((ha, va, variant))
        text.set_text(original_text)
        bounds = np.asarray(bounds)
        points = np.asarray(points)
        outside = ((bounds[:, 0] < 2) | (bounds[:, 1] < 2) |
                   (bounds[:, 2] > figure.bbox.width - 2) | (bounds[:, 3] > figure.bbox.height - 2))
        centers = (bounds[:, :2] + bounds[:, 2:]) / 2
        penalty = outside * 1e12
        penalty += np.square(points - target_pixels[i]).sum(axis=1) * 0.01
        penalty += np.square(centers - target_pixels[i]).sum(axis=1) * 0.0001
        candidate_boxes.append(bounds)
        candidate_points.append(points)
        candidate_alignment.append(choices)
        candidate_penalties.append(penalty)
    selected = np.zeros(len(texts), dtype=int)
    for iteration in range(10):
        overlap_width = np.maximum(0, np.minimum(boxes[:, None, 2], boxes[None, :, 2]) -
                                   np.maximum(boxes[:, None, 0], boxes[None, :, 0]))
        overlap_height = np.maximum(0, np.minimum(boxes[:, None, 3], boxes[None, :, 3]) -
                                    np.maximum(boxes[:, None, 1], boxes[None, :, 1]))
        overlap = overlap_width * overlap_height
        np.fill_diagonal(overlap, 0)
        order = sorted(range(len(texts)), key=lambda i: (-np.count_nonzero(overlap[i]), -overlap[i].sum(), i))
        changes = 0
        for i in order:
            candidates = candidate_boxes[i]
            other = np.delete(boxes, i, axis=0)
            scores = overlap_cost(candidates, other) + candidate_penalties[i]
            choice = int(np.argmin(scores))
            changes += int(choice != selected[i] or not np.array_equal(boxes[i], candidates[choice]))
            selected[i] = choice
            boxes[i] = candidates[choice]
        if not changes:
            break
    for iteration in range(3):
        changed = False
        for first in range(len(texts)):
            for second in range(first + 1, len(texts)):
                pair_width = min(boxes[first, 2], boxes[second, 2]) - max(boxes[first, 0], boxes[second, 0])
                pair_height = min(boxes[first, 3], boxes[second, 3]) - max(boxes[first, 1], boxes[second, 1])
                if pair_width <= 0 or pair_height <= 0:
                    continue
                other = np.delete(boxes, [first, second], axis=0)
                first_scores = overlap_cost(candidate_boxes[first], other) + candidate_penalties[first]
                second_scores = overlap_cost(candidate_boxes[second], other) + candidate_penalties[second]
                first_choices = np.unique(np.r_[np.argsort(first_scores, kind='stable')[:40], selected[first]])
                second_choices = np.unique(np.r_[np.argsort(second_scores, kind='stable')[:40], selected[second]])
                first_boxes = candidate_boxes[first][first_choices]
                second_boxes = candidate_boxes[second][second_choices]
                width = np.maximum(0, np.minimum(first_boxes[:, None, 2], second_boxes[None, :, 2] + 3) -
                                   np.maximum(first_boxes[:, None, 0], second_boxes[None, :, 0] - 3))
                height = np.maximum(0, np.minimum(first_boxes[:, None, 3], second_boxes[None, :, 3] + 3) -
                                    np.maximum(first_boxes[:, None, 1], second_boxes[None, :, 1] - 3))
                area = width * height
                scores = (first_scores[first_choices, None] + second_scores[None, second_choices] +
                          (area > 0) * 1e6 + area * 1e3)
                old_first = int(np.flatnonzero(first_choices == selected[first])[0])
                old_second = int(np.flatnonzero(second_choices == selected[second])[0])
                best_first, best_second = np.unravel_index(np.argmin(scores), scores.shape)
                if scores[best_first, best_second] < scores[old_first, old_second] - 1e-6:
                    selected[first] = first_choices[best_first]
                    selected[second] = second_choices[best_second]
                    boxes[first] = candidate_boxes[first][selected[first]]
                    boxes[second] = candidate_boxes[second][selected[second]]
                    changed = True
        if not changed:
            break
    for i, text in enumerate(texts):
        choice = selected[i]
        text.set_position(axis.transData.inverted().transform(candidate_points[i][choice]))
        ha, va, variant = candidate_alignment[i][choice]
        text.set_ha(ha)
        text.set_va(va)
        text.set_text(variant)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    actual_boxes = [text.get_window_extent(renderer) for text in texts]
    overlaps = [(texts[i].get_text(), texts[j].get_text()) for i in range(len(texts))
                for j in range(i + 1, len(texts)) if actual_boxes[i].overlaps(actual_boxes[j])]
    outside = [text.get_text() for text, box in zip(texts, actual_boxes)
               if box.x0 < 2 or box.y0 < 2 or box.x1 > figure.bbox.width - 2 or box.y1 > figure.bbox.height - 2]
    if len(overlaps) > len(baseline['overlap_pairs']) or outside:
        for text, (position, ha, va, original_text) in zip(texts, initial_states):
            text.set_position(position)
            text.set_ha(ha)
            text.set_va(va)
            text.set_text(original_text)
        figure.canvas.draw()
        return dict(baseline, baseline_overlap_pairs=baseline['overlap_pairs'],
                    alignment_optimization=False, candidate_rejected_as_not_better=True)
    shifts = [float(np.linalg.norm(axis.transData.transform(text.get_position()) - target) * 72 / figure.dpi)
              for text, target in zip(texts, target_pixels)]
    assert max(shifts) <= 8.640001
    assert not outside, outside
    return dict(overlap_pairs=overlaps, outside_labels=outside,
                text_positions=[list(map(float, text.get_position())) for text in texts],
                original_targets=targets.tolist(), maximum_shift_pt=max(shifts), connector_lines=0,
                baseline_overlap_pairs=baseline['overlap_pairs'], alignment_optimization=True,
                text_alignments=[[text.get_ha(), text.get_va()] for text in texts])
