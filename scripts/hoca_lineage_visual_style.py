from pathlib import Path
from functools import lru_cache
import json
import hashlib
import re

import numpy as np
import matplotlib.patheffects as pe
from matplotlib.colors import to_hex, to_rgb

from hoca_umap_layout_compact_labels import separate_umap_labels as bounded_labels

registry_path = Path(__file__).resolve().parent.parent / 'resources/display_palettes/DISPLAY_PALETTE_REGISTRY.json'
registry = json.loads(registry_path.read_text())
submission_registry_path = registry_path.parent / 'SUBMISSION_DISPLAY_PALETTES.json'


@lru_cache(maxsize=4096)
def readable_text_colour(colour):
    rgb = np.asarray(to_rgb(colour))
    lower = 0.0
    upper = 1.0
    for _ in range(18):
        factor = (lower + upper) / 2
        candidate = rgb * factor
        linear = np.where(candidate <= .04045, candidate / 12.92, ((candidate + .055) / 1.055) ** 2.4)
        contrast = 1.05 / (float(linear @ [.2126, .7152, .0722]) + .05)
        if contrast >= 5.1:
            lower = factor
        else:
            upper = factor
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return to_hex(rgb if 1.05 / (float(linear @ [.2126, .7152, .0722]) + .05) >= 5.0 else rgb * lower)


def palette_for_view(registered, lineage, mode='submission', text=False):
    assert mode in ['submission', 'lineage_theme', 'registered']
    keys = [str(label) for label in registered]
    numeric = bool(keys) and all(re.fullmatch(r'[\d,._ -]+', label) for label in keys)
    if numeric:
        assert len(keys) <= registry['numeric_palette_capacity']
        order = sorted(keys, key=lambda value: tuple(int(x) for x in re.split(r'[,._ -]+', value) if x))
        colours = dict(zip(order, registry['numeric_node_colours']))
    elif mode == 'registered' or lineage == 'Atlas':
        colours = dict(registered)
    elif mode == 'submission':
        submission = json.loads(submission_registry_path.read_text())
        available = submission['lineages'][lineage]
        colours = {label: available.get(str(label), colour) for label, colour in registered.items()}
    else:
        theme = registry['lineages'][lineage]
        available = dict(theme['level3'])
        available.update(theme['level4'])
        colours = {label: available.get(str(label), colour) for label, colour in registered.items()}
    return {label: readable_text_colour(colour) for label, colour in colours.items()} if text else colours


def offset_merkel_label(axis, texts, targets):
    matches = [i for i, label in enumerate(texts) if ' '.join(label.get_text().split()) == 'Merkel cell']
    if not matches:
        return []
    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    records = []
    for index in matches:
        label = texts[index]
        anchor = axis.transData.transform(targets[index])
        alternatives = []
        for side in [1, -1]:
            for vertical in [0, 3, -3]:
                point = anchor + np.array([side * 6, vertical]) * figure.dpi / 72
                label.set_position(axis.transData.inverted().transform(point))
                label.set_ha('left' if side == 1 else 'right')
                label.set_va('center')
                box = label.get_window_extent(renderer)
                outside = box.x0 < 2 or box.y0 < 2 or box.x1 > figure.bbox.width - 2 or box.y1 > figure.bbox.height - 2
                collisions = sum(box.overlaps(other.get_window_extent(renderer)) for other in texts if other is not label)
                score = int(outside) * 1000000 + collisions * 1000 + abs(vertical)
                alternatives.append((score, point, side))
        _, point, side = min(alternatives, key=lambda row: row[0])
        label.set_position(axis.transData.inverted().transform(point))
        label.set_ha('left' if side == 1 else 'right')
        label.set_va('center')
        box = label.get_window_extent(renderer)
        gap = (box.x0 - anchor[0]) if side == 1 else (anchor[0] - box.x1)
        records.append(dict(label='Merkel cell', anchor=list(map(float, targets[index])),
            position=list(map(float, label.get_position())),
            horizontal_clearance_pt=float(gap * 72 / figure.dpi),
            anchor_displacement_pt=float(np.linalg.norm(point - anchor) * 72 / figure.dpi)))
        assert gap * 72 / figure.dpi >= 5.9
    figure.canvas.draw()
    return records


def separate_umap_labels(axis, texts, targets, max_shift_pixels=12, node_label_fontsize=5.8):
    numeric = bool(texts) and all(re.fullmatch(r'[\d,._ -]+', text.get_text()) for text in texts)
    if numeric:
        count = len(texts)
        size = 4.3 if count >= 80 else 4.8 if count >= 50 else 5.3 if count >= 25 else 5.8
        size = min(size, node_label_fontsize)
        for text in texts:
            text.set_fontsize(size)
            text.set_fontweight('normal')
            text.set_path_effects([pe.withStroke(linewidth=.25, foreground='white')])
    else:
        for text in texts:
            text.set_path_effects([pe.withStroke(linewidth=.75, foreground='white')])
    result = bounded_labels(axis, texts, targets, max_shift_pixels=max_shift_pixels,
        node_label_fontsize=min(node_label_fontsize, size) if numeric else None)
    merkel_clearance = offset_merkel_label(axis, texts, targets)
    if merkel_clearance:
        renderer = axis.figure.canvas.get_renderer()
        boxes = [label.get_window_extent(renderer) for label in texts]
        result['overlap_pairs'] = [(texts[i].get_text(), texts[j].get_text()) for i in range(len(texts))
            for j in range(i + 1, len(texts)) if boxes[i].overlaps(boxes[j])]
        result['outside_labels'] = [label.get_text() for label, box in zip(texts, boxes)
            if box.x0 < 2 or box.y0 < 2 or box.x1 > axis.figure.bbox.width - 2 or box.y1 > axis.figure.bbox.height - 2]
        result['text_positions'] = [list(map(float, label.get_position())) for label in texts]
        result['text_alignments'] = [[label.get_ha(), label.get_va()] for label in texts]
        result['maximum_shift_pt'] = max(float(np.linalg.norm(axis.transData.transform(label.get_position())
            - axis.transData.transform(target)) * 72 / axis.figure.dpi) for label, target in zip(texts, targets))
        result['merkel_anchor_clearance'] = merkel_clearance
    result.update(actual_font_sizes_pt=[text.get_fontsize() for text in texts],
        numeric_nodes=numeric, label_count=len(texts),
        numeric_node_palette_capacity=1024, colour_mode_is_display_only=True)
    if numeric:
        result.update(numeric_outline_colour='white', numeric_outline_width_pt=.25)
    return result
