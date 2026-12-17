import numpy as np
from adjustText import adjust_text


def place_labels(axis, texts, anchors):
    np.random.seed(100)
    adjust_text(
        texts, ax=axis, target_x=anchors[:, 0], target_y=anchors[:, 1],
        x=anchors[:, 0], y=anchors[:, 1], expand=(1.08, 1.15),
        force_text=(0.35, 0.50), force_static=(0.10, 0.15),
        force_pull=(0.006, 0.006), max_move=(8, 8),
        ensure_inside_axes=True, iter_lim=2000, prevent_crossings=True,
    )
    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    bounds = axis.get_window_extent(renderer)
    for cycle in range(300):
        boxes = [text.get_window_extent(renderer) for text in texts]
        collisions = 0
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a = boxes[i]
                b = boxes[j]
                if not a.expanded(1.015, 1.03).overlaps(b):
                    continue
                collisions += 1
                horizontal = min(a.x1, b.x1) - max(a.x0, b.x0) + 4
                vertical = min(a.y1, b.y1) - max(a.y0, b.y0) + 4
                dimension = 0 if horizontal < vertical else 1
                first = a.x0 + a.x1 if dimension == 0 else a.y0 + a.y1
                second = b.x0 + b.x1 if dimension == 0 else b.y0 + b.y1
                direction = 1 if first >= second else -1
                amount = (horizontal if dimension == 0 else vertical) / 2
                for number, sign in [(i, direction), (j, -direction)]:
                    shift = np.zeros(2)
                    shift[dimension] = sign * amount
                    box = boxes[number]
                    shift[0] = np.clip(shift[0], bounds.x0 + 3 - box.x0, bounds.x1 - 3 - box.x1)
                    shift[1] = np.clip(shift[1], bounds.y0 + 3 - box.y0, bounds.y1 - 3 - box.y1)
                    position = axis.transData.transform(texts[number].get_position()) + shift
                    texts[number].set_position(axis.transData.inverted().transform(position))
                    boxes[number] = box.translated(*shift)
        if not collisions:
            break
    figure.canvas.draw()
    boxes = [text.get_window_extent(renderer) for text in texts]
    assert not any(boxes[i].overlaps(boxes[j]) for i in range(len(texts)) for j in range(i + 1, len(texts)))
    assert not any(box.x0 < 0 or box.y0 < 0 or box.x1 > figure.bbox.width or box.y1 > figure.bbox.height for box in boxes)
