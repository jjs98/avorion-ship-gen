"""Several views of one ship in a single picture: find them and cut them out.

Only on a plain background and with room between the views; every other picture stays as it is.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

_WORK = 900  # longest edge while searching
_PLAIN = 12.0  # most the rim of a plain background differs from its colour, as a median
_RIM = 0.85  # share of the rim that has to be background
_DIFFERENT = 22  # least difference of the ship from the background
_JOIN = 0.006  # parts of a ship may be this far apart, as a share of the longest edge
_LEAST_AREA = 0.07  # of the largest view; smaller things are labels, scales or debris
_LEAST_EDGE = 0.22  # of the longest edge of the largest view
_MARGIN = 0.08  # empty border of a cut view


def _background(pixels: np.ndarray) -> np.ndarray | None:
    rim = np.concatenate([pixels[:3].reshape(-1, 3), pixels[-3:].reshape(-1, 3),
                          pixels[:, :3].reshape(-1, 3), pixels[:, -3:].reshape(-1, 3)])
    color = np.median(rim, axis=0)
    away = np.abs(rim - color).max(axis=1)
    if np.median(away) > _PLAIN or (away <= _DIFFERENT).mean() < _RIM:
        return None
    return color


def split(img: Image.Image, most: int = 6) -> list[Image.Image]:
    """The views in reading order, at most the `most` largest; empty if it is a single picture."""
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        clear = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), clear)
    img = img.convert("RGB")
    small = img.copy()
    small.thumbnail((_WORK, _WORK))
    pixels = np.asarray(small, dtype=np.float32)
    color = _background(pixels)
    if color is None:
        return []
    ship = np.abs(pixels - color).max(axis=2) > _DIFFERENT
    reach = max(1, round(_JOIN * max(small.size)))
    near = ndimage.maximum_filter(ship, size=2 * reach + 1)
    labels, count = ndimage.label(near)
    if count < 2:
        return []
    boxes = ndimage.find_objects(labels)
    areas, edges = [], []
    for n, box in enumerate(boxes, 1):
        areas.append(int(ndimage.binary_fill_holes(labels[box] == n).sum()))
        edges.append(max(s.stop - s.start for s in box))
    first = int(np.argmax(areas))
    views = [n for n in range(count)
             if areas[n] >= _LEAST_AREA * areas[first] and edges[n] >= _LEAST_EDGE * edges[first]]
    # a loose part beside or inside the outline of a ship is no view of its own
    views = [n for n in views if not any(
        m != n and areas[m] >= areas[n] and _overlap(boxes[n], boxes[m]) > 0.5 for m in views)]
    if len(views) < 2:
        return []
    views = sorted(sorted(views, key=lambda n: -areas[n])[:most],
                   key=lambda n: (boxes[n][0].start, boxes[n][1].start))
    return [_cut(img, labels, boxes, n, views, color) for n in views]


def _overlap(one: tuple, other: tuple) -> float:
    """Share of the first box that lies in the second."""
    shared = size = 1
    for a, b in zip(one, other):
        shared *= max(0, min(a.stop, b.stop) - max(a.start, b.start))
        size *= a.stop - a.start
    return shared / size


def _cut(img, labels, boxes, n: int, views: list[int], color) -> Image.Image:
    scale = img.width / labels.shape[1], img.height / labels.shape[0]
    rows, columns = boxes[n]
    margin = round(_MARGIN * max((rows.stop - rows.start) * scale[1],
                                 (columns.stop - columns.start) * scale[0]))
    left, top = int(columns.start * scale[0]), int(rows.start * scale[1])
    right = min(img.width, int(np.ceil(columns.stop * scale[0])))
    bottom = min(img.height, int(np.ceil(rows.stop * scale[1])))
    part = np.array(img.crop((left, top, right, bottom)))
    # a neighbour that reaches into the box is painted over
    at_rows = np.minimum(((np.arange(top, bottom) + 0.5) / scale[1]).astype(int), labels.shape[0] - 1)
    at_columns = np.minimum(((np.arange(left, right) + 0.5) / scale[0]).astype(int), labels.shape[1] - 1)
    here = labels[np.ix_(at_rows, at_columns)]
    part[np.isin(here, [m + 1 for m in views if m != n])] = color
    cut = Image.new("RGB", (right - left + 2 * margin, bottom - top + 2 * margin),
                    tuple(int(c) for c in color))
    cut.paste(Image.fromarray(part), (margin, margin))
    return cut
