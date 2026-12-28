"""Blocks with a face on the surface: engines, hangar and launcher bays, turret bases.

A mixin of the packing in layout.py. The face that shows keeps its colour.
"""

import numpy as np
from scipy import ndimage

# tried sizes of a bay face, as shares of the wanted edge
_SHRINK = (1.0, 0.85, 0.7, 0.55)


class Surface:
    def _faces(self, axis: int, direction: int, rim: float) -> tuple:
        """Per column whether its outermost cell can get a block, its index and its colour;
        None where only the left side would be served, which the mirror image does."""
        hull = self.hull
        usable, end = hull.exposed(axis, direction, rim)
        usable = np.moveaxis(usable, axis, 2)
        free = np.moveaxis(~self.taken, axis, 2)
        color = np.moveaxis(hull.color, axis, 2)
        index = np.indices(end.shape)
        at = np.maximum(end, 0)
        face = np.where(end >= 0, usable[index[0], index[1], at] & free[index[0], index[1], at], False)
        paint = color[index[0], index[1], at]
        mirrored = bool(self.half) and axis != 0
        if mirrored:
            face &= (paint == paint[::-1]) & (end == end[::-1])
            face[:self.half] = False
        elif self.half and direction < 0:
            return None
        return face, end, paint, usable, mirrored

    def _patches(self, face, end, paint, mirrored: bool, axis: int, smallest: float):
        """Rectangles of one plane and one colour: (area, level, colour, lower, upper), the
        largest of each plane and colour first."""
        widths = [self.grid.widths[a] for a in range(3) if a != axis]
        keys = {(int(end[i, j]), int(paint[i, j])) for i, j in zip(*np.nonzero(face))}
        for level, shade in sorted(keys):
            # one connected area after the other: most are small
            areas, _ = ndimage.label(face & (end == level) & (paint == shade))
            for number, area in enumerate(ndimage.find_objects(areas), 1):
                base = [side.start for side in area]
                mask = areas[area] == number
                own = [w[side] for w, side in zip(widths, area)]
                # across the mirror plane a face is twice as wide
                reach = own[0].sum() * (2 if mirrored and base[0] == self.half else 1)
                if min(reach, own[1].sum()) < smallest:
                    continue
                while mask.any():
                    low, up = ((0, 0), mask.shape) if mask.all() else _rectangle(mask, *own)
                    if low is None:
                        break
                    size = [float(own[k][low[k]:up[k]].sum()) for k in (0, 1)]
                    mask[low[0]:up[0], low[1]:up[1]] = False
                    lower = tuple(o + v for o, v in zip(base, low))
                    upper = tuple(o + v for o, v in zip(base, up))
                    across = size[0] * (2 if mirrored and lower[0] == self.half else 1)
                    if min(across, size[1]) >= smallest:
                        yield size[0] * size[1], level, shade, lower, upper

    def _extrude(self, name, axis, direction, usable, patch, wanted: float, shortest: float,
                 kind: dict) -> float:
        """A block behind the patch, about `wanted` deep; returns its volume."""
        _, level, shade, lower, upper = patch
        others = [a for a in range(3) if a != axis]
        free = np.moveaxis(~self.taken, axis, 2)
        region = (slice(lower[0], upper[0]), slice(lower[1], upper[1]))
        layer, length = level, 0.0
        while (0 <= layer < usable.shape[2] and length < wanted
               and usable[region][..., layer].all() and free[region][..., layer].all()):
            length += float(self.grid.widths[axis][layer])
            layer -= direction
        if length < shortest:
            return 0.0
        first, last = sorted((level, layer + direction))
        low, high = [0] * 3, [0] * 3
        for k, a in enumerate(others):
            low[a], high[a] = lower[k], upper[k]
        low[axis], high[axis] = first, last + 1
        colour = self.hull.colors[shade] if shade >= 0 else None
        box = tuple(low), tuple(high)
        if self.half:
            return self._commit_exposed(name, box, axis, colour, kind)
        return self._commit(name, box, color=colour, **kind)

    def _commit_exposed(self, name, box, axis, colour, kind) -> float:
        if axis != 0:
            return self._commit(name, box, color=colour, **kind)
        # a bay on the right side and its mirror image on the left one
        count = self.grid.shape[0]
        lower, upper = box
        other = (count - upper[0], *lower[1:]), (count - lower[0], *upper[1:])
        if (lower[0] < self.half or self.taken[_slices(other)].any()
                or not self.hull.full[_slices(other)].all()
                # its door has to be free up to the edge of the ship too
                or self.hull.occupied[:other[0][0], lower[1]:upper[1], lower[2]:upper[2]].any()):
            return 0.0
        colors = self.hull.color[count - upper[0]:count - lower[0], lower[1]:upper[1], lower[2]:upper[2]]
        if colour is not None and colour != self.hull.colors[max(int(colors[0].max()), 0)]:
            return 0.0
        volume = 0.0
        for part in (box, other):
            self.free[_slices(part)] = False
            self.taken[_slices(part)] = True
            self.cubes.append(self.cube(name, part, color=colour, **kind))
            volume += float(self.hull.volumes[_slices(part)].sum())
        return volume

    def _part(self, patch, axis: int, edges: list, mirrored: bool) -> tuple:
        """A rectangle of about these edges in the patch: next to the mirror plane, or in
        the middle."""
        area, level, shade, lower, upper = patch
        widths = [self.grid.widths[a] for a in range(3) if a != axis]
        low, up = list(lower), list(upper)
        for k in (0, 1):
            centred = not (mirrored and k == 0)
            while up[k] - low[k] > 1 and widths[k][low[k]:up[k] - 1].sum() >= edges[k]:
                up[k] -= 1
                if centred and up[k] - low[k] > 1 and widths[k][low[k] + 1:up[k]].sum() >= edges[k]:
                    low[k] += 1
        area = float(np.prod([widths[k][low[k]:up[k]].sum() for k in (0, 1)]))
        return area, level, shade, tuple(low), tuple(up)

    def bay(self, name: str, target: float, axis: int, direction: int, depth: float,
            least: float, **kind) -> float:
        """One block (or a mirrored pair) with a face that looks in the direction and has
        nothing in front of it. The face is cut down to the wanted size and to what is free."""
        for rim in (1.0, 0.5):
            found = self._faces(axis, direction, rim)
            if found is None:
                return 0.0
            face, end, paint, usable, mirrored = found
            patches = sorted(self._patches(face, end, paint, mirrored, axis, least), reverse=True)
            widths = [self.grid.widths[a] for a in range(3) if a != axis]
            volume = target / (2 if self.half else 1)
            deep = min(depth, max(volume ** (1 / 3), least))
            for patch in patches[:12]:
                edge = max((volume / deep) ** 0.5, least)
                for shrink in _SHRINK:
                    size = max(edge * shrink, least)
                    edges = [size, size]
                    # a narrow patch gets the area in the other direction
                    for k in (0, 1):
                        width = float(widths[k][patch[3][k]:patch[4][k]].sum())
                        if width < size:
                            edges[1 - k] = max(size * size / width, least)
                    small = self._part(patch, axis, edges, mirrored)
                    placed = self._extrude(
                        name, axis, direction, usable, small, max(volume / small[0], least),
                        least, kind)
                    if placed:
                        return placed
        return 0.0

    def engines(self, target: float, depth: float, limit: int | None = None) -> float:
        """Engines on every plane and colour of the stern, side by side: as large a face as
        the hull allows, as deep as the volume reaches."""
        found = self._faces(2, -1, 0.5)
        face, end, paint, usable, mirrored = found
        smallest = 0.6 * self.hull.skin
        patches = sorted(self._patches(face, end, paint, mirrored, 2, smallest), reverse=True)[:limit]
        total = sum(p[0] for p in patches) * (2 if self.half else 1)
        if not total:
            return 0.0
        wanted = min(depth, max(target / total, smallest))
        return sum(
            self._extrude("Engine", 2, -1, usable, patch, wanted, smallest, {})
            for patch in patches)

    def turrets(self, edge: float, pairs: int) -> float:
        """Small bases flush with the surface, on top and below, left and right."""
        placed = 0.0
        thin = 0.6 * self.hull.skin
        for direction in (1, -1):
            face, end, paint, usable, mirrored = self._faces(1, direction, 0.5)
            face = face.copy()
            if self.half:  # pairs: not on the middle line
                face[:self.half + 1] = False
            done = 0
            for patch in sorted(self._patches(face, end, paint, mirrored, 1, 0.5 * edge), reverse=True):
                small = self._part(patch, 1, [edge, edge], False)
                volume = self._extrude("TurretBase", 1, direction, usable, small, thin, 0.0, {})
                placed += volume
                done += bool(volume)
                if done == pairs:
                    break
        return placed


def _slices(box) -> tuple:
    return tuple(slice(a, b) for a, b in zip(*box))


def _rectangle(mask: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple:
    """(lower, upper) of the rectangle of set cells with the largest area."""
    best, found = 0.0, (None, None)
    edges = np.concatenate([[0], np.cumsum(second)])
    start = np.zeros(mask.shape[1], int)  # first row of the run of set cells in a column
    heights = np.zeros(mask.shape[1])
    for i in range(mask.shape[0]):
        row = mask[i]
        start = np.where(row & (heights > 0), start, i)
        heights = np.where(row, heights + first[i], 0)
        stack = []  # (column, height, first row)
        for j in range(mask.shape[1] + 1):
            height = heights[j] if j < mask.shape[1] else 0.0
            begin = j
            while stack and stack[-1][1] >= height:
                begin, tall, row0 = stack.pop()
                area = tall * (edges[j] - edges[begin])
                if area > best:
                    best, found = area, ((row0, begin), (i + 1, j))
            if height > 0:
                stack.append((begin, height, int(start[j])))
    return found
