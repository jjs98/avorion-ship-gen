"""Blocks with a face on the surface: engines, hangar and launcher bays, turret bases.

A mixin of the packing in layout.py. The face that shows keeps its colour.
"""

import numpy as np
from scipy import ndimage

# tried sizes of a bay face, as shares of the wanted edge
_SHRINK = (1.0, 0.85, 0.7, 0.55)
# how far an engine may stick out of a recess of the stern, as a share of the ship's length
_STEP = 0.02
# and how deep a recess with a rim all around may be that it fills, the mouth of a nacelle
_CUP = 0.07
# most engine faces (a mirrored pair is one), and the smallest as a share of the largest
_HOUSINGS = 8
_LEAST_HOUSING = 0.2
# a face longer than this many times its height counts as smaller: a bar is no housing
_LONG = 3.0
# free room around an engine, as a share of its shorter edge: the rest of the same housing
_MARGIN = 0.35
# an engine gets at most this many times as deep as its face is wide or high: no needles
_SLIM = 6.0
# shortest edge of an engine face, as a share of the ship's length, if there is any such face
_LEAST_FACE = 0.015
# share of the face that keeps its rim of hull on the way into the housing; the rest may
# reach the surface at the side
_RIMMED = 0.95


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
        """One large engine for each large housing at the stern, the largest first. Its face
        looks back into empty space; small steps and colour changes of the hull are filled and
        painted over, what sticks out further stays hull."""
        smallest = 0.6 * self.hull.skin
        # a ship that is packed again has the same housings
        sides = tuple(c.box for c in self.cubes if c.name == "Hangar" and c.look // 2 == 2)
        key = self.taken.tobytes(), sides, limit
        if key not in self.hull.housings:
            self.hull.housings[key] = self._find_housings(smallest, limit)
        stern, patches = self.hull.housings[key]
        if not patches:
            return 0.0
        # one depth for all; what a shallow housing cannot take, the others reach further for
        runs = [self._run(stern, patch, min(depth, _SLIM * stern.short(patch)))
                for patch in patches]
        faces = [stern.face(patch) for patch in patches]
        remaining, area = target, sum(faces)
        wanted = [0.0] * len(patches)
        for i in sorted(range(len(patches)), key=lambda i: runs[i]):
            wanted[i] = min(runs[i], max(remaining / area, smallest))
            remaining -= faces[i] * wanted[i]
            area -= faces[i]
        return sum(self._engine(stern, patch, deep) for patch, deep in zip(patches, wanted))

    def _find_housings(self, smallest: float, limit: int | None) -> tuple:
        """(columns of the stern, engine faces with the largest first)."""
        stern, patches = self._stern_columns(), []
        if stern is None:
            return stern, patches
        stern.least = max(smallest, _LEAST_FACE * self.hull.length)
        if _housing(stern) is None:
            stern.least = smallest
        most = _HOUSINGS if limit is None else min(limit, _HOUSINGS)
        while len(patches) < most:
            found = _housing(stern)
            if found is None or patches and found[0] < _LEAST_HOUSING * patches[0][0]:
                break
            patches.append(found)
            stern.close(found)
        return stern, patches

    def _stern_columns(self) -> "_Stern | None":
        hull, half = self.hull, self.half
        occupied = hull.occupied
        end = np.where(occupied.any(2), occupied.argmax(2), -1)
        if not (end >= 0).any():
            return None
        usable = hull.exposed(2, -1, 0.5)[0] & ~self.taken
        # not to be overwritten: functional blocks, wedges and the room in front of side doors
        bad = self.taken | occupied & ~hull.full
        for cube in self.cubes:
            lower, upper = cube.box
            if cube.name == "Hangar" and cube.look // 2 == 2:  # its door looks to the side
                outside = (slice(upper[0], None) if lower[0] >= self.grid.shape[0] // 2
                           else slice(0, lower[0]))
                region = outside, slice(lower[1], upper[1]), slice(lower[2], upper[2])
                bad[region] |= ~occupied[region]
        return _Stern(self.grid, end, usable, hull.full & ~self.taken, bad, occupied, half,
                      (_STEP * hull.length, _CUP * hull.length), 0.6 * hull.skin)

    def _run(self, stern: "_Stern", patch: tuple, wanted: float) -> float:
        """How deep an engine of this face gets, about `wanted` at most."""
        _, _, last, lower, upper = patch
        lines = self.grid.lines[2]
        region = slice(lower[0], upper[0]), slice(lower[1], upper[1])
        level = int(stern.end[region].min())
        layer = last + 1
        while (layer < self.grid.shape[2] and lines[layer] - lines[level] < wanted
               and stern.solid[region][..., layer].all()
               and stern.usable[region][..., layer].mean() >= _RIMMED):
            layer += 1
        return float(lines[layer] - lines[level])

    def _engine(self, stern: "_Stern", patch: tuple, wanted: float) -> float:
        _, _, last, (x0, y0), (x1, y1) = patch
        region = slice(x0, x1), slice(y0, y1)
        lines = self.grid.lines[2]
        ends = stern.end[region]
        # no further back than the outermost cell of the face
        level = int(ends.min())
        reached = int(np.searchsorted(lines, lines[level] + wanted - 1e-9))
        layer = max(last + 1, min(reached, self.grid.shape[2]))
        # the colour that most of the face had
        columns = np.indices(ends.shape)
        shades = self.hull.color[columns[0] + x0, columns[1] + y0, ends]
        area = np.outer(self.grid.widths[0][x0:x1], self.grid.widths[1][y0:y1])
        colour = None
        if (shades >= 0).any():
            colour = self.hull.colors[int(np.bincount(shades[shades >= 0], area[shades >= 0]).argmax())]
        return self._commit("Engine", ((x0, y0, level), (x1, y1, layer)), color=colour)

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


class _Stern:
    """The columns along the ship that an engine can end, seen from behind."""

    def __init__(self, grid, end, usable, solid, bad, occupied, half: int,
                 steps: tuple, least: float):
        self.grid, self.end, self.half, self.least = grid, end, half, least
        if half:  # both sides have to take the mirror image
            usable, solid = usable & usable[::-1], solid & solid[::-1]
        self.usable, self.solid = usable, solid
        lines = grid.lines[2]
        layers = occupied.shape[2]
        none = np.zeros((*end.shape, 1), np.int32)
        bad_before = np.concatenate([none, np.cumsum(bad, 2, dtype=np.int32)], 2)
        empty_before = np.concatenate([none, np.cumsum(~occupied, 2, dtype=np.int32)], 2)
        # per level of a back face: the last level it covers, and the columns that allow it
        self.levels = []
        for level in np.unique(end[end >= 0]).tolist():
            # the columns that end within a step, and as a second choice also those of the
            # recesses that these enclose
            within = None
            for step in steps:
                last = int(np.searchsorted(lines, lines[level] + step, "right")) - 1
                last = min(max(last, level), layers - 1)
                columns = (end >= level) & (end <= last)
                if within is None:
                    within = columns
                else:
                    columns &= ndimage.binary_fill_holes(within)
                    if not (columns & ~within).any():
                        break
                    last = int(end[columns].max())
                mask = (columns & usable[:, :, last]
                        & (bad_before[:, :, last + 1] == bad_before[:, :, level])
                        # nothing missing behind the first cell
                        & (empty_before[:, :, last + 1] - empty_before[:, :, level]
                           == end - level))
                if half:
                    mask = (mask & mask[::-1])[half:]
                if mask.any():
                    self.levels.append((level, last, mask))
        self.widths = [grid.widths[0][half:], grid.widths[1]]
        self.open = np.ones((len(self.widths[0]), len(self.widths[1])), bool)

    def face(self, patch) -> float:
        """Area of the engines of a patch, its mirror image included."""
        _, _, _, (x0, y0), (x1, y1) = patch
        width = float(self.grid.widths[0][x0:x1].sum())
        if self.half:
            width *= 2
        return width * float(self.grid.widths[1][y0:y1].sum())

    def short(self, patch) -> float:
        """The shorter edge of the face of a patch."""
        _, _, _, (x0, y0), (x1, y1) = patch
        width = float(self.grid.widths[0][x0:x1].sum())
        if self.half and x0 == self.half:
            width *= 2
        return min(width, float(self.grid.widths[1][y0:y1].sum()))

    def close(self, patch) -> None:
        """No further engine on or close to this one."""
        _, _, _, lower, upper = patch
        edges = [float(self.grid.widths[a][lower[a]:upper[a]].sum()) for a in (0, 1)]
        if self.half and lower[0] == self.half:
            edges[0] *= 2
        margin = _MARGIN * min(edges)
        region = []
        for a, start in enumerate((self.half, 0)):
            lines = self.grid.lines[a]
            low = int(np.searchsorted(lines, lines[lower[a]] - margin, "right")) - 1
            up = int(np.searchsorted(lines, lines[upper[a]] + margin, "left"))
            region.append(slice(max(low - start, 0), max(up - start, 0)))
        self.open[tuple(region)] = False


def _housing(stern: _Stern) -> tuple | None:
    """The best free face for one engine: (score, level, last level, lower, upper) with the
    corners as cell indices of the grid."""
    across, high = stern.widths
    half = stern.half
    best = None

    def offer(level, last, x0, x1, y0, y1, central):
        nonlocal best
        width = float(across[x0:x1].sum()) * (2 if central and half else 1)
        height = float(high[y0:y1].sum())
        short, long = sorted((width, height))
        if short < stern.least:
            return
        score = width * height * min(1.0, _LONG * short / long)
        if best is None or score > best[0]:
            best = score, level, last, (x0 + half, y0), (x1 + half, y1)

    found = {}  # neighbouring levels often allow the same columns
    for level, last, mask in stern.levels:
        mask = mask & stern.open
        bound = float(across @ mask @ high) * (2 if half else 1)
        if bound > 0:
            found[mask.tobytes()] = bound, level, last, mask
    for bound, level, last, mask in sorted(found.values(), key=lambda f: -f[0]):
        if best is not None and bound <= best[0]:
            break
        if half:  # one engine across the mirror plane
            prefix = np.where(mask.all(0), len(mask), mask.argmin(0))
            reach = np.concatenate([[0], np.cumsum(across)])
            for y0 in np.flatnonzero(prefix):
                run = np.minimum.accumulate(prefix[y0:])
                areas = reach[run] * np.cumsum(high[y0:])
                y1 = int(areas.argmax())
                if run[y1]:
                    offer(level, last, 0, int(run[y1]), int(y0), int(y0) + y1 + 1, True)
            mask = mask.copy()
            mask[0] = False
        # searched where the set cells are
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        if len(rows):
            a, b = rows[0], columns[0]
            low, up = _rectangle(
                mask[a:rows[-1] + 1, b:columns[-1] + 1], across[a:], high[b:])
            offer(level, last, a + low[0], a + up[0], b + low[1], b + up[1], False)
    return best
