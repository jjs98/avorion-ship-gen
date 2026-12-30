"""Blocks with a face on the surface: engines, hangar and launcher bays, turret bases.

A mixin of the packing in layout.py. The face that shows keeps its colour.
"""

import numpy as np
from scipy import ndimage

from avogen.interior.lights import Light

# tried sizes of a bay face, as shares of the wanted edge
_SHRINK = (1.0, 0.85, 0.7, 0.55)
# how far an engine may stick out of a recess of the stern, as a share of the ship's length
_STEP = 0.02
# and how deep the mouth of a nacelle may be that it fills: a recess with a rim on two opposite
# sides, at most so far away, which may lie a little deeper than the engine's face
_CUP = 0.12
_MOUTH = 0.15
_RIM = 0.03
# most engine faces (a mirrored pair is one), and the smallest as a share of the largest
_HOUSINGS = 8
_LEAST_HOUSING = 0.2
# engines belong to the stern: a face further forward than this share of the ship's length is one
# only if it is about as large as the largest, and never beyond the second share
_ASTERN, _AHEAD, _LARGE = 0.1, 0.35, 0.5
# where the stern glows on at least this share of its area, only the light is made of engines
_LIT = 0.04
# all of that light is made of engines then: many small ones, down to this share of the largest,
# with edges of at least this many times the skin
_LIT_HOUSINGS, _LEAST_LIT, _LIT_EDGE = 24, 0.02, 1.5
# thickness of the strip of light over these engines, as a share of the ship's length
_STRIP = 0.008
# engines of a nozzle: together at most so many times as wide as high, or the other way round;
# its plate loses this share of the shorter side at each corner
_ROUND, _CORNER = 2.5, 0.29
# engines this close count as side by side, as a share of the ship's length
_BESIDE = 0.015
# without light in the image only engines whose shorter side has this share get any
_SMALL = 0.02
# and the share of a plate that has to be engine, else each engine gets its own light
_PLATE = 0.3
# a face longer than this many times its height counts as smaller: a bar is no housing
_LONG = 3.0
# least depth of an engine as a share of the shorter edge of its face
_FLAT = 0.25
# share of the wanted volume from which on the smallest faces are left out
_ENOUGH = 1.05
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
            if name == "TorpedoLauncher" and part is other:  # fires to its own side
                kind = {**kind, "look": 4}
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
        painted over, its wedges cut; what sticks out further stays hull."""
        smallest = 0.6 * self.hull.skin
        # a ship that is packed again has the same housings
        sides = tuple(c.box for c in self.cubes if c.name == "Hangar" and c.look // 2 == 2)
        key = self.taken.tobytes(), sides, limit, self.hull.cut
        if key not in self.hull.housings:
            self.hull.housings[key] = self._find_housings(smallest, limit)
        stern, patches, lit = self.hull.housings[key]
        if not patches:
            return 0.0
        faces = [stern.face(patch) for patch in patches]
        # no plates: small faces are left out if the others alone are more than enough
        least = [max(_FLAT * stern.short(patch), smallest) for patch in patches]
        while not lit and len(patches) > 1 and np.dot(faces, least) > _ENOUGH * target:
            patches, faces, least = patches[:-1], faces[:-1], least[:-1]
        # one depth for all; what a shallow housing cannot take, the others reach further for
        runs = [max(self._run(stern, patch, min(depth, _SLIM * stern.short(patch))), low)
                for patch, low in zip(patches, least)]
        low, high = 0.0, max(runs)
        for _ in range(30):
            middle = (low + high) / 2
            wanted = np.clip(middle, least, runs)
            low, high = (middle, high) if np.dot(faces, wanted) < target else (low, middle)
        placed = sum(self._engine(stern, patch, deep) for patch, deep in zip(patches, wanted))
        return placed - self._bar(lit)

    def _bar(self, lit: bool) -> float:
        """Light over the engines at the stern. Where that glows in the image, those side by
        side get one strip of the same height, whatever their sizes, and those of a round nozzle
        one plate; elsewhere each has its own. Returns the volume it takes from the engines."""
        lines, volumes, lost = self.grid.lines[2], self.hull.volumes, 0.0
        engines = sorted((c for c in self.cubes if c.name == "Engine"), key=lambda c: c.box)
        gap = _BESIDE * self.hull.length
        # how far two of them are apart along an axis
        apart = lambda a, b, axis: max(
            self.grid.lines[axis][max(a.box[0][axis], b.box[0][axis])]
            - self.grid.lines[axis][min(a.box[1][axis], b.box[1][axis])], 0)
        beside = lambda a, b: lit and max(apart(a, b, 0), apart(a, b, 1)) <= gap
        for group in _groups(engines, beside):
            low = min(c.box[0][1] for c in group)
            high = max(c.box[1][1] for c in group)
            least = min(c.box[0][2] for c in group)
            size = lambda c, axis: self.grid.lines[axis][c.box[1][axis]] - (
                self.grid.lines[axis][c.box[0][axis]])
            covered = sum(size(c, 0) * size(c, 1) for c in group) / (
                (self.grid.lines[0][max(c.box[1][0] for c in group)]
                 - self.grid.lines[0][min(c.box[0][0] for c in group)])
                * (self.grid.lines[1][high] - self.grid.lines[1][low]))
            span = [self.grid.lines[a][max(c.box[1][a] for c in group)]
                    - self.grid.lines[a][min(c.box[0][a] for c in group)] for a in (0, 1)]
            if not lit and min(span) < _SMALL * self.hull.length:
                continue
            color = group[0].color if lit else None
            nozzle = (max(span) <= _ROUND * min(span) and covered >= _PLATE)
            columns = [group] if nozzle else _groups(group, lambda a, b: (
                a.box[0][0] < b.box[1][0] and b.box[0][0] < a.box[1][0]))
            plates, whole = [], covered >= _PLATE
            for column in columns:
                x0, x1 = min(c.box[0][0] for c in column), max(c.box[1][0] for c in column)
                start = max(c.box[0][2] for c in column)
                end = min(c.box[1][2] for c in column)
                front = int(np.searchsorted(lines, lines[start] + _STRIP * self.hull.length - 1e-9))
                front = min(max(front, start + 1), end - 1)
                if any(front <= c.box[0][2] or lines[front] - lines[c.box[0][2]]
                       > (lines[c.box[1][2]] - lines[c.box[0][2]]) / 2 for c in column):
                    whole = False
                    continue
                # hull above and below that sticks out further is replaced, no other parts
                rear = min(c.box[0][2] for c in column)
                ends = self.hull.back()[0][x0:x1, low:high, least:rear].any((0, 1))
                if ends.any():
                    rear = least + int(ends.argmax())
                boxes = [((x0, low, rear), (x1, high, front))]
                faces = np.zeros((x1 - x0, high - low), bool)
                for cube in column:
                    (a0, b0, _), (a1, b1, _) = cube.box
                    faces[a0 - x0:a1 - x0, b0 - low:b1 - low] = True
                if (self.taken[x0:x1, low:high, rear:front].any(2) & ~faces).any() or (
                        covered < _PLATE):
                    boxes, whole = [(c.box[0], (*c.box[1][:2], front)) for c in column], False
                for cube in column:
                    (a0, b0, c0), (a1, b1, c1) = cube.box
                    cube.box = (a0, b0, front), (a1, b1, c1)
                    lost += float(volumes[a0:a1, b0:b1, c0:front].sum())
                plates += boxes
            light = None
            if whole and nozzle:
                light = self._octagon(plates[0], color)
            elif whole:
                plates, light = self._rounded(sorted(plates), color)
                if light and len(plates) == 1 and span[1] > span[0]:
                    (x0, x1, *rest), = light.parts
                    light = Light("strip", color, x0, x1, [(light.bottom, light.top, *rest)],
                                  upright=True)
            if light:
                self.lights.append(light)
            for box in plates:
                self.free[_slices(box)] = False
                self.taken[_slices(box)] = True
                self.cubes.append(self.cube("Glow", box, color=color, drawn=bool(light)))
        return lost

    def _octagon(self, box: tuple, color: str | None) -> Light:
        """The plate of a nozzle, with the hull that is around its corners."""
        lower, upper = self.grid.bounds(box)
        size = _CORNER * min(b - a for a, b in zip(lower[:2], upper[:2]))
        body, _, _, paint = self.hull.back()
        region = _slices(box)
        x, y = (np.array(self.centres[a][region[a]]) for a in (0, 1))
        around = {}
        for right in (False, True):
            for top in (False, True):
                near = np.ix_(x > upper[0] - size if right else x < lower[0] + size,
                              y > upper[1] - size if top else y < lower[1] + size)
                solid = body[region][near]
                shades = paint[region][near][solid]
                shades = shades[shades >= 0]
                if len(shades) and solid.mean() > 0.5:
                    around[right, top] = self.hull.colors[int(np.bincount(shades).argmax())]
        return Light("nozzle", color, lower[1], upper[1],
                     [(lower[0], upper[0], lower[2], lower[2], upper[2])], around)

    def _rounded(self, plates: list, color: str | None) -> tuple:
        """(boxes that it takes, light) of a strip whose steps towards both ends are slopes."""
        if any(p[1][0] != q[0][0] or p[0][1] != q[0][1] for p, q in zip(plates, plates[1:])):
            return plates, None
        bounds = [self.grid.bounds(box) for box in plates]
        parts = [[low[0], up[0], low[2], low[2], up[2]] for low, up in bounds]
        rears = [box[0][2] for box in plates]
        rear = min(rears)
        first = rears.index(rear)
        last = len(rears) - 1 - rears[::-1].index(rear)
        boxes = list(plates)
        for span, right in ((range(first), False), (range(last + 1, len(plates)), True)):
            side = [plates[i] for i in span]
            if not side:
                continue
            x0, x1 = side[0][0][0], side[-1][1][0]
            outer = side[-1 if right else 0][0][2]
            corner = (x0, side[0][0][1], rear), (x1, side[0][1][1], outer)
            blocked = (self.hull.back()[0] | self.taken)[_slices(corner)]
            for (a, _, c), (b, _, _) in side:  # what the strip has there gives way
                blocked[a - x0:b - x0, :, max(c - rear, 0):] = False
            if outer <= rear or blocked.any() or any(box[1][2] <= outer for box in side):
                continue
            left, end = parts[span[0]][0], parts[span[-1]][1]
            back, tip = self.grid.lines[2][rear], self.grid.lines[2][outer]
            slope = lambda x: back + (tip - back) * (
                (x - left) if right else (end - x)) / (end - left)
            for i in span:
                parts[i][2:4] = slope(parts[i][0]), slope(parts[i][1])
                boxes[i] = (*plates[i][0][:2], rear), plates[i][1]
        bottom, top = bounds[0][0][1], bounds[0][1][1]
        return boxes, Light("strip", color, bottom, top, [tuple(map(float, p)) for p in parts])

    def _find_housings(self, smallest: float, limit: int | None) -> tuple:
        """(columns of the stern, engine faces with the largest first, whether they glow)."""
        stern, patches = self._stern_columns(), []
        if stern is None:
            return stern, patches, False
        stern.least = max(smallest, _LEAST_FACE * self.hull.length)
        if _housing(stern) is None:
            stern.least = smallest
        most = _HOUSINGS if limit is None else min(limit, _HOUSINGS)
        rear = float(self.grid.lines[2][stern.end[stern.end >= 0].min()])
        lit = self._lit(stern, rear)
        ahead = []
        if lit is not None:
            ahead = self._ahead(stern, rear)
            stern.open &= lit
            if _housing(stern) is None:
                stern.least = 0.0
            if _housing(stern) is None:
                stern.open[:] = True
                stern.least, lit = smallest, None
            else:
                stern.least = min(stern.least, _LIT_EDGE * self.hull.skin)
                most = _LIT_HOUSINGS if limit is None else min(limit, _LIT_HOUSINGS)
        smallest_share = _LEAST_HOUSING if lit is None else _LEAST_LIT
        while len(patches) < most:
            found = _housing(stern)
            if found is None or patches and found[0] < smallest_share / 2 * patches[0][0]:
                break
            # a pair of small nacelles that end behind the rest counts with both faces
            nacelles = self.half and found[3][0] > self.half and patches and found[1] < patches[0][1]
            shown = found[0] * (2 if nacelles else 1)
            forward = (float(self.grid.lines[2][found[1]]) - rear) / self.hull.length
            share = _LARGE if forward > _ASTERN and lit is None else smallest_share
            if not patches or shown >= share * patches[0][0] and forward <= _AHEAD:
                patches.append(found)
            stern.close(found, _MARGIN if lit is None else 0)
        if lit is not None:
            patches = [*ahead, *patches][:most]
        return stern, patches, lit is not None

    def _ahead(self, stern: "_Stern", rear: float) -> list:
        """The largest engine faces if they end so far before the stern that lights there tell
        nothing about them."""
        given, found = stern.open.copy(), []
        while len(found) < _HOUSINGS:
            face = _housing(stern)
            if face is None or found and face[0] < _LARGE * found[0][0]:
                break
            forward = (float(self.grid.lines[2][face[1]]) - rear) / self.hull.length
            if not 2 * _ASTERN < forward <= _AHEAD:
                break
            found.append(face)
            stern.close(face, _MARGIN)
        stern.open[:] = given
        return found

    def _lit(self, stern: "_Stern", rear: float) -> np.ndarray | None:
        """The columns (of the right half) whose end glows at the stern, None if that is only a
        small part of it."""
        index = np.indices(stern.end.shape)
        ends = np.maximum(stern.end, 0)
        astern = (stern.end >= 0) & (
            self.grid.lines[2][ends] - rear <= 2 * _ASTERN * self.hull.length)
        lit = astern & self.hull.lights[index[0], index[1], ends]
        area = np.outer(self.grid.widths[0], self.grid.widths[1])
        if not lit.any() or area[lit].sum() < _LIT * area[astern].sum():
            return None
        return lit[self.half:]

    def _stern_columns(self) -> "_Stern | None":
        hull, half = self.hull, self.half
        occupied, own, usable, _ = hull.back()
        end = np.where(occupied.any(2), occupied.argmax(2), -1)
        if not (end >= 0).any():
            return None
        # not to be overwritten: functional blocks, glowing ones and the room in front of side
        # doors
        bad = self.taken | hull.occupied & ~hull.full
        if hull.cut:
            bad &= ~(hull.wedges | hull.lights) | self.taken
        for cube in self.cubes:
            lower, upper = cube.box
            if cube.name == "Hangar" and cube.look // 2 == 2:  # its door looks to the side
                outside = (slice(upper[0], None) if lower[0] >= self.grid.shape[0] // 2
                           else slice(0, lower[0]))
                region = outside, slice(lower[1], upper[1]), slice(lower[2], upper[2])
                bad[region] |= ~hull.occupied[region]
        return _Stern(self.grid, end, usable & ~self.taken, own & ~self.taken, bad, occupied, half,
                      hull.length, 0.6 * hull.skin)

    def _run(self, stern: "_Stern", patch: tuple, wanted: float) -> float:
        """How deep an engine of this face gets, about `wanted` at most."""
        _, _, last, lower, upper = patch
        lines = self.grid.lines[2]
        region = slice(lower[0], upper[0]), slice(lower[1], upper[1])
        level = int(stern.back[region].min())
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
        # no further back than the outermost cell of the face, on the other side as well
        level = int(stern.back[region].min())
        reached = int(np.searchsorted(lines, lines[level] + wanted - 1e-9))
        layer = max(level + 1, min(reached, self.grid.shape[2]))
        # the colour that most of the face had
        columns = np.indices(ends.shape)
        shades = self.hull.back()[3][columns[0] + x0, columns[1] + y0, ends]
        area = np.outer(self.grid.widths[0][x0:x1], self.grid.widths[1][y0:y1])
        colour = None
        if (shades >= 0).any():
            colour = self.hull.colors[int(np.bincount(shades[shades >= 0], area[shades >= 0]).argmax())]
        # behind it hull closes a mouth down to its bottom, and further by the room that the
        # engine takes outside of the hull: else such ships would get more of everything
        air = float(((lines[ends] - lines[level]) * area).sum() / area.sum())
        closed = last if ends.max() > level else layer
        while (closed < self.grid.shape[2] and lines[closed] - lines[level] < wanted + air
               and stern.solid[region][..., closed].all()):
            closed += 1
        if layer < closed:
            for box in self._mirrored(((x0, y0, layer), (x1, y1, closed))):
                self.free[_slices(box)] = False
                self.taken[_slices(box)] = True
                self.plugs.append((box, colour))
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


def _groups(items: list, linked) -> list:
    """The items in groups that hang together."""
    groups: list[list] = []
    for item in items:
        own = [g for g in groups if any(linked(item, other) for other in g)]
        groups = [g for g in groups if all(g is not o for o in own)]
        groups.append([*(i for g in own for i in g), item])
    return groups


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
                 length: float, least: float):
        self.grid, self.end, self.half, self.least = grid, end, half, least
        # a mirrored pair begins where the first of its two housings does
        self.back = np.minimum(end, end[::-1]) if half else end
        if half:  # both sides have to take the mirror image
            usable, solid = usable & usable[::-1], solid & solid[::-1]
        self.usable, self.solid = usable, solid
        lines = grid.lines[2]
        layers = occupied.shape[2]
        none = np.zeros((*end.shape, 1), np.int32)
        bad_before = np.concatenate([none, np.cumsum(bad, 2, dtype=np.int32)], 2)
        empty_before = np.concatenate([none, np.cumsum(~occupied, 2, dtype=np.int32)], 2)
        rim = self._rims(_MOUTH * length)
        # per level of a back face: the last level it covers, and the columns that allow it
        self.levels = []
        for level in np.unique(end[end >= 0]).tolist():
            # the columns that end within a step, and as a second choice also those of a mouth
            within = None
            for step in (_STEP, _CUP):
                last = int(np.searchsorted(lines, lines[level] + step * length, "right")) - 1
                last = min(max(last, level), layers - 1)
                columns = (end >= level) & (end <= last)
                if within is None:
                    within = columns
                else:
                    columns &= within | (rim <= lines[level] + _RIM * length)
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
        self.largest = {}  # per level the largest face found; closing columns never adds one
        self.open = np.ones((len(self.widths[0]), len(self.widths[1])), bool)

    def _rims(self, reach: float) -> np.ndarray:
        """Per column how far forward the lower of the rims on two opposite sides lies, on the
        better of the two axes: an engine that begins there cannot be seen from the side."""
        back = np.where(self.end >= 0, self.grid.lines[2][self.end], np.inf)
        result = np.full(back.shape, np.inf)
        for axis in (0, 1):
            ends, centres = np.moveaxis(back, axis, 0), self.grid.lines[axis]
            sides = []
            for order in (1, -1):
                found = np.empty(ends.shape)
                for i in range(len(ends)):
                    lowest, open_ = ends[i].copy(), np.isfinite(ends[i])
                    j = i + order
                    while 0 <= j < len(ends) and abs(centres[j] - centres[i]) <= reach:
                        open_ &= np.isfinite(ends[j])  # not across a gap to the next housing
                        if not open_.any():
                            break
                        lowest = np.where(open_, np.minimum(lowest, ends[j]), lowest)
                        j += order
                    found[i] = lowest
                sides.append(found)
            result = np.minimum(result, np.moveaxis(np.maximum(*sides), 0, axis))
        return np.maximum(result, result[::-1]) if self.half else result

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

    def close(self, patch, margin: float) -> None:
        """No further engine on this one, or closer than this share of its shorter edge."""
        _, _, _, lower, upper = patch
        edges = [float(self.grid.widths[a][lower[a]:upper[a]].sum()) for a in (0, 1)]
        if self.half and lower[0] == self.half:
            edges[0] *= 2
        margin = margin * min(edges)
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
        # of equal faces the one that sticks out least
        if best is None or (score, level) > best[:2]:
            best = score, level, last, (x0 + half, y0), (x1 + half, y1)

    found = {}  # neighbouring levels often allow the same columns
    for level, last, mask in stern.levels:
        mask = mask & stern.open
        bound = min(float(across @ mask @ high) * (2 if half else 1),
                    stern.largest.get((level, last), np.inf))
        if bound > 0:
            found[mask.tobytes()] = bound, level, last, mask
    for bound, level, last, mask in sorted(found.values(), key=lambda f: -f[0]):
        if best is not None and bound < best[0]:
            break
        largest = 0.0
        if half:  # one engine across the mirror plane
            prefix = np.where(mask.all(0), len(mask), mask.argmin(0))
            reach = np.concatenate([[0], np.cumsum(across)])
            for y0 in np.flatnonzero(prefix):
                run = np.minimum.accumulate(prefix[y0:])
                areas = reach[run] * np.cumsum(high[y0:])
                y1 = int(areas.argmax())
                largest = max(largest, 2 * float(areas[y1]))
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
            largest = max(largest, float(
                across[a + low[0]:a + up[0]].sum() * high[b + low[1]:b + up[1]].sum()))
        stern.largest[level, last] = largest
    return best
