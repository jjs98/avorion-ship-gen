"""Straighten a mesh along its own axis and put the bow to +z, the front in the game.

The mirror plane of a ship gives its long axis, the slender end is the bow. A shape that keeps
the tilt of its image is rolled until that plane is vertical and pitched until its flat decks
are level.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import trimesh
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from avogen.build import views
from avogen.build.camera import Camera, view_angles, view_axes
from avogen.build.colors import SURE_SCORE

BOW_NOTE = "Vorn und hinten sind nicht sicher erkannt. Falls nötig: Bug/Heck tauschen."
# surface points: to compare against, for the coarse search and for the fine one
_POINTS, _COARSE_POINTS, _FINE_POINTS = 6000, 1200, 3000
# for the coarse search over all normals
_COARSEST_POINTS = 500
# distance that still counts as "on the shape", as a share of its size: coarse and fine
_WIDE, _NARROW = 0.04, 0.02
# a mirror plane is believed from this quality on, and turning needs this much more
_PLANE, _BETTER = 0.4, 0.05
# planes this close to the best one are equally good: then the length lies along z
_TIE = 0.03
# turns below this many degrees must be clearly better than the best unturned plane
_SMALL_TURN = 3.5
# an offset of the plane this small (share of the size) is the middle of the bounds
_MIDDLE = 0.004
# the bow value of a shape that looks the same from both ends is about zero
_NO_BOW = 0.02
# below a probability of 0.75 the bow is not sure
_UNSURE = math.log(3)
# a bent mesh: points and slices to find its middle line; shares of the length: the largest and the
# least bend, and from where on a point has no counterpart; what is left of the asymmetry
_BEND_POINTS, _BEND_SLICES = 40_000, 20
_BEND_MOST, _BEND_LEAST, _BEND_FAR, _BEND_GAIN = 0.08, 0.015, 0.03, 0.87
# a camera this close to abeam (tangent) does not tell the ends apart
_FROM_THE_SIDE = 0.25
# roll and pitch are searched up to this many degrees, smaller ones than _SMALL_TILT are kept
_MAX_TILT, _SMALL_TILT = 45.0, 2.5
# a tilted mirror plane has to be this much better than the best vertical one
_TILT_BETTER = 0.03
# a surface is level within a few degrees (gaussian width); to pitch a ship, this share of
# its surface has to be level afterwards, and that many times more than before. Of 39 real
# shapes the tilted ones had 0.07 to 0.20 and 2 to 17 times more, level ones at most 1.6.
# A rolled ship has a tilted image for sure and is turned anyway: then less is enough
_FLAT_SPREAD, _FLAT_SHARE, _FLAT_GAIN, _ROLLED_GAIN = 4.0, 0.05, 1.8, 1.1
# two peaks of nearly the same size, up to so many degrees apart, one made by surfaces facing
# up and one by surfaces facing down, are a top and a bottom that slope towards each other:
# then the middle between them is level, not one of the two
_PARTNER, _PARTNERS_APART = 0.75, 45.0
# and the ship must not get much higher by it; antennas make some higher when level
_HIGHER = 1.2
# 90 degrees about the up axis, (x, y, z) -> (z, y, -x): swaps length and width
QUARTER_TURN = ((0, 0, 1, 0), (0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 0, 1))


@dataclass
class Alignment:
    mesh: trimesh.Trimesh  # the given one if nothing is turned
    yaw: float  # degrees it was turned about the y axis; a tilted ship is turned by more
    mirror: float | None  # x of the mirror plane, None if none was found
    bow: float  # how clearly the bow was told from the stern, sign before turning
    notes: list[str]
    matrix: np.ndarray  # turns the given mesh into the aligned one


def align(mesh: trimesh.Trimesh, turn: bool = False, drawn: bool = False) -> Alignment:
    """Mirror plane to x = const, then `turn` (length and width swapped), then the bow to +z.
    After a turn only a plane across the first one can be the mirror plane. A shape made from
    drawings (drawn) is only turned around if the bow is sure to be at -z: else it stays as
    drawn. It is level already, so it is neither rolled nor pitched."""
    given = mesh
    total = np.eye(4)
    search = _Mirror(mesh)
    yaw, mirror, quality = _mirror_plane(search)
    tilt = None if drawn else _tilt(search, yaw, mirror, quality)
    if tilt is not None:
        yaw, matrix = tilt
    elif yaw:
        angle = math.radians(yaw)
        matrix = np.eye(4)
        matrix[:3, :3] = [_normal(yaw), [0, 1, 0], [math.sin(angle), 0, math.cos(angle)]]
    if tilt is not None or yaw:
        mesh = mesh.copy()
        mesh.apply_transform(matrix)
        total = matrix
        if tilt is not None:
            mirror = _unturned_plane(mesh)
    if mirror is not None:
        middle = float(mesh.bounds[:, 0].mean())
        if abs(mirror - middle) < _MIDDLE * float(mesh.extents.max()):
            mirror = middle
    if turn:
        mesh = mesh.copy()
        mesh.apply_transform(QUARTER_TURN)
        total = np.array(QUARTER_TURN) @ total
        # the old plane lies across the ship now; one of a ship that is also the same
        # front and back lies along it
        mirror = _unturned_plane(mesh)

    value = bow(mesh)
    if value > (_UNSURE if drawn else _NO_BOW):
        mesh = mesh.copy() if mesh is given else mesh
        mesh.apply_transform(np.diag([-1.0, 1.0, -1.0, 1.0]))
        total = np.diag([-1.0, 1.0, -1.0, 1.0]) @ total
        mirror = None if mirror is None else -mirror
    notes = [BOW_NOTE] if abs(value) < _UNSURE else []
    return Alignment(mesh, yaw, mirror, value, notes, total)


def straighten(mesh: trimesh.Trimesh, mirror: float) -> trimesh.Trimesh | None:
    """The mesh with its middle line on the mirror plane if it was bent to one side like a
    banana, as shapes from one image can be; None if that makes it no clearly more symmetric.

    Every slice across the ship tells where its own middle is; parts of one side only do not
    count there, as they have no counterpart at any place."""
    points = np.asarray(trimesh.sample.sample_surface(mesh, _BEND_POINTS, seed=0)[0])
    points = points - (mirror, 0, 0)
    low, high = points[:, 2].min(), points[:, 2].max()
    length = high - low
    at = (points[:, 2] - low) / length
    steps = np.linspace(-_BEND_MOST, _BEND_MOST, 41)
    places, middles, weights = [], [], []
    for start in np.linspace(0, 1, _BEND_SLICES, endpoint=False):
        own = points[(at >= start) & (at < start + 1 / _BEND_SLICES)][:, :2] / length
        if len(own) < 60:
            continue
        tree = cKDTree(own)
        errors = np.array([_unlike(tree, own * (-1, 1) + (2 * step, 0)) for step in steps])
        places.append(start + 0.5 / _BEND_SLICES)
        middles.append(steps[errors.argmin()])
        # a slice that looks alike wherever it is mirrored says little
        weights.append(np.median(errors) - errors.min())
    if len(places) < _BEND_SLICES / 2:
        return None
    line = np.polynomial.Polynomial.fit(places, middles, 3, w=np.sqrt(weights), domain=(0, 1))
    bend = line(at) * length
    if np.ptp(line(np.array(places))) < _BEND_LEAST:
        return None

    def error(points):
        scaled = points / length
        return _unlike(cKDTree(scaled), scaled * (-1, 1, 1))

    straight = points - bend[:, None] * (1, 0, 0)
    if error(straight) > _BEND_GAIN * error(points):
        return None
    result = mesh.copy()
    vertices = np.array(result.vertices)
    vertices[:, 0] -= line((vertices[:, 2] - low) / length) * length
    result.vertices = vertices
    return result


def _unlike(tree: cKDTree, mirrored: np.ndarray) -> float:
    """How far the mirrored points are from the others, at most _BEND_FAR each."""
    return float(np.minimum(tree.query(mirrored)[0], _BEND_FAR).mean())


def stern_near(camera: Camera) -> np.ndarray | None:
    """The turn that puts the stern to the camera, for an image known to be taken from behind;
    None if the camera looks at the side or was not found."""
    towards = view_axes(camera.yaw, camera.pitch)[2]
    if camera.score < SURE_SCORE or abs(towards[2]) < _FROM_THE_SIDE * abs(towards[0]):
        return None
    side = -math.copysign(1.0, towards[2])
    return np.diag([side, 1.0, side, 1.0])


def moved(analysis, matrix: np.ndarray):
    """The colours of images (views.analyse) after the mesh was turned by matrix."""
    found = views.moved(analysis, matrix)
    rotation = np.asarray(matrix)[:3, :3]
    if np.allclose(rotation[1], (0, 1, 0)):
        return found
    # also rolled or pitched: views.moved only knows turns about the up axis for the camera
    return replace(found, camera=_turned_camera(analysis.camera, rotation))


def _turned_camera(camera: Camera, rotation: np.ndarray) -> Camera:
    yaw, pitch, roll = view_angles(
        view_axes(camera.yaw, camera.pitch, camera.roll) @ rotation.T)
    return replace(camera, yaw=yaw, pitch=pitch, roll=roll, rivals=tuple(
        _turned_camera(rival, rotation) for rival in camera.rivals))


def bow(mesh: trimesh.Trimesh) -> float:
    """Positive if the slender end is at -z. From the cross sections of 20 slices; the
    weights were fitted on real ships (88 % of 66 right)."""
    points = np.asarray(trimesh.sample.sample_surface(mesh, 40_000, seed=0)[0])
    z = points[:, 2]
    slices = np.clip(((z - z.min()) / max(np.ptp(z), 1e-12) * 20).astype(int), 0, 19)
    areas = np.zeros(20)
    for j in range(20):
        part = points[slices == j]
        if len(part) > 3:
            areas[j] = np.ptp(part[:, 0]) * np.ptp(part[:, 1])
    at = (np.arange(20) + 0.5) / 10 - 1
    front, back = areas[-5:].sum(), areas[:5].sum()
    return float(
        7.2 * (areas * at).sum() / max(areas.sum(), 1e-12)
        + 2.2 * (front - back) / max(front + back, 1e-12))


class _Mirror:
    """How well the surface lies on itself mirrored at a plane with a level normal."""

    def __init__(self, mesh):
        points, faces = trimesh.sample.sample_surface(mesh, _POINTS, seed=0)
        self.centre = mesh.bounds.mean(0)
        self.points = np.asarray(points) - self.centre
        self.vertices = np.asarray(mesh.vertices) - self.centre
        self.normals = np.asarray(mesh.face_normals)[faces]
        self.size = float(np.ptp(self.points, axis=0).max())
        self.tree = cKDTree(self.points)

    def __call__(self, yaw: float, offset: float, count: int, tolerance: float) -> float:
        """Share of the points with normal that are on the shape again when mirrored."""
        return self.at(_normal(yaw), offset, count, tolerance)

    def at(self, n: np.ndarray, offset: float, count: int, tolerance: float) -> float:
        """The same for a plane with any normal."""
        points, normals = self.points[:count], self.normals[:count]
        mirrored = points - 2 * (points @ n - offset)[:, None] * n
        reach = tolerance * self.size
        distance, nearest = self.tree.query(mirrored, distance_upper_bound=3 * reach)
        near = nearest < len(self.points)
        turned = normals[near] - 2 * (normals[near] @ n)[:, None] * n
        alike = np.clip((turned * self.normals[nearest[near]]).sum(1), 0, 1)
        return float((np.exp(-(distance[near] / reach) ** 2) * alike).sum() / len(points))

    def offsets(self, yaw: float) -> list[float]:
        angle = math.radians(yaw)
        along = self.points[:, 0] * math.cos(angle) - self.points[:, 2] * math.sin(angle)
        return [start + step * self.size
                for start in (along.mean(), (along.min() + along.max()) / 2)
                for step in (-0.04, -0.02, 0.0, 0.02, 0.04)]

    def coarse(self, yaw: float) -> tuple[float, float, float]:
        return max(
            (self(yaw, d, _COARSE_POINTS, _WIDE), yaw, d) for d in self.offsets(yaw))

    def fine(self, yaw: float, offset: float) -> tuple[float, float, float]:
        """(quality, yaw, offset) of the best plane near the given one."""
        unit = np.array([1.0, 0.01 * self.size])
        start = np.array([yaw, offset]) / unit
        found = minimize(
            lambda v: -self(*(v * unit), _FINE_POINTS, _NARROW), start, method="Nelder-Mead",
            options={"initial_simplex": start + [[0, 0], [3, 0], [0, 2]], "maxiter": 60,
                     "xatol": 0.05, "fatol": 1e-4}).x
        yaw, offset = found * unit
        return self(yaw, offset, _POINTS, _NARROW), float(yaw), float(offset)

    def unturned(self) -> tuple[float, float, float]:
        start = self.coarse(0.0)[2]
        found = minimize_scalar(
            lambda d: -self(0.0, d, _FINE_POINTS, _NARROW), method="bounded",
            bounds=(start - 0.03 * self.size, start + 0.03 * self.size),
            options={"xatol": 1e-4 * self.size}).x
        return self(0.0, found, _POINTS, _NARROW), 0.0, float(found)

    def tilted(self) -> list[tuple]:
        """(quality, yaw, roll, offset) of the best planes with any normal up to _MAX_TILT
        from level, best first."""
        def middle(yaw, roll):
            return float((self.points @ _normal(yaw, roll)).mean())

        coarse = sorted(
            ((self.at(_normal(y, r), middle(y, r), _COARSEST_POINTS, _WIDE), y, r)
             for y in range(-90, 90, 6) for r in range(-42, 43, 6)), reverse=True)
        starts: list[tuple] = []
        for plane in coarse:
            normal = _normal(*plane[1:])
            if all(abs(normal @ _normal(*s[1:])) < math.cos(math.radians(12)) for s in starts):
                starts.append(plane)
            if len(starts) == 3:
                break
        unit = np.array([1.0, 1.0, 0.01 * self.size])
        found = []
        for _, yaw, roll in starts:
            start = np.array([yaw, roll, middle(yaw, roll)]) / unit
            yaw, roll, offset = minimize(
                lambda v: -self.at(
                    _normal(v[0], v[1]), v[2] * unit[2], _FINE_POINTS, _NARROW),
                start, method="Nelder-Mead", options={
                    "initial_simplex": start + [[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 2]],
                    "maxiter": 120, "xatol": 0.05, "fatol": 1e-4}).x * unit
            found.append((
                self.at(_normal(yaw, roll), offset, _POINTS, _NARROW),
                float(yaw), float(roll), float(offset)))
        # a ship may have a level plane across its mirror plane: that one is not a roll
        return sorted((p for p in found if abs(p[2]) <= _MAX_TILT), reverse=True)

    def pitch(self, frame: np.ndarray, gain: float) -> float:
        """Degrees to turn about x, after turning by frame, that make the decks level; 0 if
        that is not clearly so."""
        normals = self.normals @ frame.T
        # only surfaces along the plane say something about the pitch
        normals = normals[np.abs(normals[:, 0]) < 0.3]
        angles = np.degrees(np.arctan2(normals[:, 2], normals[:, 1]))

        def share(off):
            return float(np.exp(-(off / _FLAT_SPREAD) ** 2).sum() / len(self.normals))

        def level(pitch):
            return share((angles + pitch + 45) % 90 - 45)  # to up, down, front or back

        def side(pitch):
            """1 if mostly surfaces facing up make that peak, -1 if facing down, else 0."""
            up = share((angles + pitch + 180) % 360 - 180)
            down = share((angles + pitch) % 360 - 180)
            return int(up > 3 * down) - int(down > 3 * up)

        vertices = self.vertices @ frame.T

        def height(pitch):
            angle = math.radians(pitch)
            return float(np.ptp(
                vertices[:, 1] * math.cos(angle) - vertices[:, 2] * math.sin(angle)))

        angles_tried = np.arange(-_MAX_TILT, _MAX_TILT + 0.25, 0.5)
        levels = np.array([level(angle) for angle in angles_tried])
        best = int(levels.argmax())
        peaks = [
            i for i in range(1, len(levels) - 1)
            if levels[i - 1] < levels[i] >= levels[i + 1]
            and levels[i] >= _PARTNER * levels[best]
            and 0 < abs(angles_tried[i] - angles_tried[best]) <= _PARTNERS_APART
            and side(angles_tried[i]) * side(angles_tried[best]) < 0]
        target = angles_tried[best]
        if peaks:
            target = (target + angles_tried[max(peaks, key=levels.__getitem__)]) / 2
        clear = (abs(target) >= _SMALL_TILT and levels[best] >= _FLAT_SHARE
                 and levels[best] >= gain * level(0.0)
                 and height(target) <= _HIGHER * height(0.0))
        return float(target) if clear else 0.0

    def length(self, yaw: float) -> float:
        """Length along z relative to the width, after turning by yaw."""
        angle = math.radians(yaw)
        x = self.points[:, 0] * math.cos(angle) - self.points[:, 2] * math.sin(angle)
        z = self.points[:, 0] * math.sin(angle) + self.points[:, 2] * math.cos(angle)
        return float(np.ptp(z) / max(np.ptp(x), 1e-12))


def _normal(yaw: float, roll: float = 0.0) -> np.ndarray:
    y, r = math.radians(yaw), math.radians(roll)
    return np.array([math.cos(r) * math.cos(y), math.sin(r), -math.cos(r) * math.sin(y)])


def _frame(normal: np.ndarray) -> np.ndarray:
    """Rows of the turn that takes this normal to x and keeps up up."""
    up = np.array([0.0, 1.0, 0.0]) - normal[1] * normal
    up /= np.linalg.norm(up)
    return np.stack([normal, up, np.cross(normal, up)])


def _tilt(mirror: _Mirror, yaw: float, offset: float | None, quality: float):
    """(degrees about y, matrix) for a shape that is rolled or pitched, else None. yaw, offset
    and quality are those of the best vertical mirror plane."""
    planes = mirror.tilted() or [(0.0, 0.0, 0.0, 0.0)]
    best = planes[0]
    rolled = (abs(best[2]) >= _SMALL_TILT and best[0] >= _PLANE
              and best[0] >= quality + _TILT_BETTER)
    if rolled:
        def length(plane):
            turned = mirror.vertices @ _frame(_normal(plane[1], plane[2])).T
            return np.ptp(turned[:, 2]) / max(np.ptp(turned[:, 0]), 1e-12)

        # a ship that is also the same front and back has two planes: the length lies along z
        _, yaw, roll, _ = max(
            (p for p in planes if p[0] >= best[0] - _TIE), key=length)
        frame = _frame(_normal(yaw, roll))
    elif offset is not None:
        frame = _frame(_normal(yaw))
    elif best[0] >= _PLANE:
        # a pitched ship may show its plane only to the finer search over all normals
        _, yaw, roll, _ = best
        frame = _frame(_normal(yaw, roll))
    else:
        return None
    pitch = mirror.pitch(frame, _ROLLED_GAIN if rolled else _FLAT_GAIN)
    if not rolled and not pitch:
        return None
    matrix = trimesh.transformations.rotation_matrix(math.radians(pitch), (1, 0, 0))
    matrix[:3, :3] = matrix[:3, :3] @ frame
    return yaw, matrix


def _mirror_plane(mirror: _Mirror) -> tuple[float, float | None, float]:
    """(degrees to turn about y, x of the mirror plane after turning or None, its quality) of
    the best vertical mirror plane."""
    coarse = sorted((mirror.coarse(float(yaw)) for yaw in range(-90, 90, 3)), reverse=True)
    starts: list[tuple] = []
    for plane in coarse:
        if all(min(abs(plane[1] - s[1]), 180 - abs(plane[1] - s[1])) > 12 for s in starts):
            starts.append(plane)
        if len(starts) == 3:
            break
    unturned = mirror.unturned()
    planes = [mirror.fine(yaw, offset) for _, yaw, offset in starts]
    planes = [_within_half_turn(p) for p in planes] + [unturned]
    best = max(planes)
    if best[0] < _PLANE:
        return 0.0, None, best[0]
    # a ship that is also the same front and back has two planes: the length lies along z
    across = [p for p in planes if p[0] >= best[0] - _TIE and abs(abs(p[1] - best[1]) - 90) < 20]
    quality, yaw, offset = max([best, *across], key=lambda p: mirror.length(p[1]))
    if abs(yaw) >= 1:
        longer = (unturned[0] >= best[0] - _TIE
                  and mirror.length(yaw) > 1.05 * mirror.length(0.0))
        # "without turning" means mirrored at the middle of the bounds
        if not longer and quality < mirror(0.0, 0.0, _POINTS, _NARROW) + _BETTER:
            quality, yaw, offset = unturned
    if abs(yaw) < 1 or (abs(yaw) < _SMALL_TURN and quality < unturned[0] + _BETTER):
        quality, yaw, offset = unturned
    if quality < _PLANE:
        return 0.0, None, quality
    angle = math.radians(yaw)
    centre = mirror.centre[0] * math.cos(angle) - mirror.centre[2] * math.sin(angle)
    return yaw, float(centre + offset), quality


def _unturned_plane(mesh) -> float | None:
    """x of the best mirror plane x = const, None if there is none."""
    mirror = _Mirror(mesh)
    quality, _, offset = mirror.unturned()
    return float(mirror.centre[0] + offset) if quality >= _PLANE else None


def _within_half_turn(plane: tuple) -> tuple:
    """The same plane with an angle in [-90, 90)."""
    quality, yaw, offset = plane
    turns = math.floor((yaw + 90) / 180)
    return quality, yaw - 180 * turns, offset * (-1) ** turns
