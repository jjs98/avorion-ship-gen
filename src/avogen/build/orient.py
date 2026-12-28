"""Straighten a mesh along its own axis and put the bow to +z, the front in the game.

The mirror plane of a ship gives its long axis, the slender end is the bow.
"""

import math
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

BOW_NOTE = "Vorn und hinten sind nicht sicher erkannt. Falls nötig: Bug/Heck tauschen."
# surface points: to compare against, for the coarse search and for the fine one
_POINTS, _COARSE_POINTS, _FINE_POINTS = 6000, 1200, 3000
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
# 90 degrees about the up axis, (x, y, z) -> (z, y, -x): swaps length and width
QUARTER_TURN = ((0, 0, 1, 0), (0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 0, 1))


@dataclass
class Alignment:
    mesh: trimesh.Trimesh  # the given one if nothing is turned
    yaw: float  # degrees it was turned about the y axis
    mirror: float | None  # x of the mirror plane, None if none was found
    bow: float  # how clearly the bow was told from the stern, sign before turning
    notes: list[str]
    matrix: np.ndarray  # turns the given mesh into the aligned one


def align(mesh: trimesh.Trimesh, turn: bool = False, drawn: bool = False) -> Alignment:
    """Mirror plane to x = const, then `turn` (length and width swapped), then the bow to +z.
    After a turn only a plane across the first one can be the mirror plane. A shape made from
    drawings (drawn) is only turned around if the bow is sure to be at -z: else it stays as
    drawn."""
    given = mesh
    total = np.eye(4)
    yaw, mirror = _mirror_plane(mesh)
    if yaw:
        angle = math.radians(yaw)
        normal = np.array([math.cos(angle), 0.0, -math.sin(angle)])
        matrix = np.eye(4)
        matrix[:3, :3] = [normal, [0, 1, 0], [math.sin(angle), 0, math.cos(angle)]]
        mesh = mesh.copy()
        mesh.apply_transform(matrix)
        total = matrix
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
        self.normals = np.asarray(mesh.face_normals)[faces]
        self.size = float(np.ptp(self.points, axis=0).max())
        self.tree = cKDTree(self.points)

    def __call__(self, yaw: float, offset: float, count: int, tolerance: float) -> float:
        """Share of the points with normal that are on the shape again when mirrored."""
        angle = math.radians(yaw)
        n = np.array([math.cos(angle), 0.0, -math.sin(angle)])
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

    def length(self, yaw: float) -> float:
        """Length along z relative to the width, after turning by yaw."""
        angle = math.radians(yaw)
        x = self.points[:, 0] * math.cos(angle) - self.points[:, 2] * math.sin(angle)
        z = self.points[:, 0] * math.sin(angle) + self.points[:, 2] * math.cos(angle)
        return float(np.ptp(z) / max(np.ptp(x), 1e-12))


def _mirror_plane(mesh) -> tuple[float, float | None]:
    """(degrees to turn about y, x of the mirror plane after turning or None)."""
    mirror = _Mirror(mesh)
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
        return 0.0, None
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
        return 0.0, None
    angle = math.radians(yaw)
    centre = mirror.centre[0] * math.cos(angle) - mirror.centre[2] * math.sin(angle)
    return yaw, float(centre + offset)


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
