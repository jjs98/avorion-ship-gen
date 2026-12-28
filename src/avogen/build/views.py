"""Several images of one ship: lay shapes flat, compare them with all images, find up."""

import functools
import math
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import trimesh

from avogen.build import colors as coloring
from avogen.build.camera import (
    Camera, find_camera, front_view, quick_cameras, refine_camera, view_axes,
)

# an image from above gives a standing shape: (x, y, z) -> (x, z, -y), the viewer's side is up
LAY_FLAT = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
# 180 degrees about the long axis
TURNED_OVER = np.diag([-1.0, -1.0, 1.0, 1.0])
# a shape this much higher than deep may be a lying ship that stands; one image alone lays it
# down only if it is this flat (depth against the smaller other side)
_HIGHER, _SLAB = 1.15, 0.6
# the image of a standing shape looks at its flat side, at most this many degrees beside it
_FLAT_ON, _FITS = 35.0, 0.75
# images from steeper than this show neither side of a ship as the upper one
_VERTICAL, _LEVEL = 70.0, 10.0
_PROCESSES = 10
# shapes are ranked roughly first: at most this many, this close to the best, are searched well
_FINALISTS, _CLOSE = 2, 0.03
# standing and lying fit alike within this much
_ALIKE = 0.005


def can_lie(extents) -> bool:
    """Whether a shape is so much higher than deep that it may be a lying ship that stands."""
    return bool(extents[1] > _HIGHER * extents[2])


def stand_up(mesh, mask: np.ndarray | None) -> np.ndarray:
    """The turn that lays a standing shape flat, judged by the one image it was made from.

    That needs clear signs, as a ship may well be tall: the depth is far smaller than both
    other sides, and the image looks at that flat side.
    """
    width, height, depth = mesh.extents
    if mask is None or not can_lie(mesh.extents) or depth > _SLAB * min(width, height):
        return np.eye(4)
    camera = front_view(mesh, mask)
    flat_on = (camera.score >= _FITS
               and view_axes(camera.yaw, camera.pitch)[2][2] >= math.cos(math.radians(_FLAT_ON)))
    return LAY_FLAT.copy() if flat_on else np.eye(4)


@functools.lru_cache(maxsize=1)
def _load(path: str):
    return trimesh.load(path, force="mesh")


def _placed(path: str, matrix: np.ndarray):
    mesh = _load(path)
    if not np.array_equal(matrix, np.eye(4)):
        mesh = mesh.copy()
        mesh.apply_transform(matrix)
    return mesh


def _camera(path: str, matrix: np.ndarray, mask: np.ndarray, starts=None) -> Camera:
    mesh = _placed(path, matrix)
    return find_camera(mesh, mask) if starts is None else refine_camera(mesh, mask, starts)


def _quick(path: str, matrix: np.ndarray, masks: list) -> list[tuple]:
    return quick_cameras(_placed(path, matrix), masks)


def analyse(path: str, matrix: np.ndarray, pictures: list, found: list) -> coloring.ImageColors:
    """The colours of all images on a mesh file in this pose."""
    return coloring.analyse_images(_placed(str(path), matrix), pictures, found)


def moved(analysis: coloring.ImageColors, matrix: np.ndarray) -> coloring.ImageColors:
    """The analysis after the mesh was turned about the up axis."""
    rotation = np.asarray(matrix)[:3, :3].T
    return replace(
        analysis, points=analysis.points @ rotation, normals=analysis.normals @ rotation,
        camera=turned(analysis.camera, matrix))


class Stopped(RuntimeError):
    """The search was stopped before it was done."""


@contextmanager
def _processes(count: int):
    """Yields submit(function, tasks, stop) -> collect(), for up to count tasks at once."""
    workers = min(count, _PROCESSES, max((os.cpu_count() or 2) - 1, 1))
    pool = ProcessPoolExecutor(workers) if workers > 1 else None

    def submit(function, tasks, stop=None):
        calls = [
            pool.submit(function, str(path), *rest).result if pool
            else functools.partial(function, str(path), *rest)
            for path, *rest in tasks]

        def collect():
            results = []
            for call in calls:
                if stop and stop():
                    raise Stopped()
                results.append(call())
            return results

        return collect

    try:
        yield submit
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
        else:
            _load.cache_clear()


@contextmanager
def searching(tasks: list[tuple]):
    """The camera of every (mesh file, turn of the mesh, mask of an image[, rough cameras to
    start from]): searched in own processes while the block runs, and returned by the
    function it yields."""
    with _processes(len(tasks)) as submit:
        yield submit(_camera, tasks)


def analyse_each(tasks: dict, stop=None):
    """(key, analysis) for the arguments of analyse by key, all in the same processes."""
    with _processes(len(tasks)) as submit:
        pending = {key: submit(analyse, [task], stop) for key, task in tasks.items()}
        for key, collect in pending.items():
            yield key, collect()[0]


def search_each(groups: dict, stop=None):
    """(key, cameras) for the tasks of every group, in order, all in the same processes."""
    with _processes(sum(map(len, groups.values()))) as submit:
        pending = {key: submit(_camera, tasks, stop) for key, tasks in groups.items()}
        for key, collect in pending.items():
            yield key, collect()


def cameras(tasks: list[tuple]) -> list[Camera]:
    with searching(tasks) as found:
        return found()


@dataclass
class Choice:
    """The shape of a job with several images; shapes and images by image number."""

    shape: int  # the one whose outlines overlap all images best
    # whether a shape has to be laid flat; those that may be are decided when first needed
    laid: dict[int, bool]
    cameras: dict[tuple[int, bool], dict[int, Camera]]  # searched already: (shape, laid)
    starts: dict[tuple[int, bool], dict[int, tuple]]  # rough views of every such variant


def choose(meshes: dict[int, Path], masks: dict[int, np.ndarray], stop=None) -> Choice:
    """Compare every shape, standing and also laid flat if it may be a lying ship, with all
    images: roughly first, then the leading ones with the cameras that also give the colours.
    """
    images = sorted(masks)
    extents = {n: trimesh.load(path, force="mesh").extents for n, path in meshes.items()}
    variants = [
        (n, laid) for n in sorted(meshes)
        for laid in ((False, True) if can_lie(extents[n]) else (False,))]

    def tasks(chosen):
        return [
            (meshes[n], LAY_FLAT if laid else np.eye(4), masks[i])
            for n, laid in chosen for i in images]

    def by_variant(chosen, values):
        values = iter(values)
        return {variant: {i: next(values) for i in images} for variant in chosen}

    with _processes(len(variants) * len(images)) as submit:
        # one task per pose: its mesh is loaded and sampled once for all images
        rough_found = dict(zip(variants, (
            dict(zip(images, found)) for found in submit(_quick, [
                (meshes[n], LAY_FLAT if laid else np.eye(4), [masks[i] for i in images])
                for n, laid in variants], stop)())))
        quick = {v: float(np.mean([c.score for c, _ in rough_found[v].values()])) for v in variants}
        starts = {v: {i: views for i, (_, views) in rough_found[v].items()} for v in variants}
        rough = {n: max(quick[v] for v in variants if v[0] == n) for n in meshes}
        leading = sorted(sorted(meshes), key=lambda n: -rough[n])[:_FINALISTS]
        leading = [n for n in leading if rough[n] >= max(rough.values()) - _CLOSE]
        finalists = [v for v in variants if v[0] in leading]
        # the full search, as colours react to the smallest differences of a camera
        found = by_variant(finalists, submit(_camera, tasks(finalists), stop)())
    laid = {n: False for n in sorted(meshes) if (n, True) not in starts}
    for n in leading:
        if n not in laid:
            laid[n] = lies(found[n, False], found[n, True], meshes[n], masks.get(n))
    best = max(sorted(leading), key=lambda n: _fit(found[n, laid[n]]))
    return Choice(best, laid, found, starts)


def _fit(cameras: dict[int, Camera]) -> float:
    return float(np.mean([c.score for c in cameras.values()]))


def lies(standing: dict, flat: dict, mesh: Path, mask: np.ndarray | None) -> bool:
    """Whether a shape has to be laid flat, by the cameras of all images on both poses. If
    they fit alike, its own image tells (mask)."""
    more = _fit(flat) - _fit(standing)
    if abs(more) >= _ALIKE:
        return more > 0
    turn = stand_up(trimesh.load(mesh, force="mesh"), mask)
    return not np.array_equal(turn, np.eye(4))


def turned(camera: Camera, matrix: np.ndarray) -> Camera:
    """The camera after the mesh was turned about the up axis."""
    degrees = math.degrees(math.atan2(matrix[0][2], matrix[2][2]))
    return replace(
        camera, yaw=(camera.yaw + degrees) % 360,
        rivals=tuple(turned(rival, matrix) for rival in camera.rivals))


def upside_down(found: list[Camera]) -> bool:
    """Whether the images that show the ship obliquely look at it mostly from below, which
    photos rarely do: then it is the shape that is turned over."""
    above = below = 0.0
    for camera in found:
        if _LEVEL < abs(camera.pitch) < _VERTICAL:
            if camera.pitch > 0:
                above += camera.score
            else:
                below += camera.score
    return below > above
