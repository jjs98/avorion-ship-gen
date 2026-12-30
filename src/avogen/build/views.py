"""Several images of one ship: lay shapes flat, compare them with all images, find up."""

import functools
import math
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import trimesh

from avogen.build import colors as coloring
from avogen.build import sides
from avogen.build.camera import (
    Camera, find_camera, front_view, quick_cameras, refine_camera, view_axes,
)
from avogen.shape.cutout import COMBINED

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
# the shape made from all outlines fits them by construction, but has less detail: it has to
# fit this much better than every other shape. Measured: 0.22 better on a ship whose other
# shapes are all wrong, 0.01 better on one with a good shape
_COMBINED_BETTER = 0.05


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


def _told(path: str, matrix: np.ndarray, masks: list, labels: list) -> list[Camera]:
    mesh = _placed(path, matrix)
    return [sides.told(mesh, mask, label) if label else find_camera(mesh, mask)
            for mask, label in zip(masks, labels)]


def _quick(path: str, matrix: np.ndarray, masks: list) -> list[tuple]:
    return quick_cameras(_placed(path, matrix), masks)


def _side(path: str, matrix: np.ndarray, *args) -> tuple | None:
    return sides.fit(_placed(path, matrix), *args)


def _side_fits(path, matrix: np.ndarray, extents, masks: list, found: list, submit, stop=None):
    """sides.fit for all images on all sides that they could show instead, by image."""
    frames = sides.frames(np.abs(matrix[:3, :3]) @ extents, found)
    fits = iter(submit(_side, [
        (path, matrix, masks[k], found[k], axes) for k, own in frames.items() for axes in own
    ], stop)())
    return {k: [next(fits) for _ in own] for k, own in frames.items()}


def analyse(
    path: str, matrix: np.ndarray, pictures: list, found: list, fits: dict | None = None,
    stop=None, told=None,
) -> coloring.ImageColors:
    """The colours of all images on a mesh file in this pose. Images that were laid on one side
    but contradict each other are spread over the sides first; fits is what choose found out
    about that. told: the sides that images show, by number, if the user said so,
    None if of none: then all stay where they are. Raises Stopped if stop says
    so during a search for the sides."""
    mesh = _placed(str(path), matrix)
    if told is not None:
        # their side is sure, however thin the parts are that the outlines are compared by
        found = [
            replace(camera, score=max(camera.score, coloring.SURE_SCORE))
            if number in told and camera.score >= coloring.MIN_SCORE else camera
            for (number, _), camera in zip(pictures, found)]
        return coloring.analyse_images(mesh, pictures, found, other_sides=True,
            front=next((n for n, side in told.items() if side == "front"), None))
    count = sum(map(len, sides.frames(mesh.extents, found).values()))
    if fits is None and count:
        masks = [coloring.ship_mask(picture) for _, picture in pictures]
        with _processes(count) as submit:
            fits = _side_fits(
                path, matrix, _load(str(path)).extents, masks, found, submit, stop)
    found, notes = sides.settle(mesh, pictures, found, fits)
    used = [(picture, camera) for picture, camera in zip(pictures, found) if camera]
    result = coloring.analyse_images(mesh, *map(list, zip(*used)))
    return replace(result, notes=(*result.notes, *notes))


def moved(analysis: coloring.ImageColors, matrix: np.ndarray) -> coloring.ImageColors:
    """The analysis after the mesh was turned about the up axis."""
    rotation = np.asarray(matrix)[:3, :3].T
    dense = analysis.dense

    def turned_places(found):
        return tuple(
            (score, tuple((np.array(at) @ rotation).tolist()),
             tuple((np.array(normal) @ rotation).tolist()), size)
            for score, at, normal, size in found)

    if dense is not None:
        dense = dense[0] @ rotation, dense[1] @ rotation, *dense[2:]
    return replace(
        analysis, points=analysis.points @ rotation, normals=analysis.normals @ rotation,
        camera=turned(analysis.camera, matrix), dense=dense,
        guns=turned_places(analysis.guns), cockpits=turned_places(analysis.cockpits),
        dome=analysis.dome and (*turned_places([analysis.dome[:4]])[0], analysis.dome[4]))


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


def cameras(tasks: list[tuple]) -> list[Camera]:
    with searching(tasks) as found:
        return found()


# instead of "laid flat" of a shape: turned as the side says that its image shows
TOLD = "told"


@dataclass
class Choice:
    """The shape of a job with several images; shapes and images by image number."""

    shape: int  # the one whose outlines fit all images best
    # whether a shape has to be laid flat; those that may be are decided when first needed.
    # TOLD: it is turned by its matrix in poses
    laid: dict[int, bool | str]
    cameras: dict[tuple[int, bool], dict[int, Camera]]  # searched already: (shape, laid)
    starts: dict[tuple[int, bool], dict[int, tuple]]  # rough views of every such variant
    # what sides.settle needs, for the pose of the chosen shape
    sides: dict[tuple[int, bool], dict] = field(default_factory=dict)
    poses: dict[int, np.ndarray] = field(default_factory=dict)


def choose(meshes: dict[int, Path], masks: dict[int, np.ndarray], stop=None) -> Choice:
    """Compare every shape, standing and also laid flat if it may be a lying ship, with all
    images: roughly first, then the leading ones with the cameras that also give the colours.
    The shape made from all images (COMBINED) is always among those, and has to be clearly
    better than the others.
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
        quick = {v: _score([c for c, _ in rough_found[v].values()]) for v in variants}
        starts = {v: {i: views for i, (_, views) in rough_found[v].items()} for v in variants}
        rough = {n: max(quick[v] for v in variants if v[0] == n) for n in meshes}
        single = [n for n in sorted(meshes) if n != COMBINED]
        leading = sorted(single, key=lambda n: -rough[n])[:_FINALISTS]
        leading = [n for n in leading if rough[n] >= rough[leading[0]] - _CLOSE]
        leading += [COMBINED] * (COMBINED in meshes)
        finalists = [v for v in variants if v[0] in leading]
        # the full search, as colours react to the smallest differences of a camera
        found = by_variant(finalists, submit(_camera, tasks(finalists), stop)())
        laid = {n: False for n in sorted(meshes) if (n, True) not in starts}
        for n in leading:
            if n not in laid:
                laid[n] = lies(found[n, False], found[n, True], meshes[n], masks.get(n))
        scores = {n: _score(found[n, laid[n]].values()) for n in leading}
        if COMBINED in scores and len(scores) > 1:
            scores[COMBINED] -= _COMBINED_BETTER
        best = max(sorted(leading), key=scores.get)
        # while the processes are there
        pose = best, laid[best]
        fits = _side_fits(
            meshes[best], LAY_FLAT if laid[best] else np.eye(4), extents[best],
            [masks[i] for i in images], [found[pose][i] for i in images], submit, stop)
    return Choice(best, laid, found, starts, {pose: fits})


def choose_told(
    meshes: dict[int, Path], masks: dict[int, np.ndarray], told: dict[int, str], stop=None,
    combined: bool = False,
) -> Choice | None:
    """The same if the user said which side some images show: only the shapes of those images
    count. The one made from all images is taken if the sides were used for it (combined). None
    if there is no such shape."""
    poses = {n: sides.pose(told[n], masks[n]) for n in sorted(meshes) if n in told and n in masks}
    if combined:
        poses[COMBINED] = np.eye(4)
    if not poses:
        return None
    images = sorted(masks)
    # one task per shape: they can have millions of faces
    with _processes(len(poses)) as submit:
        values = submit(_told, [
            (meshes[n], poses[n], [masks[i] for i in images], [told.get(i) for i in images])
            for n in poses], stop)()
    found = {n: dict(zip(images, own)) for n, own in zip(poses, values)}
    scores = {n: _score(found[n].values()) for n in poses}
    return Choice(
        # its outlines are right; what the AI made of one image is a guess from the other sides
        COMBINED if combined else max(poses, key=scores.get), dict.fromkeys(poses, TOLD),
        {(n, TOLD): own for n, own in found.items()}, {}, poses=poses)


def _score(cameras) -> float:
    """How well a shape fits all images: the mean overlap, weighted evenly with the worst
    one, as a shape that contradicts one image is wrong however well it fits the others."""
    overlaps = [camera.score for camera in cameras]
    return float(np.mean(overlaps) + min(overlaps)) / 2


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
