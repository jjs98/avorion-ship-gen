"""Several images of one ship: lay shapes flat, compare them with all images, find up."""

import functools
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh

from avogen.build.camera import Camera, find_camera, front_view, view_axes

# an image from above gives a standing shape: (x, y, z) -> (x, z, -y), the viewer's side is up
LAY_FLAT = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
# 180 degrees about the long axis
TURNED_OVER = np.diag([-1.0, -1.0, 1.0, 1.0])
# standing: this much higher than deep, and nearly as high as wide or higher
_HIGHER, _WIDE = 1.15, 0.9
# the image of a standing shape looks at its flat side, at most this many degrees beside it
_FLAT_ON, _FITS = 35.0, 0.75
# images from steeper than this show neither side of a ship as the upper one
_VERTICAL, _LEVEL = 70.0, 10.0
_PROCESSES = 10


def stand_up(mesh, mask: np.ndarray | None) -> np.ndarray:
    """The turn that lays a standing shape flat; mask is the ship in the image it was made
    from. A shape that is simply tall is not seen flat-on, and stays as it is."""
    width, height, depth = mesh.extents
    if mask is None or height <= _HIGHER * depth or height < _WIDE * width:
        return np.eye(4)
    camera = front_view(mesh, mask)
    flat_on = (camera.score >= _FITS
               and view_axes(camera.yaw, camera.pitch)[2][2] >= math.cos(math.radians(_FLAT_ON)))
    return LAY_FLAT.copy() if flat_on else np.eye(4)


@functools.lru_cache(maxsize=1)
def _load(path: str):
    return trimesh.load(path, force="mesh")


def _camera(path: str, matrix: np.ndarray, mask: np.ndarray) -> Camera:
    mesh = _load(path)
    if not np.array_equal(matrix, np.eye(4)):
        mesh = mesh.copy()
        mesh.apply_transform(matrix)
    return find_camera(mesh, mask)


def _run(function, tasks: list[tuple]) -> list:
    """function(*task) for every task, in own processes; the results in order."""
    workers = min(len(tasks), _PROCESSES, max((os.cpu_count() or 2) - 1, 1))
    if workers < 2:
        try:
            return [function(*task) for task in tasks]
        finally:
            _load.cache_clear()
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, *zip(*tasks)))


def cameras(tasks: list[tuple[Path, np.ndarray, np.ndarray]]) -> list[Camera]:
    """The camera of every (mesh file, turn of the mesh, mask of an image)."""
    return _run(_camera, [(str(path), matrix, mask) for path, matrix, mask in tasks])


def compare(
    meshes: dict[int, Path], masks: dict[int, np.ndarray], stand: bool
) -> dict[int, tuple[np.ndarray, dict[int, Camera]]]:
    """For every shape the turn that lays it flat (with stand) and the camera of every image
    on it; shapes and images by image number."""
    numbers = sorted(meshes)
    matrices = [
        stand_up(trimesh.load(meshes[n], force="mesh"), masks.get(n)) if stand else np.eye(4)
        for n in numbers]
    found = iter(cameras([
        (meshes[n], matrix, masks[image])
        for n, matrix in zip(numbers, matrices) for image in sorted(masks)]))
    return {
        n: (matrix, {image: next(found) for image in sorted(masks)})
        for n, matrix in zip(numbers, matrices)}


def turned(camera: Camera, matrix: np.ndarray) -> Camera:
    """The camera after the mesh was turned about the up axis."""
    degrees = math.degrees(math.atan2(matrix[0][2], matrix[2][2]))
    return replace(
        camera, yaw=(camera.yaw + degrees) % 360,
        rivals=tuple(turned(rival, matrix) for rival in camera.rivals))


def best(compared: dict[int, tuple[np.ndarray, dict[int, Camera]]]) -> int:
    """The shape whose outlines overlap all images best, the first of equals."""
    return max(
        sorted(compared), key=lambda n: np.mean([c.score for c in compared[n][1].values()]))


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
