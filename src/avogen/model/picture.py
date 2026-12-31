"""Pictures of a ship without the app: a sheet of views, next to the template if there is one."""

import functools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices
from avogen.build import turrets
from avogen.build.guns import TURRET_BASE
from avogen.build.hull import GLOW_TYPES
from avogen.shipfile import Block, Ship

# where the eye is, seen from the ship; without perspective from the sides
VIEWS = {
    "vorn": (0, 0, 1), "hinten": (0, 0, -1), "links": (1, 0, 0), "rechts": (-1, 0, 0),
    "oben": (0, 1, 0), "unten": (0, -1, 0),
    "vorn links": (0.75, 0.45, 1), "hinten links": (0.75, 0.45, -1),
    "unten links": (0.75, -0.6, 0.8),
}
_BACK = np.array((40, 46, 56), np.uint8)
_LIGHT = np.array((0.45, 0.8, 0.4)) / np.linalg.norm((0.45, 0.8, 0.4))
_GLOWING = frozenset(GLOW_TYPES.values())


@functools.lru_cache(maxsize=None)
def _faces(type_id: int, look: int, up: int):
    """(corners in a unit cube, triangles) of a block, the triangles turned outwards."""
    cube = Block(0, -1, (0, 0, 0), (1, 1, 1), type_id, 0, look, up, "")
    corners = np.array(block_vertices(cube), float)
    hull = ConvexHull(corners)
    triangles = []
    for a, b, c in hull.simplices:
        normal = np.cross(corners[b] - corners[a], corners[c] - corners[a])
        inward = normal @ (corners.mean(0) - corners[a]) > 0
        triangles.append((a, c, b) if inward else (a, b, c))
    return corners, np.array(triangles)


def triangles(ship: Ship) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(corners n x 3 x 3, colours n x 3, whether it glows), the turrets included."""
    points, colors, glows = [], [], []
    for b in ship.blocks + turrets.shown(ship):
        corners, faces = _faces(b.type, b.look, b.up)
        points.append((np.array(b.lower) + corners * np.array(b.size))[faces])
        color = "ff606060" if b.type == TURRET_BASE else b.color
        colors += [[int(color[i:i + 2], 16) for i in (2, 4, 6)]] * len(faces)
        glows += [b.type in _GLOWING] * len(faces)
    return np.concatenate(points), np.array(colors, float), np.array(glows)


def view(scene, eye, size=(640, 480), middle=None, width=None) -> Image.Image:
    """The ship from this direction, without perspective. middle, width: what is to be seen of
    it, in ship units; None: all of it."""
    points, colors, glows = scene
    back = np.array(eye, float) / np.linalg.norm(eye)
    # the bow is up when it is seen from above or below
    above = (0, 1, 0) if abs(back[1]) < 0.99 else (0, 0, 1)
    right = np.cross(above, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    flat = points @ np.stack([right, up, back], 1)
    low, high = flat.reshape(-1, 3).min(0), flat.reshape(-1, 3).max(0)
    focus = (low + high) / 2 if middle is None else np.array(middle) @ np.stack([right, up, back], 1)
    wide, tall = size
    scale = 0.94 * min(wide / (high[0] - low[0]), tall / (high[1] - low[1])) if (
        width is None) else wide / width
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # light from above, and a little from where the eye is
    shade = 0.42 + 0.4 * np.maximum(normals @ _LIGHT, 0) + 0.22 * np.maximum(normals @ back, 0)
    shade = np.where(glows, 0.55 + 0.6 * shade, shade)
    drawn = np.clip(colors * shade[:, None], 0, 255).astype(np.uint8)
    image = np.tile(_BACK, (tall, wide, 1))
    depth = np.full((tall, wide), -np.inf)
    sx = wide / 2 + (flat[..., 0] - focus[0]) * scale
    sy = tall / 2 - (flat[..., 1] - focus[1]) * scale
    for k in np.flatnonzero(normals @ back > 1e-6):
        x, y, z = sx[k], sy[k], flat[k, :, 2]
        x0, x1 = max(int(x.min()), 0), min(int(x.max()) + 2, wide)
        y0, y1 = max(int(y.min()), 0), min(int(y.max()) + 2, tall)
        area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
        if x0 >= x1 or y0 >= y1 or abs(area) < 1e-9:
            continue
        px, py = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        b = ((px - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (py - y[0])) / area
        c = ((x[1] - x[0]) * (py - y[0]) - (px - x[0]) * (y[1] - y[0])) / area
        far = z[0] + b * (z[1] - z[0]) + c * (z[2] - z[0])
        part = depth[y0:y1, x0:x1]
        seen = (b >= -1e-6) & (c >= -1e-6) & (b + c <= 1 + 1e-6) & (far > part)
        part[seen] = far[seen]
        image[y0:y1, x0:x1][seen] = drawn[k]
    return Image.fromarray(image)


def sheet(ship: Ship, path: Path, templates: dict[str, Path] | None = None,
          views=tuple(VIEWS), size=(640, 480), columns: int = 3, middle=None, width=None) -> None:
    """All views with their names. templates: pictures by the view they show; each is put next
    to that view."""
    scene = triangles(ship)
    tiles = []
    for name in views:
        tile = view(scene, VIEWS[name], size, middle, width)
        ImageDraw.Draw(tile).text((8, 6), name, fill="white")
        tiles.append(tile)
        if templates and name in templates:
            with Image.open(templates[name]) as image:
                image = image.convert("RGBA")
            image.thumbnail(size)
            tile = Image.new("RGB", size, "white")
            tile.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2), image)
            ImageDraw.Draw(tile).text((8, 6), f"Vorlage {name}", fill="black")
            tiles.append(tile)
    columns = min(columns, len(tiles))
    rows = -(-len(tiles) // columns)
    whole = Image.new("RGB", (columns * size[0], rows * size[1]))
    for n, tile in enumerate(tiles):
        whole.paste(tile, (n % columns * size[0], n // columns * size[1]))
    whole.save(path)
