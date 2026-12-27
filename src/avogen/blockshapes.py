"""Shape and orientation of Avorion blocks, as measured in the game (data/block_shapes.json)."""

import functools
import json
from pathlib import Path

from avogen.shipfile import Block, Vec3

SHAPES_FILE = Path(__file__).resolve().parents[2] / "data" / "block_shapes.json"
# orientation in which the file lists the corners of the shapes
DEFAULT_LOOK, DEFAULT_UP = 1, 3
# parts of type names, the longer ones before "Corner"
_NAMED_SHAPES = (
    "TwistedCorner1", "TwistedCorner2", "FlatCorner", "InnerCorner", "OuterCorner", "Corner", "Edge",
)


@functools.cache
def _data() -> dict:
    return json.loads(SHAPES_FILE.read_text(encoding="utf-8"))


def shape_of(type_id: int) -> str:
    """Name of the shape of a block type; unknown types are boxes."""
    return _data()["types"].get(str(type_id), "Box")


def shape_from_name(name: str) -> str:
    """Shape that the name of a block type says, for types that cannot be measured."""
    return next((shape for shape in _NAMED_SHAPES if shape in name), "Box")


def rotation(look: int, up: int) -> tuple[Vec3, Vec3, Vec3]:
    """Rows of the matrix that turns a shape from the default into the orientation look/up."""
    return rotation_from_axes(_data()["axes"], look, up)


def rotation_from_axes(axes, look: int, up: int) -> tuple[Vec3, Vec3, Vec3]:
    """rotation() with the axis vectors of the codes given, for measuring them."""
    if not (0 <= look < 6 and 0 <= up < 6) or look // 2 == up // 2:
        raise ValueError(f"Ungültige Ausrichtung: look={look}, up={up}")
    turned = _frame(axes, look, up)
    default = _frame(axes, DEFAULT_LOOK, DEFAULT_UP)
    # both frames are orthonormal, so the inverse of the default one is its transpose
    return tuple(
        tuple(sum(turned[k][row] * default[k][column] for k in range(3)) for column in range(3))
        for row in range(3)
    )


def block_vertices(block: Block) -> list[Vec3]:
    """Corner points of a block in ship coordinates.

    The block must be valid: lower <= upper, look and up on different axes.
    """
    matrix = rotation(block.look, block.up)
    vertices = []
    for corner in _data()["corners"][shape_of(block.type)]:
        # corner number = 4x + 2y + z, 0 = lower and 1 = upper coordinate
        signs = [1 if corner & bit else -1 for bit in (4, 2, 1)]
        turned = [sum(m * s for m, s in zip(row, signs)) for row in matrix]
        vertices.append(tuple(
            upper if sign > 0 else lower
            for sign, lower, upper in zip(turned, block.lower, block.upper)
        ))
    return vertices


def _frame(axes, look: int, up: int) -> tuple[Vec3, Vec3, Vec3]:
    """Columns (up x look, up, look) of an orientation."""
    forward, upward = axes[look], axes[up]
    side = tuple(
        upward[(i + 1) % 3] * forward[(i + 2) % 3] - upward[(i + 2) % 3] * forward[(i + 1) % 3]
        for i in range(3)
    )
    return side, tuple(upward), tuple(forward)
