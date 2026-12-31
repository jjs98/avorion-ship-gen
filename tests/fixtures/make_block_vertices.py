"""Write block_vertices.json: corners of all shapes in all orientations.

The Python and the web tests check the same file. After a deliberate change of the shapes run
    mise exec -- uv run python tests/fixtures/make_block_vertices.py
"""

import json
from pathlib import Path

from avogen.blockshapes import block_vertices
from avogen.build.blocks import HULL_TYPES
from avogen.shipfile import Block

FILE = Path(__file__).with_name("block_vertices.json")
LOWER, UPPER = (1, -2, 3), (3, 1, 7)


def cases() -> list[dict]:
    return [
        {
            "shape": shape, "type": type_id, "look": look, "up": up,
            "vertices": sorted(block_vertices(
                Block(0, -1, LOWER, UPPER, type_id, 0, look, up, "ff808080"))),
        }
        for shape, type_id in HULL_TYPES.items()
        for look in range(6)
        for up in range(6)
        if look // 2 != up // 2
    ]


if __name__ == "__main__":
    lines = ",\n".join("  " + json.dumps(case) for case in cases())
    FILE.write_text(
        f'{{"lower": {list(LOWER)}, "upper": {list(UPPER)}, "cases": [\n{lines}\n]}}\n',
        encoding="utf-8", newline="\n")
