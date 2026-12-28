"""HullOptions.max_blocks: a ship that leaves room for further blocks."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from avogen.build.hull import HullOptions, build_ship, check_ship
from test_fields import box, fields, surface
from test_plates import rugged


def checked(mesh, image, **options):
    result = build_ship(
        mesh, None if image is None else Image.new("RGBA", (8, 8)),
        HullOptions(**{"resolution": 128, "symmetry": "off", **options}), image)
    assert check_ship(result.ship) == []
    return result.ship


def test_the_ship_keeps_the_limit_with_a_high_detail():
    assert len(checked(rugged(), None, detail=2000, max_blocks=1100).blocks) <= 1100


def test_fields_go_before_the_detail_does():
    mesh = box((6, 1, 12))
    image = surface(mesh, lambda p, n: (
        (np.floor(p[:, 0] * 1.2) % 2 == 0) & (np.floor(p[:, 2] * 1.2) % 2 == 0)).astype(int))
    free = checked(mesh, image, paint="fine")
    assert len(fields(free)) > 12
    limit = len(free.blocks) - 12
    capped = checked(mesh, image, paint="fine", max_blocks=limit)
    assert len(capped.blocks) <= limit
    thin = {id(b) for s in (free, capped) for b in fields(s)}
    hull = [sorted((b.lower, b.upper) for b in s.blocks if id(b) not in thin)
            for s in (free, capped)]
    assert hull[0] == hull[1]


@pytest.mark.parametrize("style", ["plates", "cells"])
def test_less_detail_if_the_hull_alone_is_too_much(style):
    free = checked(rugged(), None, detail=800, style=style)
    limit = len(free.blocks) // 2
    capped = checked(rugged(), None, detail=800, style=style, max_blocks=limit)
    assert limit * 0.5 < len(capped.blocks) <= limit
