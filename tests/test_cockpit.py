import numpy as np

from avogen.blockshapes import block_vertices
from avogen.build import cockpit
from avogen.build.hull import check_ship, link
from avogen.shipfile import Block


def box(lower, upper, colour="ffc0c0c0"):
    return Block(id=0, parent=-1, lower=tuple(map(float, lower)), upper=tuple(map(float, upper)),
                 type=1, material=0, look=1, up=3, color=colour)


HULL = [box((-4, -1, -10), (4, 1, 10)), box((4, -1, 0), (7, 1, 6)), box((4, -1, 6), (7, 1, 9))]
PART = np.array((4.0, -1, 6)), np.array((7.0, 1, 9))


def linked(blocks):
    return link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])


def test_a_cockpit_on_one_side_gets_a_glazed_cone():
    blocks, loose = cockpit.build(HULL, 0, [(0.3, 0.4, np.array((5.5, 1, 8)), 2)], [PART])
    ship = linked(blocks)
    assert check_ship(ship) == [] and loose == 0
    glass = [b for b in ship.blocks if b.type in cockpit.GLASS.values()]
    assert len(glass) == 12 and {b.color for b in glass} == {"ffc0c0c0"}
    assert max(b.upper[2] for b in glass) == 9
    front = [p for b in ship.blocks if b.lower[0] >= 4 for p in block_vertices(b) if p[2] == 9]
    assert max(p[0] for p in front) - min(p[0] for p in front) < 0.6 * 3


def test_a_part_without_a_cockpit_stays():
    for found in ([], [(0.2, 0.2, np.array((5.5, 1, 8)), 2)], [(0.4, 0.4, np.array((0, 1, 0)), 2)]):
        assert cockpit.build(HULL, 0, found, [PART]) == (HULL, 0)


def test_the_dark_panes_of_a_canopy_become_glass():
    canopy = [box((-1, 1, 2), (0, 2, 4), "ff202020"), box((0, 1, 2), (1, 2, 4)),
              box((-1, 1, -9), (1, 2, -8), "ff202020")]
    blocks, _ = cockpit.build(HULL + canopy, 0, [(0.8, 0.8, np.array((0, 2, 3)), 3)], [])
    assert [b.type for b in blocks] == [1, 1, 1, 170, 1, 1]


def test_finds_of_several_pictures_count_together():
    found = [(0.3, (0, 0, 0), (0, 1, 0), 1), (0.2, (0.5, 0, 0), (0, 1, 0), 2),
             (0.4, (9, 0, 0), (0, 1, 0), 1)]
    first, second = cockpit.spots(found, 10)
    assert first[:2] == (0.4, 0.4)
    assert second[0] == 0.3 and round(second[1], 2) == 0.44 and second[3] == 2
