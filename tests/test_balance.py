"""The middle of a ship with a part on one side only lies at x = 0."""

from avogen.build import merge
from avogen.interior.balance import centred
from avogen.interior.values import load_data, part_of
from avogen.shipfile import Block

ARMOR = {1: 8, 100: 104}


def block(lower, upper, kind=1):
    return Block(0, -1, lower, upper, kind, 1, 1, 3, "ff808080")


def ship():
    """Mirrored columns of small and large boxes, a middle, and glass on the left."""
    blocks = [block((-1, 0, z), (1, 2, z + 2)) for z in range(0, 20, 2)]
    for z in range(20):
        size = 0.1 + 0.05 * z
        blocks += [block((1, 0, z), (1 + size, 1, z + 1)), block((-1 - size, 0, z), (-1, 1, z + 1))]
        blocks += [block((1, 1, z), (6, 2, z + 1)), block((-6, 1, z), (-1, 2, z + 1))]
    return blocks + [block((-6.2, 1, 5), (-6, 2, 9), 170), block((-5, 2, 5), (-2, 3, 9), 170)]


def middle_of_mass(blocks):
    data = load_data()
    parts = [part_of(b, data)[0] for b in blocks]
    masses = [data["components"][p.name]["density"][p.material] * p.volume for p in parts]
    return sum(m * p.centre[0] for m, p in zip(masses, parts)) / sum(masses)


def test_mass_and_bounds_get_their_middle_back():
    before = ship()
    after = centred(before, ARMOR)
    assert middle_of_mass(before) < -0.05
    assert abs(middle_of_mass(after)) < 0.005
    assert max(b.upper[0] for b in after) == 6.2
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert all(b.lower[0] >= 1 and b.type in (1, 8) for _, b in changed)
    assert sum(a.upper != b.upper for a, b in changed) == 1


def test_no_armour_where_none_is_wanted_and_nothing_at_an_uneven_ship():
    assert {b.type for b in centred(ship(), {})} == {1, 170}
    uneven = [block((0, 0, 0), (3, 1, 1)), block((-1, 0, 0), (0, 2, 1)), block((3, 0, 0), (7, 1, 1))]
    assert centred(uneven, ARMOR) == uneven


def test_a_mirrored_ship_stays_as_it_is():
    blocks = ship()[:-2]
    assert centred(blocks, ARMOR) == blocks


def test_the_root_lies_in_the_middle():
    boxes = [((1, 0, 0), (9, 4, 4), None), ((-1, 0, 0), (1, 1, 1), None), ((-9, 0, 0), (-1, 4, 4), None)]
    boxes = [(low, high, [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1])
                          for z in (low[2], high[2])]) for low, high, _ in boxes]
    assert merge.spanning_tree(boxes)[0] == (1, -1)


def test_the_armour_has_a_material_that_it_exists_in():
    naonite = [Block(b.id, b.parent, b.lower, b.upper, b.type, 2, b.look, b.up, b.color)
               for b in ship()]
    after = centred(naonite, ARMOR)
    assert {b.material for b in after if b.type == 8} == {1}
    assert abs(middle_of_mass(after)) < 0.01
