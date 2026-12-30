"""Guns in the pictures become turret bases."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from avogen.build import colors as coloring
from avogen.build import guns as bases
from avogen.build import views, worker
from avogen.build.camera import Camera
from avogen.build.hull import HullOptions, build_ship, check_ship
from avogen.shape import guns

LENGTH = 30


def mesh_of(*boxes):
    return trimesh.util.concatenate([
        trimesh.creation.box(np.subtract(high, low), trimesh.transformations.translation_matrix(
            np.add(low, high) / 2)) for low, high in boxes])


BODY = ((-6, -2, -15), (6, 2, 15))
TOP = ((-0.4, 1.9, -0.4), (0.4, 3.4, 2.5))  # with a barrel


def ship(mesh, found, symmetry="auto", style="plates"):
    points = np.array([[0.0, 2, z] for z in range(-9, 10)])
    analysis = coloring.ImageColors(
        points, np.tile([0.0, 1, 0], (len(points), 1)), np.zeros(len(points), int),
        [(200, 200, 200)], Camera(0, 0, 0, 1), (), (), guns=tuple(found))
    result = build_ship(mesh, Image.new("RGBA", (8, 8)), HullOptions(
        resolution=128, detail=150, symmetry=symmetry, style=style), analysis)
    assert check_ship(result.ship) == []
    return result, [b for b in result.ship.blocks if b.type == bases.TURRET_BASE]


def test_a_gun_on_top_gives_way_to_a_base():
    mesh = mesh_of(BODY, TOP)
    assert max(b.upper[1] for b in ship(mesh, [])[0].ship.blocks) > 2.6
    result, (base,) = ship(mesh, [(0.5, (0, 3, 0.4), (0, 1, 0), 1.5)])
    assert base.lower[0] == pytest.approx(-base.upper[0])
    others = [b for b in result.ship.blocks if b is not base]
    # let into the hull: flush with what is around it, and nothing in the same place
    assert max(b.upper[1] for b in others) == pytest.approx(base.upper[1])
    for b in others:
        assert any(b.lower[a] >= base.upper[a] - 1e-6 or b.upper[a] <= base.lower[a] + 1e-6
                   for a in range(3))
    assert any("1 Geschütz erkannt" in note for note in result.notes)


def test_a_box_keeps_everything_around_the_base():
    block = ship(mesh_of(BODY), [])[0].ship.blocks[0]
    block = bases.replace(block, lower=(-6, -2, -15), upper=(6, 2, 15))
    rest = bases._without(block, (-1, 1, -1), (1, 2, 1))
    assert sum(np.prod(b.size) for b in rest) == pytest.approx(12 * 4 * 30 - 4)
    assert not any(bases._meet(b, (-1, 1, -1), (1, 2, 1)) for b in rest)
    assert bases._without(block, (7, 0, 0), (8, 1, 1)) == [block]


def test_ramps_on_the_seat_make_way_and_no_slivers_are_left():
    def block(lower, upper, kind=1):
        return bases.Block(id=0, parent=-1, lower=lower, upper=upper, type=kind, material=0,
                           look=1, up=3, color="ff808080")

    hull = [block((-5, -2, -5), (5, 2, 1.01)), block((-5, -2, 1.01), (5, 2, 5)),
            block((-2, 2, -1), (0, 2.5, 1), 100)]
    result = bases.seat([bases.Base((0, 2, 0), 2, 1, 1)], hull, 0)
    base = result[-1]
    assert base.type == bases.TURRET_BASE and base.upper[1] == 2 and base.upper[2] == 1.01
    assert not any(b.type == 100 for b in result)
    assert min(min(b.size) for b in result) > 0.1


def test_a_gun_below_faces_down():
    mesh = mesh_of(BODY, ((-0.4, -3.4, -0.4), (0.4, -1.9, 0.4)))
    result, (base,) = ship(mesh, [(0.5, (0, -3, 0), (0, -1, 0), 1.5)])
    assert base.lower[1] == pytest.approx(min(b.lower[1] for b in result.ship.blocks))


@pytest.mark.parametrize("found, count", [
    ([(0.3, (4, 2, 3), (0, 1, 0), 1.5), (0.35, (-4, 2, 3), (0, 1, 0), 1.5)], 2),
    ([(0.6, (4, 2, 3), (0, 1, 0), 1.5)], 0),  # on one side only: a dish or a cockpit
    ([(0.3, (0, 2, 3), (0, 1, 0), 1.5)], 0),  # not sure
    ([(0.3, (0, 2, 3), (0, 1, 0), 1.5), (0.3, (0.2, 2, 3), (0, 1, 0), 1.5)], 1),
    ([(0.9, (0, 0, 15), (0, 0, 1), 1.5)], 0),  # along the ship
    ([(0.9, (0, 40, 0), (0, 1, 0), 1.5)], 0),  # not on the ship
])
def test_what_counts_as_a_gun(found, count):
    placed = ship(mesh_of(BODY), found)[1]
    assert len(placed) == count
    if count == 2:
        assert placed[0].lower[0] == pytest.approx(-placed[1].upper[0])


def test_a_ship_that_is_not_symmetric_takes_a_gun_of_one_side():
    assert len(ship(mesh_of(BODY), [(0.6, (4, 2, 3), (0, 1, 0), 1.5)], "off")[1]) == 1


def test_the_cells_ignore_guns():
    assert not ship(mesh_of(BODY, TOP), [(0.9, (0, 3, 0), (0, 1, 0), 1.5)], style="cells")[1]


def test_a_box_in_the_picture_is_found_on_the_mesh():
    # seen from above, the bow at the top of the picture
    rgba = Image.new("RGBA", (200, 400))
    rgba.paste((150, 150, 150, 255), (40, 50, 160, 350))
    rgba.info["guns"] = [[0.5, 120, 70, 140, 90]]
    mesh = mesh_of(BODY)
    camera = Camera(0, 90, 0, 1)
    found = coloring.analyse_images(mesh, [(1, rgba)], [camera])
    (score, at, normal, size), = found.guns
    assert score == 0.5 and normal == pytest.approx((0, 1, 0), abs=0.01)
    assert at == pytest.approx((3, 2, -12), abs=0.4) and size == pytest.approx(2, rel=0.1)
    turned = views.moved(found, trimesh.transformations.rotation_matrix(np.pi, (0, 1, 0)))
    assert turned.guns[0][1] == pytest.approx((-3, 2, 12), abs=0.4)


def test_boxes_are_kept_only_where_a_gun_word_fits_best():
    rgba = Image.new("RGBA", (400, 200))
    rgba.paste((150, 150, 150, 255), (0, 50, 400, 150))
    words = len(guns._GUNS) + len(guns._OTHERS)

    def look(parts):
        scores, boxes = np.zeros((len(parts), 3, words)), np.zeros((len(parts), 3, 4))
        if parts[0].size == (400, 100):  # the whole ship: boxes as shares of its longer side
            scores[0, 0, 0], boxes[0, 0] = 0.4, (0.5, 0.1, 0.1, 0.1)
            scores[0, 1, 0], boxes[0, 1] = 0.3, (0.5, 0.1, 0.09, 0.1)  # the same once more
            scores[0, 2, 0], scores[0, 2, -1], boxes[0, 2] = 0.4, 0.5, (0.8, 0.1, 0.1, 0.1)
        return scores, boxes

    (score, *box), = guns._in_picture(rgba, look, len(guns._GUNS))
    assert score == 0.4 and box == pytest.approx([180, 70, 220, 110])
    assert guns._in_picture(Image.new("RGBA", (9, 9)), look, 1) == []


@pytest.mark.parametrize("cockpits, giant", [
    ({1: [[0.6, 0, 0, 40, 10]]}, True), ({1: [[0.8, 0, 0, 200, 90]]}, False),
    ({1: [[0.4, 0, 0, 40, 10]]}, False),  # not sure
    ({1: [[0.6, 0, 0, 40, 10]], 2: [[0.8, 0, 0, 40, 10]]}, False),  # image 2 is smaller
    ({3: [[0.9, 0, 0, 1, 1]]}, False), ({1: []}, False), ({}, False)])
def test_a_tiny_cockpit_means_a_giant_ship(cockpits, giant):
    assert guns.is_giant(cockpits, {1: 1000, 2: 200}) is giant


def test_guns_are_kept_in_the_folder_of_the_job(tmp_path):
    assert guns.load(tmp_path) == {}
    guns.save(tmp_path, {2: [[0.5, 1, 2, 3, 4]]})
    assert guns.load(tmp_path) == {2: [[0.5, 1, 2, 3, 4]]}
    (tmp_path / guns.FILE).write_text("[1", encoding="utf-8")
    assert guns.load(tmp_path) == {}


def test_a_failed_search_does_not_stop_the_job(tmp_path, monkeypatch):
    monkeypatch.setattr(guns, "find", lambda pictures: 1 / 0)
    Image.new("RGBA", (9, 9)).save(tmp_path / "cutout.png")
    worker._find_guns(tmp_path, [1], lambda **event: None)
    assert guns.load(tmp_path) == {}
