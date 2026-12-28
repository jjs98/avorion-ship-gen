"""The setting "paint": colour fields on the plates, more tones, stable block counts."""

from dataclasses import replace

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull

from avogen.app import jobs
from avogen.blockshapes import block_vertices
from avogen.build import colors as coloring
from avogen.build.camera import Camera
from avogen.build.hull import MAX_COLORS, HullOptions, build_ship, check_ship
from test_colors import GREY as PAINT_GREY, RED as PAINT_RED, render
from test_fields import DARK, GREY, RED, box, build, fields, spots, surface
from test_jobs import done_job, fake, make  # noqa: F401 (fixtures)

YELLOW = (200, 170, 40)


def disc(points, x, z, radius):
    return np.hypot(points[:, 0] - x, points[:, 2] - z) < radius


def colours_from_above(ship, points):
    """The colour of the highest block at every (x, z), "" where there is none."""
    where = np.array(points)
    height, found = np.full(len(where), -np.inf), np.full(len(where), "", dtype=object)
    for block in ship.blocks:
        planes = ConvexHull(np.array(block_vertices(block))).equations
        low, high = np.full(len(where), block.lower[1]), np.full(len(where), block.upper[1])
        for x, y, z, offset in planes:
            rest = where @ (x, z) + offset
            if abs(y) < 1e-9:
                high = np.where(rest > 1e-6, -np.inf, high)
            elif y > 0:
                high = np.minimum(high, -rest / y)
            else:
                low = np.maximum(low, -rest / y)
        here = (high > low + 1e-6) & (high > height)
        height[here], found[here] = high[here], block.color
    return found.tolist()


def checkered(mesh):
    return surface(mesh, lambda p, n: (
        (np.floor(np.abs(p[:, 0]) * 2.5) % 2 == 0) & (np.floor(p[:, 2] * 2.5) % 2 == 0)).astype(int))


@pytest.fixture(scope="module")
def modes():
    mesh = box((6, 1, 12))
    image = checkered(mesh)
    return {
        paint: build(mesh, image, detail=300, symmetry="on", paint=paint).ship
        for paint in ("off", "normal", "fine")}


def test_paint_adds_fields_on_top_of_the_same_hull(modes):
    off, normal, fine = (modes[k] for k in ("off", "normal", "fine"))
    assert not fields(off)
    assert 0 < len(fields(normal)) <= round(0.4 * max(len(off.blocks), 60))
    assert len(fields(normal)) < len(fields(fine)) <= max(len(off.blocks), 60)

    def hull(ship):
        thin = {id(b) for b in fields(ship)}
        return sorted((b.lower, b.upper, b.color) for b in ship.blocks if id(b) not in thin)

    assert hull(off) == hull(normal) == hull(fine)


def test_normal_is_the_default():
    assert HullOptions().paint == "normal" and jobs.BuildOptions().paint == "normal"
    with pytest.raises(ValueError):
        jobs.BuildOptions(paint="much")


def test_each_side_of_a_symmetric_ship_follows_its_images():
    mesh = box((4, 1, 10))
    image = surface(mesh, lambda p, n: spots(p, (1.2, 0.5, 2), size=0.4))
    found = fields(build(mesh, image, symmetry="on").ship)
    assert found and all(b.lower[0] > 0 for b in found)


def test_fields_reach_the_edge_of_a_face():
    mesh = box((4, 1, 10))
    image = surface(mesh, lambda p, n: ((n[:, 1] > 0.5) & (p[:, 0] > 1.2)).astype(int))
    ship = build(mesh, image).ship
    found = fields(ship)
    edge = max(b.upper[0] for b in ship.blocks if b not in found)
    assert found and max(b.upper[0] for b in found) == pytest.approx(edge)


def test_a_round_mark_keeps_its_shape():
    mesh = box((6, 1, 10))
    image = surface(mesh, lambda p, n: ((n[:, 1] > 0.5) & disc(p, 0.5, 1, 1.2)).astype(int))
    ship = build(mesh, image, paint="fine").ship

    points = [(x, z) for x in np.linspace(-6, 6, 49) for z in np.linspace(-4, 10, 57)]
    # 3 ship units per mesh unit
    inside = [np.hypot(x - 1.5, z - 3) < 3.6 for x, z in points]
    dark = [c == "ff3c3c3c" for c in colours_from_above(ship, points)]
    assert np.mean(np.equal(dark, inside)) > 0.95


def test_a_ship_may_have_eight_colours():
    assert MAX_COLORS == 8


def test_grey_steps_become_tones_for_the_fields(monkeypatch):
    shades = (190, 140, 105, 40)
    mesh = trimesh.util.concatenate([box((3, 1, 2), (0, 0, 2 * k)) for k in range(4)])
    colours = np.concatenate([np.tile((v, v, v), (12, 1)) for v in shades])
    camera = Camera(30.0, 45.0, 0.0, 0.98)
    monkeypatch.setattr(coloring, "find_camera", lambda *_: camera)
    picture = render(mesh, colours, camera.yaw, camera.pitch, 0.0, size=(900, 700), shading=False)
    image = coloring.analyse_image(mesh, picture)
    colours_of = [*image.palette, *image.tones]
    found = sorted({colours_of[k][0] for k in np.unique(image.detail)})
    assert len(found) == 4
    assert np.abs(np.array(found) - sorted(shades)).max() < 20
    assert len(colours_of) <= MAX_COLORS


def test_a_tiny_change_of_the_camera_changes_little(monkeypatch):
    mesh = trimesh.util.concatenate([box((3, 1, 8)), box((1.5, 0.5, 2), (0, 0.75, -1))])
    top = np.array([0, 1.0, 0])
    colours = np.tile(PAINT_GREY, (len(mesh.faces), 1))
    marks = [(box((1.2, 0.01, 2.4), (0.7, 0.5, 2)), PAINT_RED),
             (box((3.02, 1.02, 1.5), (0, 0, -3.3)), (60, 60, 65))]
    joined = trimesh.util.concatenate([mesh, *(m for m, _ in marks)])
    colours = np.concatenate([colours, *(np.tile(c, (len(m.faces), 1)) for m, c in marks)])
    picture = render(joined, colours, 35, 40, 0.0, size=(900, 700))
    ships = []
    for yaw in (35.0, 35.5):
        monkeypatch.setattr(coloring, "find_camera", lambda *_: Camera(yaw, 40.0, 0.0, 0.98))
        result = build_ship(joined, picture, HullOptions(resolution=128, detail=300))
        assert check_ship(result.ship) == []
        ships.append(result.ship)

    first, second = ships
    # of a dozen blocks, one or two small fields at the edge of a mark may differ
    assert len(second.blocks) == pytest.approx(len(first.blocks), abs=2)
    points = [(x, z) for x in np.linspace(-5, 5, 23) for z in np.linspace(-14, 14, 61)]
    assert np.mean(np.equal(
        colours_from_above(first, points), colours_from_above(second, points))) > 0.95


def test_the_command_takes_the_paint(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(jobs, "run_ship", lambda store, images, out, lay, paint: seen.update(
        lay=lay, paint=paint, images=len(images)))
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    for word, paint in (("aus", "off"), ("normal", "normal"), ("fein", "fine")):
        jobs.main(["--farben", word, str(image)])
        assert seen == dict(lay="auto", paint=paint, images=1)
    jobs.main([str(image), "--lage", "ki", "--farben", "fein"])
    assert seen == dict(lay="upright", paint="fine", images=1)
    jobs.main([str(image)])
    assert seen["paint"] == "normal"
    with pytest.raises(SystemExit):
        jobs.main(["--farben", "bunt", str(image)])


def test_paint_is_part_of_the_hulls_cache_key(make, monkeypatch):
    api = make()
    job = done_job(api)
    built = []
    monkeypatch.setattr(jobs, "build_ship", lambda *args: built.append(args[2].paint) or (
        build_ship(*args)))
    for paint in ("normal", "off", "off"):
        assert api.post(f"/api/jobs/{job}/build", json={"paint": paint}).status_code == 200
    assert built == ["off"]


def test_one_sided_parts_leave_fields_to_the_hull():
    body = box((4, 1, 10))
    mesh = trimesh.util.concatenate([body, box((1.5, 1, 2), (2.7, 0.3, 1))])
    # many marks on the part, a few on the hull
    image = surface(mesh, lambda p, n: (
        (n[:, 1] > 0.5) & (
            (p[:, 0] > 2.1) & (np.floor(p[:, 2] * 4) % 2 == 0) | (spots(p, (-1, 0.5, -3),
                                                                        (-1, 0.5, 3), size=0.5) > 0))
    ).astype(int))
    ship = build(mesh, image, symmetry="on", paint="fine").ship
    assert [b for b in fields(ship) if b.upper[0] < 0]


def test_speckles_make_no_fields():
    mesh = box((6, 1, 12))
    noise = np.random.default_rng(1)
    image = surface(mesh, lambda p, n: (noise.random(len(p)) < 0.15).astype(int))
    assert not fields(build(mesh, image, paint="fine").ship)


@pytest.mark.parametrize("paint", ["normal", "fine"])
def test_marks_give_the_same_fields_if_they_move_a_little(paint):
    mesh = box((6, 1, 12))
    centres = [(x, 0.5, z) for x in (-2, 0, 2) for z in (-4, -1.3, 1.4, 4.1)]

    def cells(shift):
        image = surface(mesh, lambda p, n: spots(p - (shift, 0, shift), *centres, size=0.45))
        found = set()
        for b in fields(build(mesh, image, paint=paint).ship):
            found |= {(x, z) for x in np.arange(-9, 9, 0.2) for z in np.arange(-18, 18, 0.2)
                      if b.lower[0] < x < b.upper[0] and b.lower[2] < z < b.upper[2]}
        return found

    first, second = cells(0.0), cells(0.02)
    assert first and len(first & second) > 0.85 * max(len(first), len(second))


def test_a_bright_blue_stern_glows(monkeypatch):
    body = box((6, 2, 10))
    lamps = box((5, 0.8, 0.02), (0, 0, -5))
    mesh = trimesh.util.concatenate([body, lamps])
    colours = np.concatenate([
        np.tile((110, 108, 105), (len(body.faces), 1)),
        np.tile((150, 200, 255), (len(lamps.faces), 1))])
    camera = Camera(150.0, 30.0, 0.0, 0.98)
    monkeypatch.setattr(coloring, "find_camera", lambda *_: camera)
    picture = render(mesh, colours, camera.yaw, camera.pitch, 0.0, size=(900, 700), shading=False)
    result = build_ship(mesh, picture, HullOptions(resolution=128, detail=300))
    glowing = [b for b in result.ship.blocks if 150 <= b.type <= 157]
    assert check_ship(result.ship) == [] and glowing
    blue = [int(b.color[6:], 16) > int(b.color[2:4], 16) + 40 for b in glowing]
    assert all(blue) and max(b.lower[2] for b in glowing) < 0
    dark = build_ship(mesh, picture, HullOptions(resolution=128, detail=300, glow=False)).ship
    assert not [b for b in dark.blocks if 150 <= b.type <= 157]


@pytest.mark.parametrize("paint", ["off", "normal"])
def test_a_long_stripe_of_an_accent_colours_the_plates(paint):
    mesh = box((6, 1, 12))
    image = surface(mesh, lambda p, n: (np.abs(p[:, 0] - 1.5) < 0.4).astype(int))
    image = replace(image, palette=[GREY, RED], accents=(1,))
    ship = build(mesh, image, paint=paint).ship
    red = [b for b in ship.blocks if b.color == "ffbe1e1e" and b not in fields(ship)]
    assert red and all(b.lower[0] > 0 for b in red)


def grained(points):
    """Fine lines: black for more than half of the surface, grey for the rest."""
    return (np.floor(points[:, 2] * 40) % 5 < 2).astype(int)


def test_a_texture_of_black_and_grey_is_dark_grey():
    """Most samples are nearly black, but no block may be: from afar the lines mix."""
    mesh = box((4, 1, 10))
    image = replace(surface(mesh, lambda p, n: grained(p)), palette=[(15, 15, 15), (75, 75, 75)])
    ship = build(mesh, image).ship
    main = max(ship.blocks, key=lambda b: np.prod(b.size))
    value = int(main.color[2:4], 16)
    assert 28 <= value <= 50, main.color


def test_whole_blocks_take_the_tone_they_show():
    """Tones cost no fields where a block lies in them as a whole; both halves stay alike."""
    mesh = trimesh.util.concatenate([
        box((4, 1, 10)), box((1, 0.8, 2), (1.2, 0.9, 1)), box((1, 0.8, 2), (-1.2, 0.9, 1))])
    image = surface(mesh, lambda p, n: (p[:, 1] > 0.55).astype(int))
    image = replace(
        image, palette=[(34, 33, 32)], labels=np.zeros(len(image.points), int),
        detail=image.labels, tones=((80, 79, 78),))
    ship = build(mesh, image, symmetry="on").ship
    middle = max(b.upper[1] for b in ship.blocks) / 2
    towers = [b for b in ship.blocks if b.lower[1] > 0 and b.upper[1] > middle and b not in fields(ship)]
    assert towers and {b.color for b in towers} == {"ff504f4e"}
    assert not fields(ship)
