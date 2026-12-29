"""The hull from layered plates (style "plates", the default)."""

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy import ndimage

from avogen.blockshapes import block_vertices, shape_of
from avogen.build import colors as coloring
from avogen.build import merge, outline, plates, solver
from avogen.build.camera import Camera
from avogen.build.hull import GLOW_TYPES, MAX_BLOCKS, HullOptions, build_ship, check_ship
from avogen.shipfile import Block

LENGTH = 30.0


def build(mesh, image=None, analysis=None, **options):
    options = HullOptions(**{"resolution": 128, "symmetry": "off", **options})
    result = build_ship(mesh, image, options, analysis)
    assert check_ship(result.ship) == []
    sizes = np.array([b.size for b in result.ship.blocks])
    # no splinters
    assert sizes.min() >= 0.0011 * options.length
    assert {shape_of(b.type) for b in result.ship.blocks} <= {
        "Box", "Edge", "Corner", "InnerCorner", "OuterCorner"}
    return result


def box(extents, at=(0, 0, 0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(at)
    return mesh


def join(*meshes):
    return trimesh.util.concatenate(meshes)


def prism(outline, height):
    """A plate with this outline in (x, z)."""
    return trimesh.convex.convex_hull([(x, y, z) for x, z in outline for y in (0, height)])


def bounds(ship):
    return (np.min([b.lower for b in ship.blocks], 0), np.max([b.upper for b in ship.blocks], 0))


def slopes(block):
    """(points of the sloped face, its outward normal) of a wedge."""
    points = np.array(block_vertices(block))
    centre = points.mean(0)
    size = np.array(block.size)
    for i in range(3):
        for j in range(i + 1, 3):
            # the sloped face of an edge holds four corners and crosses the axes i and j
            for sign in (1, -1):
                normal = np.zeros(3)
                normal[i], normal[j] = 1 / size[i], sign / size[j]
                distance = (points - (np.array(block.lower) + block.upper) / 2) @ normal
                for side in (1, -1):
                    face = points[np.abs(distance) < 1e-6]
                    if len(face) == 4:
                        out = face.mean(0) - centre
                        normal = normal / np.linalg.norm(normal)
                        return face, normal if out @ normal > 0 else -normal
    raise AssertionError("no sloped face")


def mirrored_corners(ship, sign):
    return sorted(
        (sorted((round(sign * x, 6), round(y, 6), round(z, 6)) for x, y, z in block_vertices(b)),
         b.color)
        for b in ship.blocks)


@pytest.mark.parametrize("layers", ["auto", "vertical", "sideways", "lengthwise"])
def test_a_box_is_one_block(layers):
    result = build(box((2, 1, 5)), layers=layers)
    assert len(result.ship.blocks) == 1 and result.iou > 0.99
    assert result.ship.blocks[0].size == pytest.approx((12, 6, 30), rel=0.02)


@pytest.mark.parametrize("axis,layers", [(2, "lengthwise"), (1, "vertical")])
def test_a_cylinder_has_a_smooth_outline_without_stairs(axis, layers):
    mesh = trimesh.creation.cylinder(radius=1, height=3, sections=64)
    if axis == 1:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    result = build(mesh, layers=layers, resolution=192, detail=300)
    ship = result.ship
    assert result.iou > 0.97 and len(ship.blocks) < 80
    wedges = [b for b in ship.blocks if shape_of(b.type) == "Edge"]
    assert len(wedges) >= 12
    across = [k for k in range(3) if k != axis]
    low, high = bounds(ship)
    centre, radius = (low + high) / 2, (high - low)[across[0]] / 2
    for block in wedges:
        face, normal = slopes(block)
        radial = (face.mean(0) - centre)[across]
        assert normal[across] @ radial / np.linalg.norm(radial) > np.cos(np.radians(20))
        assert abs(normal[axis]) < 1e-9
        assert np.linalg.norm((face - centre)[:, across], axis=1) == pytest.approx(
            radius, abs=0.07 * radius)


def test_a_flat_cone_has_few_plates_with_level_tops():
    mesh = trimesh.creation.cone(radius=5, height=1, sections=64)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    result = build(mesh, layers="vertical", detail=300)
    levels = {round(b.upper[1], 6) for b in result.ship.blocks}
    assert 2 <= len(levels) <= 12 and result.iou > 0.75


def test_a_triangular_hull_has_straight_edges():
    mesh = prism([(-3, 0), (3, 0), (0, 10)], 1)
    result = build(mesh, resolution=192, layers="vertical")
    assert len(result.ship.blocks) <= 8 and result.iou > 0.95
    wedges = [b for b in result.ship.blocks if shape_of(b.type) == "Edge"]
    assert wedges
    for block in wedges:
        face, normal = slopes(block)
        # the sides run 3 across on 10 along
        assert abs(normal[0]) == pytest.approx(10 / np.hypot(3, 10), abs=0.02)
        assert abs(normal[1]) < 1e-9 and normal[2] > 0


def test_a_hole_in_a_plate_stays():
    frame = join(
        box((6, 1, 1.5), (0, 0, -2.25)), box((6, 1, 1.5), (0, 0, 2.25)),
        box((1.5, 1, 3), (-2.25, 0, 0)), box((1.5, 1, 3), (2.25, 0, 0)))
    result = build(frame, layers="vertical")
    assert len(result.ship.blocks) <= 6 and result.iou > 0.95
    low, high = bounds(result.ship)
    centre = (low + high) / 2
    assert not any(all(l < c < u for l, c, u in zip(b.lower, centre, b.upper))
                   for b in result.ship.blocks)


@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise"])
def test_thin_slanted_beam_keeps_two_hulls_together(layers):
    beam = trimesh.creation.cylinder(radius=0.05, segment=[(0, 0, 0), (2.5, 1.5, 4)])
    mesh = join(box((1, 1, 1)), box((1, 1, 1), (2.5, 1.5, 4)), beam)
    ship = build(mesh, layers=layers).ship
    low, high = bounds(ship)
    assert high - low == pytest.approx(np.array((3.5, 2.5, 5)) * LENGTH / 5, rel=0.05)


def test_two_separate_hulls_are_connected(monkeypatch):
    monkeypatch.setattr(plates, "_RAMPS", 0)
    ship = build(join(box((1, 1, 4)), box((1, 1, 4), (3, 0, 0))), symmetry="auto").ship
    assert len(ship.blocks) <= 8


def test_a_spike_keeps_its_length():
    mesh = join(box((2, 2, 3)), prism([(-0.6, 1.5), (0.6, 1.5), (0, 8)], 0.5))
    low, high = bounds(build(mesh).ship)
    assert high[2] - low[2] > 0.93 * LENGTH


def fighter():
    wing = prism([(-4, -2), (4, -2), (0, 3)], 0.5)
    body = trimesh.convex.convex_hull(
        [(x, y, -2) for x in (-1, 1) for y in (0, 2)] + [(0, 0.5, 5)])
    return join(wing, body, box((1, 1, 1), (0, 2, -1)))


@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise"])
def test_symmetry_is_exact(layers):
    result = build(fighter(), layers=layers, symmetry="auto")
    assert result.symmetric and result.iou > 0.7
    assert mirrored_corners(result.ship, 1) == mirrored_corners(result.ship, -1)


def test_a_slanted_colour_border_runs_across_a_plate():
    mesh = box((4, 0.5, 8))
    points, faces = trimesh.sample.sample_surface(mesh, 40_000, seed=0)
    points = np.asarray(points)
    labels = (points[:, 2] > points[:, 0] * 2).astype(int)
    analysis = coloring.ImageColors(
        points, mesh.face_normals[faces], labels, [(200, 200, 200), (200, 0, 0)],
        Camera(0.0, 0.0, 0.0, 1.0), (), ())
    ship = build(mesh, Image.new("RGBA", (8, 8)), analysis, layers="vertical",
                 resolution=192, paint="off").ship
    assert len({b.color for b in ship.blocks}) == 2 and len(ship.blocks) <= 10
    wedges = [b for b in ship.blocks if shape_of(b.type) == "Edge"]
    assert len({b.color for b in wedges}) == 2
    # no gap and no overlap: the blocks fill the box
    volume = sum(np.prod(b.size) * (0.5 if shape_of(b.type) == "Edge" else 1) for b in ship.blocks)
    low, high = bounds(ship)
    assert volume == pytest.approx(np.prod(high - low))


def rugged():
    """An ellipsoid with many bumps: needs as many blocks as are offered."""
    mesh = trimesh.creation.icosphere(subdivisions=5)
    x, y, z = mesh.vertices.T
    mesh.vertices *= (1 + 0.18 * np.sin(9 * x) * np.sin(9 * y) * np.sin(9 * z))[:, None]
    mesh.apply_scale((2.5, 2.5, 4))
    return mesh


@pytest.mark.parametrize("detail", [300, 800, 1500])
def test_detail_controls_the_block_count(detail, monkeypatch):
    # the slopes over the steps come on top
    full = len(build(rugged(), detail=detail, resolution=256).ship.blocks)
    monkeypatch.setattr(plates, "_RAMPS", 0)
    plain = len(build(rugged(), detail=detail, resolution=256).ship.blocks)
    assert plain == pytest.approx(detail, rel=0.2)
    assert plain < full <= min(2.2 * plain + 1, MAX_BLOCKS)


def test_the_block_limit_holds():
    result = build(rugged(), detail=2000, resolution=256, layers="sideways")
    assert 1400 < len(result.ship.blocks) <= MAX_BLOCKS


def test_the_same_mesh_gives_the_same_ship():
    first, second = (build(rugged(), detail=500, symmetry="auto").ship for _ in range(2))
    assert first == second


def random_labels(seed, size=48):
    """Ragged regions of three colours: borders that meet, touch and collapse."""
    rng = np.random.default_rng(seed)
    first, second = (ndimage.gaussian_filter(rng.standard_normal((size, size)), 2)
                     for _ in range(2))
    return np.where(first > 0, (second > 0.02).astype(int) + 2 * (second < -0.02), -1)


def piece_polygons(shapes):
    """(label, corners counter-clockwise) of all pieces of one plate."""
    result = []
    for (x0, y0), (x1, y1), label in shapes.rects:
        result.append((label, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
    for (x0, y0), (x1, y1), (su, sv), label in shapes.triangles:
        missing = (x1 if su > 0 else x0, y1 if sv > 0 else y0)
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        result.append((label, [c for c in corners if c != missing]))
    return result


def overlapping(shapes):
    pieces = piece_polygons(shapes)
    return sum(
        merge.common_area(a, b) > 1e-6
        for i, (_, a) in enumerate(pieces) for _, b in pieces[i + 1:])


def test_colour_borders_that_touch_never_overlap():
    for seed in range(20):
        shapes = outline.decompose(random_labels(seed), (3, 3), 3.3)
        assert shapes.rects and overlapping(shapes) == 0, seed


def test_the_fallback_to_cells_fills_every_label():
    labels = random_labels(3)
    shapes = outline._cells(labels, np.array((3.0, 3.0)))
    assert not shapes.triangles and overlapping(shapes) == 0
    assert {label for *_, label in shapes.rects} == {0, 1, 2}
    area = sum((x1 - x0) * (y1 - y0) for (x0, y0), (x1, y1), _ in shapes.rects)
    assert area * 9 == pytest.approx((labels >= 0).sum(), rel=0.15)


def test_many_separate_parts_are_all_connected():
    # 125 cubes, each above the crumb limit
    cubes = join(*(
        box((1, 1, 1), (2 * x, 2 * y, 2 * z))
        for x in range(5) for y in range(5) for z in range(5)))
    ship = build(cubes, layers="vertical", resolution=192, detail=1500).ship
    low, high = bounds(ship)
    assert high - low == pytest.approx(LENGTH, rel=0.05)


def noisy():
    mesh = trimesh.creation.icosphere(subdivisions=4)
    mesh.vertices *= 1 + np.random.default_rng(0).uniform(-0.04, 0.04, (len(mesh.vertices), 1))
    mesh.apply_scale((3, 2, 4))
    return mesh


def painted(mesh, colours, paint):
    """An analysis of the image that sees the whole surface, coloured by paint(points)."""
    points, faces = trimesh.sample.sample_surface(mesh, 40_000, seed=0)
    points = np.asarray(points)
    return coloring.ImageColors(
        points, mesh.face_normals[faces], paint(points), colours,
        Camera(0.0, 0.0, 0.0, 1.0), (), ())


def volume(ship):
    return sum(np.prod(b.size) * (0.5 if shape_of(b.type) == "Edge" else 1) for b in ship.blocks)


THREE = [(200, 200, 200), (200, 0, 0), (0, 0, 200)]


@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise"])
def test_three_colours_on_a_noisy_shape_leave_no_gap_or_overlap(layers):
    mesh = noisy()
    analysis = painted(mesh, THREE, lambda p: np.digitize(p[:, 2] + 0.4 * p[:, 0], (-1, 1.5)))
    image = Image.new("RGBA", (8, 8))
    # build checks that no two blocks overlap
    colored = build(mesh, image, analysis, layers=layers, detail=300).ship
    plain = build(mesh, layers=layers, detail=300).ship
    assert len({b.color for b in colored.blocks}) == 3
    assert volume(colored) == pytest.approx(volume(plain), rel=0.06)


def test_glowing_colour_becomes_glowing_blocks():
    mesh = box((4, 1, 8))
    analysis = painted(mesh, [(60, 60, 60), (0, 255, 255)], lambda p: (p[:, 2] > 2).astype(int))
    analysis.glow = (1,)
    ship = build(mesh, Image.new("RGBA", (8, 8)), analysis, layers="vertical").ship
    glowing = [b for b in ship.blocks if b.type in GLOW_TYPES.values()]
    assert glowing and len(glowing) < len(ship.blocks)
    assert {b.color for b in glowing} == {"ff00ffff"}


def test_lights_in_the_image_become_lit_windows():
    mesh = box((4, 1, 8))
    analysis = painted(mesh, [(60, 60, 60), (90, 20, 20)], lambda p: (p[:, 2] > 2).astype(int))
    analysis.windows = tuple(((2.0, 0.0, z), (1.0, 0.0, 0.0)) for z in (-2.0, -1.0, 0.0))
    ship = build(mesh, Image.new("RGBA", (8, 8)), analysis, symmetry="on").ship
    lit = [b for b in ship.blocks if b.type == GLOW_TYPES["Box"]]
    assert len(lit) == 6 and {b.color for b in lit} == {"ff%02x%02x%02x" % coloring.WINDOW_COLOR}


def test_colours_are_mirrored_on_a_symmetric_ship():
    mesh = box((4, 1, 8))
    # seen on one side only
    analysis = painted(
        mesh, [(200, 200, 200), (200, 0, 0)], lambda p: ((p[:, 0] > 0.8) & (p[:, 2] > 0)).astype(int))
    result = build(mesh, Image.new("RGBA", (8, 8)), analysis, symmetry="on", layers="vertical")
    assert len({b.color for b in result.ship.blocks}) == 2
    # the plates: fields follow each side of the images
    plates_only = build(mesh, Image.new("RGBA", (8, 8)), analysis, symmetry="on",
                        layers="vertical", paint="off").ship
    assert mirrored_corners(plates_only, 1) == mirrored_corners(plates_only, -1)


def test_colours_that_need_too_many_blocks_give_one_colour_and_a_note():
    mesh = box((4, 1, 8))
    # large squares of a checkerboard: at least 32 blocks
    analysis = painted(
        mesh, [(200, 200, 200), (200, 0, 0)],
        lambda p: ((np.floor(p[:, 0]) + np.floor(p[:, 2])) % 2).astype(int))
    result = build(mesh, Image.new("RGBA", (8, 8)), analysis, detail=1, layers="vertical")
    assert len(result.ship.blocks) == 1 and len({b.color for b in result.ship.blocks}) == 1
    assert any("einfarbig" in note for note in result.notes)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_wedges_on_the_lattice_match_their_blocks(axis):
    for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        piece = ((0, 0, 0), (2, 3, 4), (axis, *signs), 0)
        look, up = plates._orientations()[piece[2]]
        block = Block(0, -1, (0, 0, 0), (2, 3, 4), solver.HULL_TYPES["Edge"], 0, look, up, "")
        assert sorted(plates._vertices(piece)) == sorted(block_vertices(block))


def is_mirrored(pieces):
    corners = lambda sign: sorted(
        sorted((sign * x, y, z) for x, y, z in plates._vertices(piece)) for piece in pieces)
    return corners(1) == corners(-1)


def test_joining_two_halves_keeps_the_mirror_image():
    # two wedges each that meet in their slopes: across the middle, and one pair on each side
    pieces = [
        ((a, 0, z), (b, 2, z + 2), (0, sign, sign), 0)
        for a, b, z in ((-4, 4, 0), (6, 10, 4), (-10, -6, 4), (-1, 1, 8))
        for sign in (1, -1)]
    assert is_mirrored(pieces)
    result = plates._cap(pieces, [[i] for i in range(len(pieces))])
    assert is_mirrored(result)
    assert len(plates._components(result)) == 4
    assert sum(map(plates._volume, result)) == sum(map(plates._volume, pieces))


@pytest.mark.parametrize("hulls,spread,largest,layers", [
    (False, 1.5, 1.2, "sideways"), (True, 2.0, 1.8, "vertical")])
def test_loose_parts_of_a_symmetric_ship_stay_mirrored(hulls, spread, largest, layers):
    # 150 loose cubes of very different sizes in two mirrored halves, some with two hulls
    rng = np.random.default_rng(0)
    places = rng.permutation([(x, y, z) for x in range(5) for y in range(4) for z in range(8)])[:75]
    half = [(rng.uniform(0.3, largest), place * spread + (1, 0, 0)) for place in places]
    cubes = [box((side,) * 3, at * (sign, 1, 1)) for side, at in half for sign in (1, -1)]
    if hulls:
        cubes += [box((2, 4, 10), (sign * 14, 2, 5)) for sign in (1, -1)]
    result = build(join(*cubes), symmetry="on", layers=layers, resolution=192)
    assert result.symmetric
    assert mirrored_corners(result.ship, 1) == mirrored_corners(result.ship, -1)


@pytest.mark.parametrize("layers", [2, 3])
def test_no_plate_is_thinner_than_asked_for(layers):
    for seed in range(20):
        # error[a, b]: cost of one plate from layer a to layer b
        error = np.random.default_rng(seed).uniform(0, 10, (9, 9))
        cuts = plates._cuts(error, 0.0, layers)
        assert min(np.diff(cuts)) >= layers, (seed, cuts)


@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise"])
def test_colour_borders_leave_the_volume_unchanged(layers):
    mesh = box((4, 2, 8))
    # borders across the cross section of the plates: they run inside every plate
    u, v = {"vertical": (0, 2), "sideways": (1, 2), "lengthwise": (0, 1)}[layers]
    half = mesh.extents / 2
    analysis = painted(
        mesh, THREE,
        lambda p: np.digitize(p[:, v] / half[v] + 0.4 * p[:, u] / half[u], (-0.4, 0.4)))
    colored = build(mesh, Image.new("RGBA", (8, 8)), analysis, layers=layers).ship
    assert len({b.color for b in colored.blocks}) == 3
    assert volume(colored) == pytest.approx(volume(build(mesh, layers=layers).ship), rel=0.001)


@pytest.mark.parametrize("thicker", [1.15, 1.4])
@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise", "auto"])
def test_a_mast_stays_on_both_ends_or_on_none(layers, thicker):
    """Two guns on masts, top and bottom, that differ a little as AI shapes do."""
    def gun(sign, wide):
        return [box((wide, 1.2, wide), (0, sign * 2.0, 1)),
                box((wide, 0.5, 2.4), (0, sign * 2.7, 1.3))]

    mesh = join(box((3, 3, 12)), *gun(1, 0.2), *gun(-1, 0.2 * thicker))
    ship = build(mesh, symmetry="on", layers=layers, resolution=256, detail=300).ship
    scale = LENGTH / 12
    top = max(b.upper[1] for b in ship.blocks) / scale
    bottom = -min(b.lower[1] for b in ship.blocks) / scale
    assert (top > 2.2) == (bottom > 2.2), (top, bottom)


def test_a_mast_on_one_end_only_stays():
    mesh = join(box((3, 3, 12)), box((0.28, 1.2, 0.28), (0, -2.0, 1)),
                box((0.28, 0.5, 2.4), (0, -2.7, 1.3)))
    ship = build(mesh, symmetry="on", layers="vertical", resolution=256, detail=300).ship
    # the whole ship is about 4.45 high, without the mast 3
    height = max(b.upper[1] for b in ship.blocks) - min(b.lower[1] for b in ship.blocks)
    assert height > 3.7 * LENGTH / 12
