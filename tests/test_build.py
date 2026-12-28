import json
import runpy
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices, shape_of
from avogen.build.hull import (
    MAX_BLOCKS, BuildError, HullOptions, build_cells, cells_to_ship, check_ship,
)
from avogen.calibration.probes import measure_plans
from avogen.shipfile import Block, Ship, read_ship, ship_to_xml, write_ship

FIXTURES = Path(__file__).parent / "fixtures"
MESHES = Path(__file__).resolve().parents[1] / ".work" / "shapes-eigene" / "meshes"
WHITE, RED = "ffffffff", "ffff0000"


def box(extents, at=(0, 0, 0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(at)
    return mesh


def build(mesh, **options):
    options = HullOptions(**{"resolution": 192, **options})
    cells = build_cells(mesh, options)
    return cells, cells_to_ship(cells, None, [WHITE], options)


def shapes(ship):
    return [shape_of(b.type) for b in ship.blocks]


def corners(ship, mirrored=False):
    sign = -1 if mirrored else 1
    return sorted(
        (sorted((sign * x, y, z) for x, y, z in block_vertices(b)), b.color)
        for b in ship.blocks)


def ship_iou(ship, parts, length=30.0, steps=80):
    """IoU of the emitted blocks with the union of convex parts, sampled in ship coordinates."""
    bounds = trimesh.util.concatenate(parts).bounds
    scale = length / (bounds[1, 2] - bounds[0, 2])
    half = np.ptp(bounds, axis=0) / 2 * scale * 1.05
    # off centre, so that no point lies exactly on a face
    axes = [(np.arange(steps) + 0.5013) / steps * 2 * h - h for h in half]

    def union(solids):
        found = np.zeros((steps,) * 3, bool)
        for vertices in solids:
            planes = ConvexHull(np.asarray(vertices, float)).equations
            # only the points in the bounds of the solid
            near = tuple(
                slice(*np.searchsorted(axis, (low, high)))
                for axis, low, high in zip(axes, np.min(vertices, 0), np.max(vertices, 0)))
            points = np.stack(
                np.meshgrid(*(axis[n] for axis, n in zip(axes, near)), indexing="ij"), -1)
            found[near] |= (points @ planes[:, :3].T + planes[:, 3] <= 0).all(-1)
        return found

    solid = union((part.vertices - bounds.mean(0)) * scale for part in parts)
    built = union(block_vertices(b) for b in ship.blocks)
    return (solid & built).sum() / (solid | built).sum()


def ramp():
    # cross section: right isosceles triangle in y/z, so the slope has 45 degrees
    points = [(x, y, z) for x in (-1, 1) for y, z in ((0, 0), (2, 0), (0, 2))]
    return trimesh.convex.convex_hull(points)


def slanted():
    """Asymmetric solid with slopes in several directions."""
    return trimesh.convex.convex_hull([
        (-1.5, 0, 0), (1, 0, 0), (-1.5, 0, 4), (1, 0, 4),
        (-1, 1.5, 0.5), (0, 1, 0.5), (-1, 0.6, 3), (0.4, 0.4, 2.5),
    ])


def test_fixture_matches_block_vertices():
    generator = runpy.run_path(str(FIXTURES / "make_block_vertices.py"))
    data = json.loads((FIXTURES / "block_vertices.json").read_text())
    assert len(data["cases"]) == 8 * 24
    assert data["cases"] == json.loads(json.dumps(generator["cases"]()))


def test_box_becomes_one_block():
    for symmetry in ("auto", "off"):
        cells, ship = build(box((2, 1, 4)), symmetry=symmetry)
        assert shapes(ship) == ["Box"] and cells.iou > 0.98
    assert ship.blocks[0].size == pytest.approx((15, 7.5, 30), rel=0.02)


def test_ramp_becomes_wedges_not_stairs():
    cells, ship = build(ramp())
    assert "Edge" in shapes(ship) and cells.iou > 0.95
    assert ship_iou(ship, [ramp()]) > 0.95
    assert check_ship(ship) == []


def test_slopes_in_several_directions_are_emitted_correctly():
    cells, ship = build(slanted(), symmetry="off", detail=300)
    good = ship_iou(ship, [slanted()])
    assert good > 0.93 and check_ship(ship) == []

    swapped = Ship([b if b.type == 1 else replace(b, look=b.up, up=b.look) for b in ship.blocks])
    assert ship_iou(swapped, [slanted()]) < good - 0.03
    largest = max(ship.blocks, key=lambda b: np.prod(b.size))
    missing = Ship([b for b in ship.blocks if b is not largest])
    assert ship_iou(missing, [slanted()]) < good - 0.03


def test_flat_wall_has_no_wedges():
    mesh = trimesh.util.concatenate([box((1.37, 0.83, 4.11)), box((0.59, 0.71, 1.93), (0, 0.77, 0.3))])
    cells, ship = build(mesh)
    assert set(shapes(ship)) == {"Box"} and cells.iou > 0.97


@pytest.mark.parametrize("symmetry", ["auto", "off"])
def test_two_separate_hulls_are_connected(symmetry):
    parts = [box((1, 1, 6), (-2, 0, 0)), box((1, 1, 6), (2, 0, 0))]
    _, ship = build(trimesh.util.concatenate(parts), symmetry=symmetry)
    assert check_ship(ship) == []
    low = min(b.lower[0] for b in ship.blocks)
    high = max(b.upper[0] for b in ship.blocks)
    assert high - low == pytest.approx(25, rel=0.03)
    long = [b for b in ship.blocks if b.size[2] > 25]
    assert any(b.upper[0] < 0 for b in long) and any(b.lower[0] > 0 for b in long)
    # the bridge adds a little to the two hulls
    assert ship_iou(ship, parts) > 0.85


def test_crumbs_are_dropped():
    mesh = trimesh.util.concatenate([box((2, 1, 8)), box((0.2, 0.2, 0.2), (0, 2, 0))])
    _, ship = build(mesh)
    assert shapes(ship) == ["Box"]


def test_small_part_above_the_crumb_limit_is_kept():
    # 0.3 % of the volume
    mesh = trimesh.util.concatenate([box((2, 1, 8)), box((0.37, 0.37, 0.37), (0, 1.5, 0))])
    _, ship = build(mesh)
    assert check_ship(ship) == []
    # the main box alone is 3.75 high
    height = max(b.upper[1] for b in ship.blocks) - min(b.lower[1] for b in ship.blocks)
    assert height > 7


def test_open_mesh_still_gives_a_solid():
    sphere = trimesh.creation.icosphere(subdivisions=3)
    sphere.update_faces(np.arange(len(sphere.faces)) != 7)
    cells, ship = build(sphere, detail=300, resolution=128)
    assert cells.iou > 0.9 and check_ship(ship) == []


def test_box_with_a_missing_side_is_still_filled():
    full = box((2, 1, 4))
    for side in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        mesh = full.copy()
        mesh.update_faces(~np.isclose(mesh.face_normals @ side, 1))
        assert len(mesh.faces) == 10
        _, ship = build(mesh, symmetry="off")
        assert ship_iou(ship, [full]) > 0.95 and check_ship(ship) == []


def test_symmetry_auto_on_off():
    mesh = trimesh.creation.icosphere(subdivisions=3)
    mesh.apply_scale((1, 0.6, 2))
    cells, ship = build(mesh, detail=300)
    assert cells.symmetric
    assert corners(ship) == corners(ship, mirrored=True)

    # colours of the upper half are used for both sides
    colors = np.zeros(cells.labels.shape, int)
    colors[cells.labels.shape[0] // 2 :, :, : cells.labels.shape[2] // 2] = 1
    colored = cells_to_ship(cells, colors, [WHITE, RED], HullOptions())
    assert {b.color for b in colored.blocks} == {WHITE, RED}
    assert corners(colored) == corners(colored, mirrored=True)
    assert check_ship(colored) == []

    assert not build(mesh, detail=300, symmetry="off")[0].symmetric
    one_sided = trimesh.util.concatenate([box((1, 1, 4)), box((1, 0.5, 1), (1, 0, 1))])
    assert not build(one_sided)[0].symmetric
    forced, ship = build(one_sided, symmetry="on")
    assert forced.symmetric and corners(ship) == corners(ship, mirrored=True)


def test_cells_of_any_colour_do_not_split_blocks():
    cells, _ = build(box((2, 1, 4)), symmetry="off")
    colors = np.full(cells.labels.shape, -1)
    colors[0, 0, 0] = 1
    ship = cells_to_ship(cells, colors, [WHITE, RED], HullOptions())
    assert [b.color for b in ship.blocks] == [RED]


def test_detail_controls_block_count():
    mesh = trimesh.creation.icosphere(subdivisions=4)
    mesh.apply_scale((1, 1, 2))
    counts = []
    for detail in (300, 800, 1500):
        _, ship = build(mesh, detail=detail, resolution=256)
        counts.append(len(ship.blocks))
        assert counts[-1] == pytest.approx(detail, rel=0.25)
    assert counts == sorted(counts)
    _, ship = build(mesh, detail=100_000, resolution=256)
    assert len(ship.blocks) <= MAX_BLOCKS


def test_ship_is_valid(tmp_path):
    mesh = trimesh.creation.cone(radius=1, height=4)
    _, ship = build(mesh, detail=400)
    assert check_ship(ship) == []
    assert ship.blocks[0].parent == -1
    write_ship(ship, tmp_path / "ship.xml")
    assert check_ship(read_ship(tmp_path / "ship.xml")) == []


def block(id, parent, lower, upper, type=1, look=1, up=3):
    return Block(id, parent, lower, upper, type, 0, look, up, WHITE)


def test_check_ship_finds_faults():
    root = block(0, -1, (0, 0, 0), (1, 1, 1))
    good = block(1, 0, (1, 0, 0), (2, 1, 1))
    assert check_ship(Ship([root, good])) == []

    def says(text, *blocks):
        assert any(text in error for error in check_ship(Ship(list(blocks))))

    says("keine Blöcke")
    says("überlappen", root, replace(good, lower=(0.5, 0, 0)))
    says("berührt", root, replace(good, lower=(1.5, 0, 0)))
    says("berührt", root, replace(good, lower=(1, 1, 1), upper=(2, 2, 2)))  # edge only
    says("Größe", root, replace(good, upper=(1, 1, 1)))
    says("Achse", root, replace(good, look=2, up=3))
    says("Wurzel", root, replace(good, parent=-1))
    says("fehlt", root, replace(good, parent=7))
    says("doppelt", root, replace(good, id=0))
    nan = float("nan")
    says("Koordinate", root, replace(good, upper=(nan, 1, 1)))
    says("Koordinate", replace(root, lower=(nan,) * 3, upper=(nan,) * 3))
    # two blocks that are each other's parent
    third = block(2, 1, (2, 0, 0), (3, 1, 1))
    says("nicht am Baum", root, replace(good, parent=2), third)


def chain(count, color=lambda i: WHITE):
    return Ship([
        replace(block(i, i - 1, (i, 0, 0), (i + 1, 1, 1)), color=color(i)) for i in range(count)
    ])


def test_check_ship_limits_colours_and_blocks():
    assert check_ship(chain(8, lambda i: f"ff00000{i}")) == []
    assert any("Farben" in e for e in check_ship(chain(9, lambda i: f"ff00000{i}")))
    assert any("Zu viele" in e for e in check_ship(chain(MAX_BLOCKS + 1)))


def edge_with_face(z, points):
    """A wedge in the box z..z+1 whose face at its lower z has exactly these (x, y) corners."""
    for look in range(6):
        for up in range(6):
            if look // 2 != up // 2:
                candidate = block(1, 0, (0, 0, z), (1, 1, z + 1), type=100, look=look, up=up)
                if {(x, y) for x, y, at in block_vertices(candidate) if at == z} == points:
                    return candidate
    raise AssertionError("no such orientation")


def test_touching_needs_a_common_area():
    # the upper face of the default wedge is the triangle below the diagonal
    wedge = block(0, -1, (0, 0, 0), (1, 1, 1), type=100)
    assert {(x, y) for x, y, z in block_vertices(wedge) if z == 1} == {(0, 0), (1, 0), (1, 1)}
    same = edge_with_face(1, {(0, 0), (1, 0), (1, 1)})
    assert check_ship(Ship([wedge, same])) == []
    # the complementary triangle shares only the diagonal, although the boxes share a face
    complement = edge_with_face(1, {(0, 0), (0, 1), (1, 1)})
    assert any("berührt" in error for error in check_ship(Ship([wedge, complement])))


def test_overlap_uses_the_exact_shape():
    def overlaps(a, b):
        return any("überlappen" in error for error in check_ship(Ship([a, b])))

    # the default wedge drops the corners at low x and high y; its complement is that half
    wedge = block(0, -1, (0, 0, 0), (1, 1, 1), type=100)
    rest = {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1)}
    complement = next(
        other for look in range(6) for up in range(6) if look // 2 != up // 2
        for other in [block(1, 0, (0, 0, 0), (1, 1, 1), type=100, look=look, up=up)]
        if set(block_vertices(other)) == rest)
    assert not overlaps(wedge, complement)
    assert overlaps(wedge, replace(wedge, id=1, parent=0))


def tilted_sheet():
    sheet = trimesh.Trimesh([(0, 0, 0), (2, 0, 0), (2, 1, 3), (0, 1, 3)], [(0, 1, 2), (0, 2, 3)])
    sheet.apply_transform(trimesh.transformations.rotation_matrix(0.7, (1, 2, 3)))
    return sheet


def nan_mesh():
    mesh = box((1, 1, 1))
    vertices = np.array(mesh.vertices)
    vertices[0, 0] = np.nan
    return trimesh.Trimesh(vertices, mesh.faces, process=False)


@pytest.mark.parametrize("mesh", [
    trimesh.Trimesh(),
    box((1, 1, 0)),
    tilted_sheet(),
    nan_mesh(),
    trimesh.Trimesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 1, 2)]),
], ids=["empty", "flat", "tilted sheet", "nan", "no volume"])
def test_empty_mesh_is_an_error(mesh):
    with pytest.raises(BuildError, match="Form"):
        build(mesh)


def test_impossible_arguments_are_rejected():
    with pytest.raises(ValueError, match="resolution"):
        build(box((2, 1, 4)), resolution=4096)
    cells, _ = build(box((2, 1, 4)))
    with pytest.raises(ValueError, match="colors"):
        cells_to_ship(cells, np.full(cells.labels.shape, -2), [WHITE], HullOptions())


def test_same_mesh_gives_the_same_ship(monkeypatch):
    mesh = trimesh.creation.icosphere(subdivisions=3)
    first = build(mesh, detail=500, resolution=128)[1]
    # a slow machine must not stop the search earlier
    clock = iter(range(0, 10**9, 1000))
    monkeypatch.setattr(time, "perf_counter", lambda: next(clock))
    assert build(mesh, detail=500, resolution=128)[1] == first


@pytest.mark.parametrize("factor", [1e-6, 1e5])
def test_scale_of_the_mesh_does_not_matter(factor):
    mesh = box((2, 1, 4))
    mesh.apply_scale(factor)
    _, ship = build(mesh)
    assert shapes(ship) == ["Box"]
    assert ship.blocks[0].size == pytest.approx((15, 7.5, 30), rel=0.02)


@pytest.mark.parametrize("name", ["Inspiration-3", "Inspiration-4"])
def test_real_shape(name):
    path = MESHES / f"{name}.png.glb"
    if not path.exists():
        pytest.skip("echte Testform fehlt")
    mesh = trimesh.load(path, force="mesh")
    start = time.perf_counter()
    cells = build_cells(mesh, HullOptions())
    ship = cells_to_ship(cells, None, [WHITE], HullOptions())
    assert time.perf_counter() - start <= 15
    assert cells.iou >= 0.90
    assert check_ship(ship) == []


@pytest.mark.game
def test_game_loads_a_built_ship_completely():
    _, ship = build(trimesh.creation.icosphere(subdivisions=3), detail=300)
    [record] = measure_plans([{"id": "ship", "xml": ship_to_xml(ship)}])

    points = [np.asarray(block_vertices(block), float) for block in ship.blocks]
    size = np.ptp(np.concatenate(points), axis=0)
    volume = sum(ConvexHull(p).volume for p in points)
    stats = record["stats"]
    assert [stats["width"], stats["height"], stats["length"]] == pytest.approx(size, rel=1e-3)
    # a block the game drops or turns differently would change the volume
    assert stats["volume"] == pytest.approx(volume, rel=1e-3)
