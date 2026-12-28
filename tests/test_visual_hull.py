import numpy as np
import trimesh

from avogen.build import visual_hull


def body():
    """A disc in front, two rods behind and above it on thin struts, a block below. (x, y, z)"""
    cells = np.zeros((100, 60, 200), bool)
    x, y, z = np.ogrid[:100, :60, :200]
    cells |= ((x - 50)**2 + (z - 150)**2 <= 45**2) & (y >= 26) & (y < 32)  # disc
    for at in (15, 85):
        cells |= ((x - at)**2 + (y - 50)**2 <= 8**2) & (z < 90)  # rods
    cells[40:60, 4:20, 40:120] = True  # block
    cells[48:52, 18:28, 100:115] = True  # neck to the disc
    cells[13:88, 48:52, 60:66] = True  # struts between the rods
    cells[48:52, 18:52, 60:66] = True
    return cells


def views(cells):
    """Straight views as images: from the side, above and the front."""
    side = cells.any(0)[::-1]  # rows: height from above, columns: length
    top = cells.any(1)  # rows: width, columns: length
    front = cells.any(2).T[::-1]
    return tuple(np.pad(view, 5) for view in (side, top, front))


def test_straight_views_give_one_shape_with_every_part():
    cells = body()
    side, top, front = views(cells)
    mesh = visual_hull.shape({1: side, 2: top, 3: front})
    np.testing.assert_allclose(mesh.extents / mesh.extents[2] * 195, (91, 55, 195), rtol=0.05)
    assert len(mesh.split(only_watertight=False)) == 1
    # behind the struts there are the two rods and the block, nothing between the rods above
    scale = mesh.extents[2] / 195
    points = (trimesh.sample.sample_surface(mesh, 100_000, seed=0)[0] - mesh.bounds[0]) / scale
    behind = points[points[:, 2] < 30]
    assert behind[:, 0].min() < 3 and behind[:, 0].max() > 88
    assert not ((behind[:, 0] > 25) & (behind[:, 0] < 65) & (behind[:, 1] > 30)).any()


def test_mirrored_and_turned_drawings_give_the_same_shape():
    side, top, front = views(body())
    straight = visual_hull.shape({1: side, 2: top, 3: front})
    other = visual_hull.shape({1: side, 2: top[:, ::-1], 3: np.rot90(front), 4: front[:, ::-1]})
    np.testing.assert_allclose(other.extents, straight.extents, rtol=0.03)
    assert abs(other.area / straight.area - 1) < 0.05


def test_without_a_view_along_the_length_the_cross_sections_are_round():
    cells = np.zeros((40, 40, 200), bool)
    x, y = np.ogrid[:40, :40]
    cells[(x - 20)**2 + (y - 20)**2 <= 18**2] = True
    cells[14:26, 14:26] = True
    side, top, _ = views(cells[:, :32])
    mesh = visual_hull.shape({1: side, 2: top})
    width, height, length = mesh.extents
    assert mesh.volume < 0.93 * width * height * length


def test_views_that_disagree_give_nothing():
    side, top, front = views(body())
    assert visual_hull.shape({1: side, 2: top[:, ::2], 3: front}) is None  # half as long
    assert visual_hull.shape({1: side, 2: side}) is None  # nothing seen from above
    assert visual_hull.shape({1: top}) is None
