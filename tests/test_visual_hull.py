import numpy as np
import pytest
import trimesh

from avogen.build import visual_hull
from avogen.build.camera import Camera, project
from avogen.build.views import Stopped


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


def solid(cells):
    """A mesh of cells (x, y, z)."""
    return visual_hull._surface(cells[::2, ::2, ::2])


def from_side(cells):
    """What a good AI makes from the side view: x to the right in the image, y up."""
    return solid(cells.transpose(2, 1, 0)[:, :, ::-1])


@pytest.fixture(scope="module")
def ship():
    """(side, top, front, the shape made from the side view)."""
    return *views(body()), from_side(body())


def disc_in_front(mesh):
    """Whether the disc, the widest part, is at +z."""
    ends = [mesh.vertices[mesh.vertices[:, 2] * sign > 0.6] for sign in (1, -1)]
    middle = [np.count_nonzero(np.abs(end[:, 0]) < 0.1) for end in ends]
    return middle[0] > middle[1]


def test_straight_views_give_one_shape_with_every_part(ship):
    side, top, front, mesh = ship
    mesh = visual_hull.shape({1: side, 2: top, 3: front}, {1: mesh})
    np.testing.assert_allclose(mesh.extents / mesh.extents[2] * 195, (91, 55, 195), rtol=0.05)
    assert len(mesh.split(only_watertight=False)) == 1
    assert disc_in_front(mesh)
    # behind the struts there are the two rods and the block, nothing between the rods above
    scale = mesh.extents[2] / 195
    points = (trimesh.sample.sample_surface(mesh, 100_000, seed=0)[0] - mesh.bounds[0]) / scale
    behind = points[points[:, 2] < 30]
    assert behind[:, 0].min() < 3 and behind[:, 0].max() > 88
    assert not ((behind[:, 0] > 25) & (behind[:, 0] < 65) & (behind[:, 1] > 30)).any()


def test_mirrored_and_turned_drawings_give_the_same_shape(ship):
    side, top, front, mesh = ship
    straight = visual_hull.shape({1: side, 2: top, 3: front}, {1: mesh})
    other = visual_hull.shape(
        {4: side, 2: np.rot90(top), 3: np.rot90(front), 1: front[:, ::-1]}, {4: mesh})
    np.testing.assert_allclose(other.extents, straight.extents, rtol=0.03)
    assert abs(other.area / straight.area - 1) < 0.05
    assert disc_in_front(other)


def test_the_bow_is_where_most_drawings_have_it(ship):
    side, top, front, mesh = ship
    # the view from above alone is mirrored: it is matched to the side
    assert disc_in_front(visual_hull.shape({1: side, 2: top[:, ::-1], 3: front}, {1: mesh}))
    left = mesh.copy()
    left.apply_transform(np.diag([-1.0, 1, -1, 1]))
    drawn = {1: side[:, ::-1], 2: top, 3: front, 4: top[::-1]}
    assert disc_in_front(visual_hull.shape(drawn, {1: left}))


def test_without_a_view_from_every_side_there_is_no_shape(ship):
    side, top, front, mesh = ship
    from_top = solid(body().transpose(2, 0, 1)[:, ::-1])
    for masks in (
            {1: side, 2: top}, {1: side, 3: front}, {1: side, 3: front, 4: front[:, ::-1]},
            {2: top, 3: front}, {2: top, 4: top[::-1], 3: front, 5: front[:, ::-1]}, {2: top},
            {1: np.zeros_like(side), 2: top, 3: front}):
        assert visual_hull.shape(masks, {1: mesh, 2: from_top}) is None


def test_a_set_that_no_shape_confirms_gives_nothing(ship):
    side, top, front, mesh = ship
    masks = {1: side, 2: top, 3: front}
    assert visual_hull.shape(masks, {}) is None
    # as large as the ship, but a plain block behind that side
    plain = np.repeat(body().any(0)[None], 100, 0)
    assert visual_hull.shape(masks, {1: from_side(plain)}) is None


def test_the_view_from_above_of_another_ship_gives_nothing(ship):
    side, top, front, mesh = ship
    x, z = np.ogrid[-1:1:91j, -1:1:195j]
    other = np.pad(np.abs(x) <= (z + 1) / 2, 5)  # as long and wide: a wedge
    assert visual_hull.shape({1: side, 2: other, 3: front}, {1: mesh}) is None


def test_views_that_disagree_give_nothing(ship):
    side, top, front, mesh = ship
    # half as long
    assert visual_hull.shape({1: side, 2: top[:, ::2], 3: front}, {1: mesh}) is None


def test_a_photo_beside_the_drawings_is_left_out(ship):
    side, top, front, mesh = ship
    points = trimesh.sample.sample_surface(mesh, 60_000, seed=0)[0] - mesh.bounds.mean(0)
    seen = project(points, Camera(35, 30, 0.3, 0.0), np.linalg.norm(points, axis=1).max())
    x, y = ((seen[:, :2] - seen[:, :2].min(0)) / np.ptp(seen[:, 0]) * 150).astype(int).T
    photo = np.zeros((y.max() + 1, x.max() + 1), bool)
    photo[y.max() - y, x] = True
    straight = visual_hull.shape({2: side, 3: top, 4: front}, {2: mesh})
    result = visual_hull.shape({1: photo, 2: side, 3: top, 4: front}, {1: mesh, 2: mesh})
    np.testing.assert_allclose(result.extents, straight.extents)
    assert result.area == pytest.approx(straight.area)


def test_the_search_can_be_stopped(ship):
    side, top, front, mesh = ship
    with pytest.raises(Stopped):
        visual_hull.shape({1: side, 2: top, 3: front}, {1: mesh}, lambda: True)


def test_loose_pieces_are_joined_and_crumbs_dropped():
    cells = np.zeros((60, 60, 120), bool)
    for x in range(5, 55, 10):  # 5 x 5 x 10 pieces, far more than are kept
        for y in range(5, 55, 10):
            for z in range(5, 105, 10):
                cells[x:x + 5, y:y + 5, z:z + 5] = True
    cells[5:55, 5:55, 108:112] = True
    cells[1, 1, 1] = True
    joined = visual_hull._joined(cells)
    assert visual_hull.ndimage.label(joined)[1] == 1
    assert joined[30, 30, 110] and not joined[1, 1, 1]

    def stop():
        raise Stopped()

    with pytest.raises(Stopped):
        visual_hull._joined(cells, stop)


def tube(round_):
    """Points (length, width, height) on a tube along the length, 1 long and 0.2 wide."""
    turn = np.random.default_rng(0).uniform(0, 2 * np.pi, 20_000)
    across = np.stack([np.cos(turn), np.sin(turn)], 1)
    if not round_:
        across /= np.abs(across).max(1, keepdims=True)
    return np.column_stack([np.linspace(-0.5, 0.5, len(turn)), 0.1 * across])


@pytest.mark.parametrize("kind", [visual_hull._SIDE, visual_hull._TOP])
@pytest.mark.parametrize("round_, share", [(True, np.pi / 4), (False, 1)])
def test_a_tube_gets_the_cross_section_of_the_single_shape(kind, round_, share):
    cells = np.zeros((100, 100, 100), bool)
    cells[:, 40:60, 40:60] = True
    shapes = [(kind, tube(round_))]
    # the view from the front shows a box: it stays one but for single cells
    assert visual_hull._rounded(cells, shapes, np.ones(3)).sum() > 0.95 * cells.sum()
    cells[90:, 30:70, 30:70] = True  # now this hides it
    result = visual_hull._rounded(cells, shapes, np.ones(3))
    assert result[:85].sum() / cells[:85].sum() == pytest.approx(share, abs=0.04)
    for axis in range(3):
        assert (result.any(axis) == cells.any(axis)).all()


def test_only_tubes_are_rounded_and_only_with_a_shape_that_shows_them():
    cells = np.zeros((100, 100, 100), bool)
    cells[:, 30:70, 40:60] = True  # flat
    points = tube(True) * (1, 2, 1)
    assert (visual_hull._rounded(cells, [(visual_hull._TOP, points)], np.ones(3)) == cells).all()
    cells[:, 30:40] = cells[:, 60:70] = False
    assert (visual_hull._rounded(cells, [], np.ones(3)) == cells).all()
    # the shape is wider there: the tube is not on its own
    assert (visual_hull._rounded(cells, [(visual_hull._TOP, points)], np.ones(3)) == cells).all()


def test_what_only_seems_to_stand_on_a_disc_is_removed():
    # a disc with a bridge in the middle, and two rods behind that are as high as the bridge
    real = np.zeros((100, 100, 100), bool)
    length, width = np.ogrid[:100, :100]
    real[(length - 70)**2 + (width - 50)**2 <= 28**2, 45:50] = True
    real[(length - 70)**2 + (width - 50)**2 <= 8**2, 50:60] = True
    for at in (28, 64):
        real[:35, at:at + 8, 50:60] = True
    real[20:50, 47:53, 45:50] = True
    cells = (real.any(1)[:, None, :] & real.any(2)[:, :, None]) & real.any(0)[None]
    beside = np.s_[65:75, 28:36, 51:60]
    assert cells[beside].all()  # the outlines have the rods there too
    # what the AI makes of the side view: one rod in the middle
    seen = real.copy()
    seen[:42] = False
    seen[:35, 46:54, 50:60] = True
    points = (np.argwhere(seen) + 0.5) / 100 - 0.5
    result = visual_hull._slimmed(cells, [(visual_hull._SIDE, points)], np.ones(3))
    assert not result[beside].any()
    assert result[real].mean() > 0.98
    for axis in range(3):
        assert (result.any(axis) != cells.any(axis)).mean() < 0.002
    # without a shape of the side view nothing is known
    assert (visual_hull._slimmed(cells, [(visual_hull._TOP, points)], np.ones(3)) == cells).all()
