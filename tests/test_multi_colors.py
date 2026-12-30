import numpy as np
import pytest
from PIL import Image

from avogen.build import colors as coloring
from avogen.build.camera import Camera, find_camera
from test_colors import BLUE, GREY, RED, box, painted, render, rgb

GREEN = (40, 150, 60)


def ship():
    """Red mark on top, blue one below, green stern."""
    return painted(
        (box((2.4, 0.6, 5)), GREY),
        (box((1, 0.1, 1.2), (0.4, 0.33, 0.8)), RED),
        (box((1, 0.1, 1.6), (-0.3, -0.33, -0.6)), BLUE),
        (box((1.6, 0.4, 0.1), (0, 0, -2.53)), GREEN),
        (box((0.5, 0.5, 1), (0.9, 0.5, -1.2)), GREY))


TOP, BELOW, BEHIND = {"yaw": 20, "pitch": 65}, {"yaw": 30, "pitch": -65}, {"yaw": 195, "pitch": 30}


def view(mesh, colors, tint=(1, 1, 1), **where):
    image = np.array(render(mesh, colors, **where)).astype(float)
    image[..., :3] *= tint
    image = Image.fromarray(image.astype(np.uint8), "RGBA")
    return image, find_camera(mesh, coloring.ship_mask(image))


def merged(mesh, views):
    return coloring.analyse_images(
        mesh, [(n, image) for n, (image, _) in enumerate(views, 1)], [c for _, c in views])


def near(colour, wanted):
    return np.abs(np.array(colour) / max(colour) - np.array(wanted) / max(wanted)).max() < 0.2


def where(result, wanted):
    index = [k for k, colour in enumerate(result.palette) if near(colour, wanted)]
    return np.isin(result.labels, index)


@pytest.fixture(scope="module")
def three():
    mesh, colors = ship()
    return mesh, [view(mesh, colors, **v) for v in (TOP, BELOW, BEHIND)]


def test_one_image_gives_what_the_single_analysis_gives(three):
    mesh, views = three
    one = coloring.analyse_images(mesh, [(1, views[0][0])], [views[0][1]])
    single = coloring.analyse_image(mesh, views[0][0])
    assert one.palette == single.palette and one.camera == single.camera
    np.testing.assert_array_equal(one.labels, single.labels)
    np.testing.assert_array_equal(one.points, single.points)


def test_every_side_gets_the_colours_of_the_image_that_sees_it(three):
    mesh, views = three
    result = merged(mesh, views)
    assert len(result.palette) <= 5 and near(result.palette[0], GREY)
    for wanted, inside in (
        (RED, lambda p: p[:, 1] > 0.25), (BLUE, lambda p: p[:, 1] < -0.25),
        (GREEN, lambda p: p[:, 2] < -2.45),
    ):
        found = result.points[where(result, wanted)]
        assert len(found) > 100, (wanted, result.palette)
        assert inside(found).mean() > 0.9, wanted
    # the images share their points: none is there twice
    assert len(np.unique(result.points, axis=0)) == len(result.points)


def test_a_dark_bluish_image_has_the_same_grey(three):
    mesh, _ = three
    colors = ship()[1]
    result = merged(mesh, [view(mesh, colors, **TOP), view(mesh, colors, (0.45, 0.5, 0.65), **BELOW)])
    greys = [c for c in result.palette if np.ptp(c) < 45]
    assert len(greys) == 1, result.palette
    below = where(result, GREY) & (result.points[:, 1] < -0.25)
    assert below.sum() > 1000


def test_an_image_that_does_not_fit_gives_no_colours(three):
    mesh, views = three
    other = Image.new("RGBA", (300, 300))
    other.paste((250, 220, 0, 255), (20, 130, 280, 170))
    other.paste((250, 220, 0, 255), (130, 20, 170, 280))
    result = merged(mesh, [views[0], (other, find_camera(mesh, coloring.ship_mask(other)))])
    assert "Bild 2 passt nicht zur Form; seine Farben wurden nicht verwendet." in result.notes
    assert not any(near(c, (250, 220, 0)) for c in result.palette)


def test_images_that_all_do_not_fit_give_one_colour():
    mesh = box((2, 1, 5))
    image = Image.new("RGBA", (100, 100))
    image.paste((200, 10, 10, 255), (10, 10, 90, 90))
    result = coloring.analyse_images(mesh, [(1, image), (2, image)], [Camera(0, 0, 0, 0.3)] * 2)
    assert len(result.palette) == 1 and not len(result.points)


def test_a_frequent_paint_is_not_displaced_by_tiny_marks():
    """An orange on a tenth of a dark ship outranks specks of three other hues."""
    mesh, colors = painted(
        (box((2.4, 0.6, 5)), (34, 33, 32)),
        (box((1.4, 0.1, 1.6), (0.3, 0.33, 1.2)), (160, 74, 48)),
        (box((1.2, 0.1, 1.2), (-0.4, 0.33, -1.2)), (95, 94, 92)),
        (box((0.14, 0.1, 0.2), (-0.9, 0.33, 1.8)), (30, 60, 190)),
        (box((0.14, 0.1, 0.2), (-0.9, 0.33, 1.0)), (190, 180, 40)),
        (box((0.14, 0.1, 0.2), (-0.9, 0.33, 0.4)), (40, 170, 60)))
    result = merged(mesh, [view(mesh, colors, **TOP)])
    orange = where(result, (160, 74, 48))
    assert 0.05 < orange.mean() < 0.3, result.palette
    [k] = set(result.labels[orange])
    assert k in result.accents
    # its own colour, not that of its most colourful pixels made stronger
    assert np.abs(np.array(result.palette[k]) - (160, 74, 48)).max() < 25


@pytest.mark.parametrize("typical, share, spot, strong", [
    ((114, 171, 194), 0.025, (30, 170, 235), True),  # washed out around a small light
    ((114, 171, 194), 0.05, (30, 170, 235), False),
    ((20, 64, 194), 0.025, (10, 60, 240), False),
])
def test_small_washed_out_marks_get_their_strongest_colour(typical, share, spot, strong):
    lit = np.full((4000, 3), 240.0)
    marks = int(share * len(lit))
    lit[:marks] = typical
    image = np.full((100, 100, 3), 240.0)
    image[:20, :20] = spot
    _, palette, accents = coloring._accents(
        lit, lit, np.zeros(len(lit), int), [(240, 240, 240)],
        [(image, np.ones((100, 100), bool))], 5)
    [k] = accents
    assert near(palette[k], typical) != strong
    if strong:
        assert palette[k][2] > 230 and palette[k][0] < 40
