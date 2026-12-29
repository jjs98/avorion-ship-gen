"""Pictures with several views of a ship."""

import base64
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from avogen.shape.sheet import split

HEADERS = {"origin": "http://127.0.0.1", "content-type": "image/png"}
GREY = (120, 120, 130)


def sheet(boxes, size=(600, 800), back="white"):
    picture = Image.new("RGB", size, back)
    draw = ImageDraw.Draw(picture)
    for box in boxes:
        draw.rectangle(box, fill=GREY)
    return picture


VIEWS = [(50, 40, 550, 140), (50, 200, 550, 420), (50, 480, 280, 640), (330, 480, 560, 640)]


@pytest.mark.parametrize("back", ["white", (10, 12, 20), (200, 205, 210)])
def test_views_are_cut_out_in_reading_order(back):
    views = split(sheet(VIEWS, back=back))
    assert len(views) == 4
    assert views[0].size == pytest.approx((501 + 80, 101 + 80), rel=0.1)
    assert views[1].size == pytest.approx((501 + 80, 221 + 80), rel=0.1)
    for view in views:
        rim = np.asarray(view)[0]
        assert (rim == np.asarray(Image.new("RGB", (1, 1), back))[0, 0]).all()


def test_one_ship_stays_whole():
    assert split(sheet([(50, 200, 550, 420)])) == []


def test_labels_and_loose_small_parts_are_no_views():
    assert split(sheet([(50, 200, 550, 420), (50, 460, 90, 475), (300, 500, 330, 530)])) == []


def test_a_busy_background_is_not_split():
    noise = np.random.default_rng(1).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    assert split(Image.fromarray(noise)) == []


def test_transparent_background():
    picture = Image.new("RGBA", (600, 800), (0, 0, 0, 0))
    draw = ImageDraw.Draw(picture)
    for box in VIEWS:
        draw.rectangle(box, fill=(*GREY, 255))
    assert len(split(picture)) == 4


def test_only_the_largest_views_are_kept():
    boxes = [(20, 20 + 95 * n, 300 + 20 * n, 80 + 95 * n) for n in range(8)]
    views = split(sheet(boxes))
    assert len(views) == 6 and views[0].width < views[-1].width


def test_neighbour_is_painted_over():
    """An L around a second view: the box of the first contains the other."""
    picture = sheet([(50, 50, 120, 700), (50, 630, 550, 700), (350, 60, 540, 300)])
    views = split(picture)
    # the small one lies in the box of the large one: not a view of its own
    assert views == []
    picture = sheet([(50, 50, 120, 700), (50, 630, 400, 700), (300, 60, 560, 500)])
    large = max(split(picture), key=lambda v: v.height)
    grey = (np.asarray(large) == GREY).all(axis=2)
    assert grey.sum() == pytest.approx(71 * 580 + 351 * 71, rel=0.01)


def test_route(tmp_path):
    from fastapi.testclient import TestClient

    from avogen.app.server import create_app

    file = io.BytesIO()
    sheet(VIEWS).save(file, "PNG")
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as api:
        found = api.post(
            "/api/split", content=file.getvalue(), headers=HEADERS).json()["images"]
        assert len(found) == 4
        assert Image.open(io.BytesIO(base64.b64decode(found[0]))).format == "PNG"
        assert api.post("/api/split", content=b"kein Bild", headers=HEADERS).status_code == 422
