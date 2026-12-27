import sys
import threading
import urllib.request
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from avogen.shape import cutout as cutout_module
from avogen.shape import triposg
from avogen.shape.cutout import ShapeError, check_cutout, cutout, has_usable_alpha
from avogen.shape.gallery import make_server, write_gallery
from avogen.shape.setup import TRIPOSG_DIR
from avogen.shape.triposg import MeshReport, image_to_mesh


def rgba(alpha_box):
    a = np.zeros((100, 100), np.uint8); x0, y0, x1, y1 = alpha_box; a[y0:y1, x0:x1] = 255
    return Image.merge("RGBA", [Image.new("L", (100, 100), 90)] * 3 + [Image.fromarray(a)])


def test_opaque_alpha_is_not_usable():
    assert not has_usable_alpha(rgba((0, 0, 100, 100)))
    assert has_usable_alpha(rgba((20, 20, 80, 80)))


def test_empty_cutout_is_rejected():
    with pytest.raises(ShapeError, match="kein Schiff erkannt"):
        check_cutout(rgba((0, 0, 0, 0)))


def test_cutout_filling_the_image_is_rejected():
    with pytest.raises(ShapeError, match="fast das ganze Bild"):
        check_cutout(rgba((0, 0, 100, 100)))


def test_existing_alpha_is_kept():
    img = rgba((20, 20, 80, 80))
    assert cutout(img).tobytes() == img.tobytes()


def test_gallery_contains_all_items(tmp_path):
    img, glb = tmp_path / "a b.png", tmp_path / "a b.glb"
    rgba((20, 20, 80, 80)).save(img); trimesh.creation.box().export(glb)
    page = write_gallery([(img, glb, MeshReport(12.3, 7.9, 12, True))], tmp_path / "g")
    html = page.read_text(encoding="utf-8")
    assert "a b" in html and "12,3 s" in html and "7,9 GB" in html


def test_gallery_escapes_names_and_shows_errors(tmp_path):
    img, glb = tmp_path / "Jäger & Co #1.png", tmp_path / "o.glb"
    rgba((20, 20, 80, 80)).save(img); trimesh.creation.box().export(glb)
    page = write_gallery(
        [(img, glb, MeshReport(1.0, 1.0, 12, True))],
        tmp_path / "g",
        errors=[(tmp_path / "<x>.png", "Im Bild wurde <nichts> gefunden")],
    )
    html = page.read_text(encoding="utf-8")
    assert "Jäger &amp; Co #1" in html
    assert 'src="images/J%C3%A4ger%20%26%20Co%20%231.png"' in html
    assert "&lt;x&gt;.png" in html and "&lt;nichts&gt;" in html
    assert "<x>" not in html


def test_server_is_local_and_sends_mime_types(tmp_path):
    for name in ("index.html", "a b.glb", "m.js"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    server = make_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        host, port = server.server_address
        types = {}
        for name in ("index.html", "a%20b.glb", "m.js"):
            with urllib.request.urlopen(f"http://{host}:{port}/{name}") as reply:
                types[name] = reply.headers["Content-Type"]
    finally:
        server.shutdown()
        server.server_close()
    assert host == "127.0.0.1"
    assert types == {
        "index.html": "text/html; charset=utf-8",
        "a%20b.glb": "model/gltf-binary",
        "m.js": "text/javascript",
    }


def test_missing_image_folder_is_created_with_hint(tmp_path, capsys):
    images = tmp_path / "images"
    triposg.main([str(images), str(tmp_path / "shapes")])
    assert images.is_dir() and not (tmp_path / "shapes").exists()
    assert "Lege Bilder" in capsys.readouterr().out


def test_failing_image_does_not_stop_the_others(tmp_path, monkeypatch):
    images, out = tmp_path / "images", tmp_path / "shapes"
    images.mkdir()
    for name in ("a.png", "b.png"):
        rgba((20, 20, 80, 80)).save(images / name)

    def fake(image, out_glb, seed=42):
        if image.name == "a.png":
            raise ShapeError("kaputt")
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        trimesh.creation.box().export(out_glb)
        return MeshReport(1.0, 1.0, 12, True)

    monkeypatch.setattr(triposg, "image_to_mesh", fake)
    monkeypatch.setattr(triposg, "three_complete", lambda: True)
    triposg.main([str(images), str(out)])
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "kaputt" in html and "meshes/b.png.glb" in html


@pytest.mark.ai
def test_example_image_gives_mesh(tmp_path):
    src = TRIPOSG_DIR / "assets/example_data/hjswed.png"
    r = image_to_mesh(src, tmp_path / "o.glb")
    assert r.faces > 1000 and r.peak_vram_gb < 15
    assert trimesh.load(tmp_path / "o.glb", force="mesh").extents.min() > 0


def test_opaque_alpha_gets_the_background_removed(monkeypatch):
    removed = rgba((20, 20, 80, 80))
    calls = []
    monkeypatch.setattr(cutout_module, "_remove_background", lambda rgb: calls.append(rgb) or removed)
    assert cutout(rgba((0, 0, 100, 100))) is removed
    assert [image.mode for image in calls] == ["RGB"]


def fake_triposg(monkeypatch, sample=None, error=None):
    """Replace torch and the TripoSG pipeline, so that _generate runs without a GPU."""

    class Pipeline:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def to(self, *args):
            return self

        def __call__(self, **kwargs):
            if error:
                raise error
            return SimpleNamespace(samples=[sample])

    torch = SimpleNamespace(
        float16=None,
        no_grad=nullcontext,
        Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name in ("triposg", "triposg.pipelines"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "triposg.pipelines.pipeline_triposg",
        SimpleNamespace(TripoSGPipeline=Pipeline),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"error": AttributeError("'NoneType' object has no attribute 'astype'")},
        {"sample": (np.zeros((3, 3)), np.zeros((0, 3), int))},
        {"sample": (None, None)},
    ],
    ids=["pipeline fails", "no faces", "no vertices"],
)
def test_empty_mesh_is_a_shape_error(monkeypatch, kwargs):
    fake_triposg(monkeypatch, **kwargs)
    with pytest.raises(ShapeError, match=triposg.NO_SHAPE):
        triposg._generate(rgba((20, 20, 80, 80)), seed=1)


def test_other_attribute_errors_are_not_hidden(monkeypatch):
    fake_triposg(monkeypatch, error=AttributeError("something else"))
    with pytest.raises(AttributeError, match="something else"):
        triposg._generate(rgba((20, 20, 80, 80)), seed=1)


@pytest.mark.parametrize("result", ["Error: no object", None])
def test_failed_preparation_is_a_shape_error(monkeypatch, result):
    fake = SimpleNamespace(prepare_image=lambda *args, **kwargs: result)
    monkeypatch.setitem(sys.modules, "image_process", fake)
    with pytest.raises(ShapeError, match="nicht vorbereitet"):
        triposg._prepare(rgba((20, 20, 80, 80)))
