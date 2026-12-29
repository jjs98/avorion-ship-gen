"""The AI steps of several images, with stand-ins for the models."""

import gc
import sys
import weakref
from types import SimpleNamespace

import pytest
import trimesh
from PIL import Image

from avogen.build import worker
from avogen.shape import cutout as cutout_module
from avogen.shape import triposg
from avogen.shape.cutout import ShapeError, numbered


def picture(mode="RGB"):
    return Image.new(mode, (40, 40), "red")


def cut_picture():
    image = Image.new("RGBA", (40, 40))
    image.paste((200, 0, 0, 255), (10, 10, 30, 30))
    return image


def test_the_remover_loads_its_model_once(monkeypatch):
    loaded, used = [], []
    monkeypatch.setattr(cutout_module, "_load_model", lambda: loaded.append(1) or "model")
    monkeypatch.setattr(
        cutout_module, "_remove_background", lambda rgb, model: used.append(model))
    remove = cutout_module.background_remover()
    assert not loaded
    remove(picture())
    remove(picture())
    assert loaded == [1] and used == ["model", "model"]


@pytest.fixture
def models(monkeypatch, tmp_path):
    """Stand-ins for both models; fail holds the numbers of the calls that raise."""
    fail = {"cut": set(), "mesh": set()}
    calls = {"cut": 0, "mesh": 0, "load": 0}
    held = []

    class Memory:
        """Stands for what a traceback would keep on the GPU."""

    def step(kind, error):
        calls[kind] += 1
        if calls[kind] in fail[kind]:
            memory = Memory()
            held.append(weakref.ref(memory))
            raise error

    def remove(image):
        step("cut", ShapeError("Im Bild wurde kein Schiff erkannt."))
        return cut_picture()

    def generate(image, seed, pipe):
        step("mesh", MemoryError("secret path C:/x"))
        return trimesh.creation.box()

    def load():
        calls["load"] += 1
        return "pipe"

    monkeypatch.setattr(worker, "_check_environment", lambda: None)
    monkeypatch.setattr(worker.guns, "find", lambda pictures: ({n: [] for n in pictures}, {}))
    monkeypatch.setattr(worker, "background_remover", lambda: remove)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(triposg, "_add_triposg", lambda: None)
    monkeypatch.setattr(triposg, "_free_vram", lambda: None)
    monkeypatch.setattr(triposg, "_load_pipeline", load)
    monkeypatch.setattr(triposg, "_prepare", lambda image: image)
    monkeypatch.setattr(triposg, "_generate", generate)
    for n in (1, 2, 3):
        picture().save(tmp_path / numbered("input.png", n))
    events = []
    return SimpleNamespace(
        fail=fail, calls=calls, held=held, events=events, folder=tmp_path,
        run=lambda: worker._run(tmp_path, lambda **event: events.append(event["step"])))


def meshes(folder):
    return [n for n in (1, 2, 3) if (folder / numbered("mesh.glb", n)).is_file()]


def test_all_images_with_one_model_and_numbered_progress(models):
    models.run()
    assert meshes(models.folder) == [1, 2, 3] and models.calls["load"] == 1
    assert models.events[-7:] == [
        "Bild 1 von 3 freistellen", "Bild 2 von 3 freistellen", "Bild 3 von 3 freistellen",
        "Geschütze und Cockpit suchen",
        "3D-Form 1 von 3 erzeugen", "3D-Form 2 von 3 erzeugen", "3D-Form 3 von 3 erzeugen"
    ]


def test_an_image_that_fails_leaves_no_file(models):
    models.fail["cut"] = {1}
    models.fail["mesh"] = {2}
    models.run()
    assert not (models.folder / "cutout.png").is_file()
    assert meshes(models.folder) == [2]
    assert models.events[-1] == "3D-Form 2 von 2 erzeugen"


def test_if_every_image_fails_each_is_named_with_its_reason(models):
    models.fail["cut"] = {2}
    models.fail["mesh"] = {1, 2}
    with pytest.raises(ShapeError) as raised:
        models.run()
    text = str(raised.value)
    assert "Bild 1: Unerwarteter Fehler" in text and "Bild 3: Unerwarteter Fehler" in text
    assert "Bild 2: Im Bild wurde kein Schiff erkannt." in text
    assert "secret" not in text
    gc.collect()  # as _free_vram does; no traceback is kept, which would hold GPU memory
    assert all(ref() is None for ref in models.held)
