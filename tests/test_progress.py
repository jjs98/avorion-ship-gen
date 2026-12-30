import subprocess

import pytest

from avogen.app import progress


def test_the_rest_follows_the_measured_time_of_a_shape():
    now = [0.0]
    timing = progress.Timing(lambda: now[0])
    timing.note("Bild 1 von 5 freistellen")
    assert timing.remaining() is None
    timing.note("3D-Form 1 von 5 erzeugen")
    assert timing.remaining() == 5 * progress.SHAPE + progress.BUILD
    now[0] = 300  # far slower than usual: noticed before the shape is finished
    assert timing.remaining() == 4 * 300 + progress.BUILD
    now[0] = 360
    timing.note("3D-Form 2 von 5 erzeugen")
    assert timing.remaining() == 4 * 360 + progress.BUILD
    now[0] = 440  # the GPU is free again
    timing.note("3D-Form 3 von 5 erzeugen")
    now[0] = 460
    assert timing.remaining() == 60 + 2 * 80 + progress.BUILD
    timing.note("Blöcke und Farben bauen")
    assert timing.remaining() is None


def test_a_single_image():
    timing = progress.Timing(lambda: 0.0)
    timing.note("3D-Form erzeugen")
    assert timing.remaining() == progress.SHAPE + progress.BUILD


@pytest.mark.parametrize("answer, wanted", [("1187\n", 1187), ("[N/A]\n", None), ("", None)])
def test_free_memory(monkeypatch, answer, wanted):
    monkeypatch.setattr(progress.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout=answer))
    assert progress.free_memory() == wanted


def test_free_memory_without_nvidia(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(progress.subprocess, "run", missing)
    assert progress.free_memory() is None
