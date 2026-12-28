import subprocess
import sys
from types import SimpleNamespace

import pytest

from avogen.shape import setup

REPO_FILES = {"config.json": 2, "vae/model.safetensors": 10}


@pytest.fixture
def target(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(setup, "MODELS", {"Model": ("org/model", "rev2")})
    return tmp_path / "Model"


def fake_hub(monkeypatch, downloaded, reachable=True):
    """Replace huggingface_hub; the download writes `downloaded` and returns normally."""
    calls = []

    def snapshot_download(repo_id, revision, local_dir):
        calls.append("download")
        for name, size in downloaded.items():
            path = local_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * size)
        return str(local_dir)

    class HfApi:
        def repo_info(self, repo_id, revision, files_metadata):
            calls.append("repo_info")
            if not reachable:
                raise ConnectionError("offline")
            siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in REPO_FILES.items()]
            return SimpleNamespace(siblings=siblings)

    hub = SimpleNamespace(HfApi=HfApi, snapshot_download=snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return calls


@pytest.mark.parametrize(
    "downloaded",
    [{"config.json": 2}, {"config.json": 2, "vae/model.safetensors": 4}],
    ids=["missing", "too short"],
)
def test_incomplete_download_writes_no_marker(target, monkeypatch, downloaded):
    target.mkdir()
    (target / setup.MARKER).write_text("rev1", encoding="utf-8")
    fake_hub(monkeypatch, downloaded)

    with pytest.raises(setup.SetupError, match="unvollständig.*vae/model.safetensors"):
        setup.fetch_models()

    assert not (target / setup.MARKER).exists()


def test_unreachable_hub_writes_no_marker(target, monkeypatch):
    fake_hub(monkeypatch, REPO_FILES, reachable=False)

    with pytest.raises(setup.SetupError, match="Model"):
        setup.fetch_models()

    assert not (target / setup.MARKER).exists()


def test_complete_download_is_marked_and_then_skipped(target, monkeypatch):
    calls = fake_hub(monkeypatch, REPO_FILES)
    setup.fetch_models()
    assert (target / setup.MARKER).read_text(encoding="utf-8") == "rev2"

    calls.clear()
    setup.fetch_models()
    assert calls == []


@pytest.mark.parametrize(
    "failure",
    [subprocess.CalledProcessError(128, "git"), FileNotFoundError("git")],
    ids=["git fails", "git missing"],
)
def test_failing_git_call_gives_setup_error(tmp_path, monkeypatch, failure):
    def run(*args, **kwargs):
        raise failure

    monkeypatch.setattr(setup, "TRIPOSG_DIR", tmp_path / "TripoSG")
    monkeypatch.setattr(setup.subprocess, "run", run)

    with pytest.raises(setup.SetupError, match="TripoSG-Code konnte nicht geladen werden"):
        setup.fetch_code()


def picture_hub(monkeypatch, tmp_path, downloaded):
    calls = []

    def snapshot_download(repo_id, revision, local_dir, ignore_patterns):
        calls.append((repo_id, revision, ignore_patterns))
        for name, size in downloaded.items():
            path = local_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * size)

    class HfApi:
        def repo_info(self, repo_id, revision, files_metadata):
            files = REPO_FILES | {"assets/a.png": 3}
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename=n, size=s) for n, s in files.items()])

    hub = SimpleNamespace(HfApi=HfApi, snapshot_download=snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(setup, "MODELS_DIR", tmp_path)
    return calls


@pytest.mark.parametrize("extra", [{}, {"assets/a.png": 3}, {"assets/a.png": 1}],
                         ids=["without assets", "with assets", "half an asset"])
def test_the_picture_model_needs_no_assets(tmp_path, monkeypatch, extra):
    calls = picture_hub(monkeypatch, tmp_path, REPO_FILES | extra)
    setup.fetch_pictures()
    assert calls == [("Tongyi-MAI/Z-Image-Turbo", setup.PICTURE_REVISION, ["assets/*"])]
    marker = tmp_path / "Z-Image-Turbo" / setup.MARKER
    assert marker.read_text(encoding="utf-8") == setup.PICTURE_REVISION


def test_an_incomplete_picture_model_writes_no_marker(tmp_path, monkeypatch):
    picture_hub(monkeypatch, tmp_path, {"config.json": 2})
    with pytest.raises(setup.SetupError, match="unvollständig"):
        setup.fetch_pictures()
    assert not (tmp_path / "Z-Image-Turbo" / setup.MARKER).exists()


def test_setup_ai_does_not_load_the_picture_model():
    assert "Z-Image-Turbo" not in setup.MODELS
