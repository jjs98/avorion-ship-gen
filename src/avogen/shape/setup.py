"""Fetch the TripoSG code, the model weights and three.js at fixed versions."""

import base64
import hashlib
import io
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_DIR / ".work" / "models"
TRIPOSG_DIR = REPO_DIR / ".work" / "vendor" / "TripoSG"

TRIPOSG_URL = "https://github.com/VAST-AI-Research/TripoSG.git"
TRIPOSG_COMMIT = "a2fce33522cebc080247ad35ab811aeeedc19581"
# Folder name below MODELS_DIR: (Hugging Face repo, revision).
# BiRefNet runs code from its repo: read the .py files before changing its revision.
MODELS = {
    "TripoSG": ("VAST-AI/TripoSG", "2c1c516d22d58db486a058d98d31bb6177344e06"),
    "BiRefNet": ("ZhengPeng7/BiRefNet", "ee8863f3d5a45cee9a24359528309b5b8b8ced06"),
}
# three.js (MIT) for the gallery page: only the files the page imports.
THREE_DIR = REPO_DIR / ".work" / "vendor" / "three"
THREE_VERSION = "0.188.0"
THREE_URL = f"https://registry.npmjs.org/three/-/three-{THREE_VERSION}.tgz"
THREE_SHA512 = (
    "GaivmqgAanchd5Jcw3qV2BY6HwWjkJsYDIuG7MHFNAiVFqrJJjgUtZR+wfCNNIfoWb7pFGcI5nywzfeyvCamYg=="
)
THREE_FILES = (
    "LICENSE",
    "build/three.module.js",
    "examples/jsm/controls/OrbitControls.js",
    "examples/jsm/loaders/GLTFLoader.js",
    "build/three.core.js",
    "examples/jsm/utils/BufferGeometryUtils.js",
    "examples/jsm/utils/SkeletonUtils.js",
)
# Written after a finished download, so that a complete model is not checked again.
MARKER = ".revision"


class SetupError(RuntimeError):
    """A download or the TripoSG checkout failed."""


def _git(*args: str) -> None:
    try:
        subprocess.run(["git", "-C", str(TRIPOSG_DIR), *args], check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise SetupError(
            "TripoSG-Code konnte nicht geladen werden. Prüfen, ob git installiert ist "
            f"und die Internetverbindung steht, dann erneut starten. ({error})"
        ) from error


def _code_complete() -> bool:
    # Without its own .git, git would answer for the surrounding project repository.
    if not (TRIPOSG_DIR / ".git").exists():
        return False
    try:
        head = subprocess.run(
            ["git", "-C", str(TRIPOSG_DIR), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return False  # git is missing; the following _git call reports it
    return head.stdout.strip() == TRIPOSG_COMMIT


def fetch_code() -> None:
    """Check out TripoSG at the pinned commit."""
    if _code_complete():
        print("TripoSG-Code ist vorhanden.")
        return
    print("Lade TripoSG-Code ...")
    TRIPOSG_DIR.mkdir(parents=True, exist_ok=True)
    _git("init", "--quiet")
    _git("fetch", "--quiet", "--depth", "1", TRIPOSG_URL, TRIPOSG_COMMIT)
    _git("checkout", "--quiet", "--detach", "FETCH_HEAD")


def _incomplete_files(target: Path, repo_id: str, revision: str) -> list[str]:
    """Return the files of the repo that are missing or have the wrong size."""
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo_id, revision=revision, files_metadata=True)
    return [
        file.rfilename
        for file in info.siblings
        if not (target / file.rfilename).is_file()
        or (target / file.rfilename).stat().st_size != file.size
    ]


def fetch_models() -> None:
    """Download the models that are missing or incomplete."""
    # Only available with the dependency group "ai".
    from huggingface_hub import snapshot_download

    for name, (repo_id, revision) in MODELS.items():
        target = MODELS_DIR / name
        marker = target / MARKER
        if marker.is_file() and marker.read_text(encoding="utf-8") == revision:
            print(f"Modell {name} ist vorhanden.")
            continue
        print(f"Lade Modell {name} ...")
        marker.unlink(missing_ok=True)
        # With local_dir, snapshot_download only warns if the Hub is unreachable
        # and returns a partial folder, so the files are checked afterwards.
        try:
            snapshot_download(repo_id, revision=revision, local_dir=target)
            incomplete = _incomplete_files(target, repo_id, revision)
        except OSError as error:
            raise SetupError(
                f"Modell {name} konnte nicht geladen oder geprüft werden. "
                f"Internetverbindung prüfen und erneut starten. ({error})"
            ) from error
        if incomplete:
            raise SetupError(
                f"Modell {name} ist unvollständig, es fehlen oder sind zu kurz: "
                f"{', '.join(incomplete)}. Internetverbindung prüfen und erneut starten."
            )
        marker.write_text(revision, encoding="utf-8")


def fetch_three() -> None:
    """Download the three.js files of the gallery viewer from the npm registry."""
    marker = THREE_DIR / MARKER
    if (
        marker.is_file()
        and marker.read_text(encoding="utf-8") == THREE_VERSION
        and all((THREE_DIR / name).is_file() for name in THREE_FILES)
    ):
        print("three.js ist vorhanden.")
        return
    print("Lade three.js ...")
    try:
        with urllib.request.urlopen(THREE_URL, timeout=120) as reply:
            archive = reply.read()
    except OSError as error:
        raise SetupError(
            f"three.js konnte nicht geladen werden. Internetverbindung prüfen. ({error})"
        ) from error
    if base64.b64encode(hashlib.sha512(archive).digest()).decode() != THREE_SHA512:
        raise SetupError("three.js: Die Prüfsumme des Downloads stimmt nicht.")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for name in THREE_FILES:
            target = THREE_DIR / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(f"package/{name}").read())
    marker.write_text(THREE_VERSION, encoding="utf-8")


if __name__ == "__main__":
    try:
        fetch_code()
        fetch_models()
        fetch_three()
    except SetupError as error:
        sys.exit(str(error))
