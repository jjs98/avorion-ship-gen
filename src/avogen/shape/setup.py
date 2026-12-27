"""Fetch the TripoSG code and the model weights at fixed revisions."""

import subprocess
import sys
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
# Written after a finished download, so that a complete model is not checked again.
MARKER = ".revision"


class SetupError(RuntimeError):
    """A model could not be downloaded completely."""


def _git(*args: str) -> None:
    subprocess.run(["git", "-C", str(TRIPOSG_DIR), *args], check=True)


def _code_complete() -> bool:
    # Without its own .git, git would answer for the surrounding project repository.
    if not (TRIPOSG_DIR / ".git").exists():
        return False
    head = subprocess.run(
        ["git", "-C", str(TRIPOSG_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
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


if __name__ == "__main__":
    try:
        fetch_code()
        fetch_models()
    except SetupError as error:
        sys.exit(str(error))
