"""Fetch the TripoSG code and the model weights at fixed revisions."""

import subprocess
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
        snapshot_download(repo_id, revision=revision, local_dir=target)
        marker.write_text(revision, encoding="utf-8")


if __name__ == "__main__":
    fetch_code()
    fetch_models()
