"""Put the skill where AI tools look for skills."""

import shutil
from pathlib import Path

from avogen.game import ROOT_DIR

NAME = "avorion-ship-builder"
# folders below the home of the user or below a project
PLACES = {
    "claude": (".claude/skills",),
    # shared by Codex, Gemini CLI, Cursor, GitHub Copilot and others
    "others": (".agents/skills",),
}
PLACES["all"] = PLACES["claude"] + PLACES["others"]
_LEFT_OUT = shutil.ignore_patterns(".venv", "__pycache__", "*.egg-info", ".pytest_cache")


def install(tools: str, base: Path) -> list[Path]:
    """Copy the skill below this folder; an older copy of it is replaced."""
    targets = [base / place / NAME for place in PLACES[tools]]
    targets = [target for target in targets if target.resolve() != ROOT_DIR]
    for target in targets:
        _check(target)
    for target in targets:
        # the old copy goes only when the new one is complete
        new, old = (target.with_name(f".{NAME}-{end}") for end in ("new", "old"))
        for rest in (new, old):
            if rest.exists():
                shutil.rmtree(rest)
        shutil.copytree(ROOT_DIR, new, ignore=_LEFT_OUT)
        if target.exists():
            target.rename(old)
        new.rename(target)
        shutil.rmtree(old, ignore_errors=True)
    return targets


def _check(target: Path) -> None:
    """ValueError if something stands there that is not a plain copy of this skill."""
    if not target.exists() and not target.is_symlink():
        return
    if target.resolve() != target.parent.resolve() / NAME:
        raise ValueError(f"{target} is a link and is left as it is.")
    guide = target / "SKILL.md"
    if not guide.is_file() or f"name: {NAME}" not in guide.read_text(encoding="utf-8"):
        raise ValueError(f"{target} already exists and is not this skill.")
    if not (target / "src" / "avogen").is_dir():
        raise ValueError(f"{target} only points to the skill and is left as it is.")
    ours = {path.name for path in ROOT_DIR.iterdir()} | {".venv", "__pycache__"}
    foreign = sorted(path.name for path in target.iterdir() if path.name not in ours)
    if foreign:
        raise ValueError(f"{target} contains other files, please move them first: "
                         f"{', '.join(foreign)}")
