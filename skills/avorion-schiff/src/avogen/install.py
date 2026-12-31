"""Put the skill where AI tools look for skills."""

import shutil
from pathlib import Path

from avogen.game import ROOT_DIR

NAME = "avorion-schiff"
# folders below the home of the user or below a project
PLACES = {
    "claude": (".claude/skills",),
    # shared by Codex, Gemini CLI, Cursor, GitHub Copilot and others
    "andere": (".agents/skills",),
}
PLACES["alle"] = PLACES["claude"] + PLACES["andere"]
_LEFT_OUT = shutil.ignore_patterns(".venv", "__pycache__", "*.egg-info", ".pytest_cache")


def install(tools: str, base: Path) -> list[Path]:
    """Copy the skill below this folder; an older copy of it is replaced."""
    done = []
    for place in PLACES[tools]:
        target = base / place / NAME
        if target.resolve() == ROOT_DIR:
            continue
        if target.exists():
            # only what is this skill
            if not (target / "SKILL.md").is_file() or f"name: {NAME}" not in (
                    target / "SKILL.md").read_text(encoding="utf-8"):
                raise ValueError(f"{target} gibt es schon und ist nicht dieser Skill.")
            shutil.rmtree(target)
        shutil.copytree(ROOT_DIR, target, ignore=_LEFT_OUT)
        done.append(target)
    return done
