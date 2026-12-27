"""Read the active mods of an Avorion galaxy from its modconfig.lua."""

import re
from pathlib import Path

_WORKSHOP_ID = re.compile(r'workshopid\s*=\s*"(\d+)"')


def active_mods(modconfig: Path) -> list[str]:
    """Return the workshop ids of all mods listed in modconfig, in file order.

    Lines commented out with `--` are ignored.
    """
    ids = []
    text = Path(modconfig).read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        for match in _WORKSHOP_ID.finditer(line):
            if "--" not in line[: match.start()]:
                ids.append(match.group(1))
    return ids
