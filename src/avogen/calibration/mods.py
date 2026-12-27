"""Read the active mods of an Avorion galaxy from its modconfig.lua."""

import re
from pathlib import Path

_WORKSHOP_ID = re.compile(r'workshopid\s*=\s*"(\d+)"')
# Lua strings (kept, a "--" inside is no comment), block comments, line comments
_STRING_OR_COMMENT = re.compile(
    r""" ("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*') | --\[(=*)\[.*?(?:\]\2\]|\Z) | --[^\n]* """,
    re.DOTALL | re.VERBOSE,
)


def active_mods(modconfig: Path) -> list[str]:
    """Return the workshop ids of all mods listed in modconfig, in file order.

    Comments (`--` and `--[[ ]]`) are ignored. Mods listed only with a path, without a
    workshopid, are not returned.
    """
    text = Path(modconfig).read_text(encoding="utf-8", errors="replace")
    code = _STRING_OR_COMMENT.sub(lambda match: match[1] or " ", text)
    return _WORKSHOP_ID.findall(code)
