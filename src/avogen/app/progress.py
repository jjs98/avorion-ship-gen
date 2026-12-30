"""How long a job still takes, and whether other programs leave it enough of the GPU."""

import re
import subprocess
import sys
import time

# seconds for one 3D shape, and for the ship after the last one
SHAPE, BUILD = 30.0, 45.0
# free memory of the GPU (MB) below which the shapes get slow: they need 6.5 GB, and Windows
# moves what does not fit to the main memory
ENOUGH = 7000
_SHAPE_STEP = re.compile(r"3D-Form (?:(\d+) von (\d+) )?erzeugen")


class Timing:
    """Follows the steps of a job."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._step, self._since = "", clock()
        self._shape = None  # seconds of the last finished shape

    def note(self, step: str) -> None:
        now = self._clock()
        if _SHAPE_STEP.fullmatch(self._step) and step != self._step:
            self._shape = now - self._since
        if step != self._step:
            self._step, self._since = step, now

    def remaining(self) -> int | None:
        """Seconds, None outside of the shapes: the steps before and after them are short. The
        shapes to come take about as long as the last one, and as the current one at least."""
        match = _SHAPE_STEP.fullmatch(self._step)
        if not match:
            return None
        number, count = (int(v or 1) for v in match.groups())
        passed = self._clock() - self._since
        each = max(self._shape or SHAPE, passed)
        return round(each - passed + (count - number) * each + BUILD)


def free_memory() -> int | None:
    """Free memory of the first GPU in MB, None if unknown."""
    try:
        answer = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        return int(answer.stdout.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
