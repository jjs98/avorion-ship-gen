"""What every AI run needs: one at a time, and a process tree that can be ended."""

import ctypes
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path


def old_folders(folder: Path, current: str, keep: int) -> list[Path]:
    """The run folders to delete: all but the current one and the newest `keep` others.

    Only folders named like an id that really are inside of folder.
    """
    root = folder.resolve()
    # resolve: a link or junction would point elsewhere
    found = [
        p for p in folder.iterdir()
        if re.fullmatch(r"[0-9a-f]{16}", p.name) and p.name != current and p.is_dir()
        and not p.is_symlink() and p.resolve() == root / p.name
    ]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found[keep:]


class AiLock:
    """One AI run at a time across processes; the system releases it if a process dies."""

    def __init__(self, path: Path):
        self.path = path
        self._file = None

    def acquire(self) -> bool:
        """False if another holder has it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file = os.open(self.path, os.O_RDWR | os.O_CREAT)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(file, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(file)
            return False
        self._file = file
        return True

    def release(self) -> None:
        if self._file is not None:
            os.close(self._file)  # closing releases the lock
            self._file = None


class Process:
    """A process whose whole tree can be ended.

    On Windows it runs in a job object, which also ends the tree if this process dies.
    """

    def __init__(self, command: list[str], log: Path, ai_lock: AiLock):
        """ai_lock is released when the whole tree is gone."""
        self._ai_lock = ai_lock
        self._lock = threading.Lock()
        self._job = None
        windows = os.name == "nt"
        with open(log, "wb") as errors:
            self._process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                encoding="utf-8", errors="replace",
                env=os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
                # suspended, so that no child can start before it is in the job object
                creationflags=0x4 if windows else 0, start_new_session=not windows)
        if windows:
            try:
                self._job = _windows.create_job(self._process)
            except OSError:
                self._process.kill()
                raise
        self._reaper = threading.Thread(target=self._reap, daemon=True)
        self._reaper.start()

    def lines(self):
        with self._process.stdout as stdout:
            yield from stdout

    def kill(self) -> None:
        with self._lock:
            if os.name != "nt":
                try:
                    os.killpg(self._process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif self._job is not None:
                _windows.kernel32.TerminateJobObject(self._job, 1)

    def wait(self) -> int:
        self._reaper.join()
        return self._process.returncode

    def _reap(self) -> None:
        self._process.wait()
        self.kill()  # children the worker left behind
        with self._lock:
            if self._job is not None:
                _windows.close_job(self._job)
                self._job = None
        self._ai_lock.release()


class _Windows:
    """The few calls for job objects."""

    def __init__(self):
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("times", ctypes.c_int64 * 2), ("LimitFlags", wintypes.DWORD),
                ("working_set", ctypes.c_size_t * 2), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("basic", BasicLimits), ("io", ctypes.c_uint64 * 6),
                ("memory", ctypes.c_size_t * 4),
            ]

        class Accounting(ctypes.Structure):
            _fields_ = [
                ("times", ctypes.c_int64 * 4), ("faults", wintypes.DWORD),
                ("total", wintypes.DWORD), ("active", wintypes.DWORD),
                ("terminated", wintypes.DWORD),
            ]

        self.ExtendedLimits, self.Accounting = ExtendedLimits, Accounting
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.ntdll = ctypes.WinDLL("ntdll")
        handle, pointer = wintypes.HANDLE, ctypes.c_void_p
        for name, result, arguments in (
            ("CreateJobObjectW", handle, [pointer, wintypes.LPCWSTR]),
            ("SetInformationJobObject", wintypes.BOOL,
             [handle, ctypes.c_int, pointer, wintypes.DWORD]),
            ("QueryInformationJobObject", wintypes.BOOL,
             [handle, ctypes.c_int, pointer, wintypes.DWORD, pointer]),
            ("AssignProcessToJobObject", wintypes.BOOL, [handle, handle]),
            ("TerminateJobObject", wintypes.BOOL, [handle, wintypes.UINT]),
            ("CloseHandle", wintypes.BOOL, [handle]),
        ):
            function = getattr(self.kernel32, name)
            function.restype, function.argtypes = result, arguments
        self.ntdll.NtResumeProcess.argtypes = [handle]

    def create_job(self, process: subprocess.Popen):
        """Put a suspended process into a new job object and let it run."""
        job = self.kernel32.CreateJobObjectW(None, None)
        limits = self.ExtendedLimits()
        limits.basic.LimitFlags = 0x2000  # kill on job close
        process_handle = int(process._handle)
        if not (job
                and self.kernel32.SetInformationJobObject(
                    job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                and self.kernel32.AssignProcessToJobObject(job, process_handle)
                and self.ntdll.NtResumeProcess(process_handle) == 0):
            error = ctypes.WinError(ctypes.get_last_error())
            if job:
                self.kernel32.CloseHandle(job)
            raise error
        return job

    def close_job(self, job) -> None:
        """Close the job once its processes are gone (they end a moment after the kill)."""
        counts = self.Accounting()
        end = time.monotonic() + 10
        while (self.kernel32.QueryInformationJobObject(
                job, 1, ctypes.byref(counts), ctypes.sizeof(counts), None)
                and counts.active and time.monotonic() < end):
            time.sleep(0.02)
        self.kernel32.CloseHandle(job)


_windows = _Windows() if os.name == "nt" else None
