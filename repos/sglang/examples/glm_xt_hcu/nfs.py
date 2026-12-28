"""Invalidate stale NFSv3 directory attributes for the upstream file protocol."""

import ctypes as C
import json
import os
import sys
import time
import uuid

from adapter import multirank_control as wire

_statx = None
if sys.platform == "linux":
    _libc = C.CDLL(None, use_errno=True)
    _statx = getattr(_libc, "statx", None)
    if _statx is not None:
        _statx.argtypes = [C.c_int, C.c_char_p, C.c_int, C.c_uint, C.c_void_p]
        _statx.restype = C.c_int
_scan = wire._commands


def refresh(path):
    if _statx is None:
        return
    # Linux AT_FDCWD, AT_STATX_FORCE_SYNC, STATX_BASIC_STATS.
    if _statx(-100, os.fsencode(path), 0x2000, 0x7FF, C.create_string_buffer(512)):
        code = C.get_errno()
        raise OSError(code, os.strerror(code), str(path))


def commands(folder):
    refresh(folder)
    yield from _scan(folder)


def request(folder, method, payload=None, timeout=120):
    key = uuid.uuid4().hex
    cmd = folder / (key + ".request")
    reply = cmd.with_suffix(".reply")
    wire.write(cmd, dict(id=key, method=method, payload=payload))
    deadline = time.monotonic() + timeout
    refresh_at = time.monotonic() + 0.55
    while time.monotonic() < deadline:
        refresh(folder)
        if reply.is_file():
            data = json.loads(reply.read_text())
            reply.unlink()
            if data["id"] != key:
                raise RuntimeError("incorrect response ID")
            return data["reply"]
        if time.monotonic() >= refresh_at:
            os.utime(folder, None)
            refresh_at = time.monotonic() + 0.55
        time.sleep(wire.POLL_INTERVAL)
    cmd.unlink(missing_ok=True)
    raise TimeoutError(f"{folder.name}: {method} timed out")


def enable():
    wire._commands = commands
    wire.request = request
