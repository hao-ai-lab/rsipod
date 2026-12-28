"""Scheduler-thread-only HSACO staging. Never replace/release the native owner."""

import ctypes as C
import os

from .bundle import LOADER, contract, digest, key, read, require


def enabled():
    return os.getenv("GLMXT_RSIPOD_HSACO", "0") == "1"


def shmem(o):
    si = o._shmem_info or {}
    require(
        o.backend == "mori"
        and si.get("backend") == "mori"
        and o._prepare_done
        and not o.failed
        and not o._stage_by_epoch,
        "MORI not ready or staged work",
    )
    values = tuple(si[k] for k in ("sym_base", "obj_cpu", "obj_gpu", "heap_bytes"))
    require(
        all(values) and si["pe"] == o.rank // 8 and o._shmem_lib_ref is not None,
        "missing resident MORI pointers",
    )
    return values


class Dispatch:
    def __init__(self, owner, native, blob, expected):
        require(
            enabled() and digest(blob) == key(expected), "wrong HSACO bytes or disabled"
        )
        shmem(owner)
        require(
            native.rank == owner.rank
            and native.header.layout_hash == 0x1EB1967FEFDA2700,
            "plan mismatch",
        )
        # Keep this CDLL alive, including the image and all module handles.
        self.lib = C.CDLL(str(LOADER), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        create = self.lib.glmxt_candidate_v1
        create.argtypes = [
            C.POINTER(type(native)),
            C.c_int,
            C.c_void_p,
            C.POINTER(C.c_void_p),
            C.POINTER(C.c_int),
        ]
        create.restype = C.c_int
        self.run = self.lib.glmxt_candidate_run_v1
        self.run.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p]
        self.run.restype = C.c_int
        self.image = blob
        self.ptr = C.c_void_p()
        blocks = (C.c_int * 6)()
        rc = create(
            C.byref(native),
            owner._torch_device.index,
            C.cast(C.c_char_p(blob), C.c_void_p),
            C.byref(self.ptr),
            blocks,
        )
        require(
            rc == 0 and self.ptr.value and min(blocks) > 0,
            f"candidate staging rc={rc}, occupancy={list(blocks)}",
        )
        self.occupancy = list(blocks)
        self.build_id = expected

    def __call__(self, base_ptr, bucket, slot, stream):
        # runner.py still owns the baseline ptr, its destroy and all epoch checks.
        return self.run(self.ptr, bucket, slot, stream)


class State:
    def __init__(self, h):
        self.h = h
        self.o = o = h.owner
        require(
            callable(getattr(o, "hot_load_hsaco", None)),
            "missing native_hsaco_hook.patch",
        )
        self.base = key(o.build_id)
        self.base_device = os.getenv("RSI_BASE_DEVICE") or None
        if self.base_device:
            key(self.base_device)
            require(
                os.environ["RSI_BASE_SHA256"] == self.base, "cold owner SHA mismatch"
            )
        self.original = self.signature()
        self.loader = digest(LOADER.read_bytes())
        self.contract = contract()
        self.modules = {self.base: h.lib.run}
        self.stack = []
        self.pending = None

    def signature(self):
        h = self.h
        return (
            id(h.owner),
            h.native.context,
            h.native.io,
            h.native.workspace,
            h.ptr.value,
            id(h.lib),
            *shmem(self.o),
        )

    def verify(self):
        require(
            not self.h.failed and self.signature() == self.original,
            "owner or MORI state changed",
        )
        active = self.stack[-1][1] if self.stack else self.base
        require(
            self.o.build_id == active and self.h.lib.run is self.modules[active],
            "dispatch and profile identity diverged",
        )
        return active

    def phase(self, request):
        op, tx = request["phase"], request["tx"]
        if op == "abort":
            # A rejected vote may precede staging. Restore after even a partial publish.
            if self.pending and self.pending["tx"] == tx:
                p = self.pending
                self.h.lib.run = self.modules[p["old"]]
                self.o.build_id = p["old"]
                self.stack = p["before"]
                self.pending = None
        active = self.verify()
        if op == "prepare":
            require(
                request["old"] == active and request["epoch"] == self.h.epoch,
                "stale owner",
            )
            new = key(request["new"])
            require(new != active, "duplicate image")
            require(
                self.loader == digest(LOADER.read_bytes()) == request["loader"]
                and self.contract == contract(),
                "loader or contract changed",
            )
            if request["rollback"]:
                require(
                    self.stack and self.stack[-1][0] == request["rollback"],
                    "wrong rollback transaction",
                )
                after = self.stack[:-1]
                require(
                    new == (after[-1][1] if after else self.base),
                    "rollback target mismatch",
                )
            else:
                try:
                    from ..cold_base import allowed, check_swap
                except ImportError:
                    from cold_base import allowed, check_swap

                check_swap(
                    self.base_device, new, allowed(os.getenv("RSI_HSACO_ALLOW", ""))
                )
                blob, mhash = read(new)
                require(mhash == request["manifest"], "manifest changed")
                after = [*self.stack, [tx, new]]
                if new not in self.modules:
                    require(
                        len(self.modules) <= 32,
                        "retained module limit, cold restart needed",
                    )
                    candidate = self.o.hot_load_hsaco(self.h.native, blob, new)
                    require(
                        candidate.build_id == new
                        and callable(candidate)
                        and len(candidate.occupancy) == 6
                        and min(candidate.occupancy) > 0,
                        "load/occupancy gate",
                    )
                    self.modules[new] = candidate
            self.pending = dict(
                tx=tx,
                old=active,
                before=self.stack,
                after=after,
                new=new,
                epoch=self.h.epoch,
            )
        elif op == "commit":
            p = self.pending
            require(
                p
                and p["tx"] == tx
                and p["epoch"] == self.h.epoch
                and p["old"] == active
                and p["new"] == request["new"],
                "stale commit",
            )
            # No other scheduler work can run in this quiescent gap.
            self.h.lib.run = self.modules[p["new"]]
            self.o.build_id = p["new"]
            self.stack = p["after"]
        elif op not in ("state", "abort"):
            raise ValueError(op)
        active = self.verify()
        result = dict(
            ok=True,
            tx=tx,
            rank=self.o.rank,
            phase=op,
            active=active,
            base=self.base,
            base_device=self.base_device,
            stack=self.stack,
            plan=self.h.plan.digest,
            epoch=self.h.epoch,
            loader=self.loader,
            run_id=id(self.h.lib.run),
        )
        if op == "prepare":
            result.update(
                staged=new,
                manifest=request["manifest"],
                occupancy=getattr(self.modules[new], "occupancy", None),
            )
        return result


def state(h):
    o = h.owner
    if not hasattr(o, "_rsipod_hot"):
        o._rsipod_hot = State(h)
    require(o._rsipod_hot.h is h, "handle replaced")
    return o._rsipod_hot
