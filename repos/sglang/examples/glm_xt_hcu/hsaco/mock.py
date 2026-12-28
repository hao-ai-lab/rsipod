"""CPU-only test fixture, never imported by the production launcher."""

import json
import os
from types import SimpleNamespace as NS

from .bundle import digest, read
from .runtime import State

BASE = "a" * 64


def configure(h, rank):
    assert os.environ["HIP_VISIBLE_DEVICES"] == "-1"
    h.epoch = 17
    h.ptr = NS(value=41)
    h.native.io = 42
    h.native.workspace = 43
    h.lib = NS(run=lambda *_: BASE)
    o = h.owner
    o.build_id = BASE
    o.rank = rank
    o.backend = "mori"
    o._shmem_lib_ref = object()
    o._prepare_done = True
    o._shmem_info = dict(
        sym_base=700,
        obj_cpu=701,
        obj_gpu=702,
        pe=rank // 8,
        heap_bytes=1048576,
        backend="mori",
    )
    o._carry_ready = True
    o._committed_carry_sig = ((3, 4), (7, 8), 2)
    o._req_last_gen[3] = 7
    o.ws = bytearray(b"epoch17-ack13-ready-banks")
    o.journal = bytearray(b"kda-ring")

    def load(plan, blob, expected):
        assert plan is h.native and digest(blob) == expected

        def run(*_):
            return expected

        run.build_id = expected
        run.occupancy = [1] * 6
        return run

    o.hot_load_hsaco = load
    original = State.phase
    failed = set()

    def phase(self, request):
        step = request["phase"]
        # One failure while preparing. One after local activation to test compensation.
        if rank == 9 and step == "prepare" and step not in failed:
            failed.add(step)
            raise RuntimeError("fixture missing occupancy rank 9")
        reply = original(self, request)
        assert h.lib.run() == o.build_id and h.epoch == 17 and h.ptr.value == 41
        assert o.ws == b"epoch17-ack13-ready-banks" and o.journal == b"kda-ring"
        assert (
            o._carry_ready
            and o._committed_carry_sig == ((3, 4), (7, 8), 2)
            and o._req_last_gen == {3: 7}
        )
        if rank == 5 and step == "commit" and step not in failed:
            failed.add(step)
            raise RuntimeError("fixture failed after activation rank 5")
        return reply

    State.phase = phase


def exercise(lab, root):
    a, b = os.environ["HOT_FIXTURES"].split(",")
    for k in (a, b):
        read(k)

    def call(method, payload=None, ok=True):
        lab.gaps.clear()
        result = lab.transaction(method, payload or {})
        assert result["ok"] == ok and not lab.dirty, str(result)[:500]
        assert all(len(r["replies"]) == 16 for r in result["ranks"])
        assert all(
            g["idle"] and not g.get("reset") and len(g["released"]) == 16
            for g in lab.gaps
        )
        path = root / (
            "hot-" + str(len(list(root.glob("hot-*.json")))) + "-" + method + ".json"
        )
        path.write_text(json.dumps(dict(result=result, gaps=lab.gaps)))
        print(
            method,
            result.get("outcome"),
            result["active"][:12],
            result.get("error", "")[:110],
            flush=True,
        )
        return result

    def ids():
        return {
            k: v["run_id"]
            for k, v in call("hsaco-status")["ranks"][0]["replies"].items()
        }

    baseline = ids()
    for stage in ("prepare", "commit"):
        fail = call("swap-hsaco", dict(sha256=a), False)
        assert stage in fail["error"] and fail["active"] == BASE and ids() == baseline
    one = call("swap-hsaco", dict(sha256=a))
    original = ids()
    assert one["active"] == a and all(original[k] != v for k, v in baseline.items())
    two = call("swap-hsaco", dict(sha256=b))
    assert two["active"] == b
    try:
        lab.transaction("rollback-hsaco", dict(id=one["id"]))
    except ValueError:
        pass
    else:
        raise AssertionError("stale rollback accepted")
    assert (
        call("rollback-hsaco", dict(id=two["id"]))["active"] == a and ids() == original
    )
    assert (
        call("rollback-hsaco", dict(id=one["id"]))["active"] == BASE
        and ids() == baseline
    )
    print(
        "PASS HSACO 16 ranks, failed prepare and commit compensated, exact nested handles restored"
    )
