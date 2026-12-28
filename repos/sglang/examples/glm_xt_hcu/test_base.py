"""CPU-only, real pinned .so/ELF gates, 16 real RSIPod processes; no dlopen."""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import cold_base
import node
import test_nodes
from hsaco import bundle, mock


def run(case_path, rank):
    assert all(
        os.environ[k] == "-1"
        for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    )
    node.trust_checkouts()
    env = os.environ
    env.update(
        SGLANG_GLMXT_SHMEM="mori",
        SGLANG_GLMXT_DISABLE_COMM="0",
        GLMXT_RSIPOD_HSACO="1",
    )
    before = time.monotonic()
    case = node.wait_case(case_path)
    print("PASS case-ready", rank, round(time.monotonic() - before, 3), case["sha256"])
    meta = node.configure_base(env)
    assert all(case[k] == v for k, v in node.identity().items())
    assert case["base_device"] == env["RSI_BASE_DEVICE"] == meta["hsaco_sha256"]
    fixture = case["base_device"]
    assert bundle.read(fixture)[0] and meta["sha256"] == case["sha256"]
    other = (
        cold_base.MIXED_21 if fixture == cold_base.LEGACY_V2 else cold_base.LEGACY_V2
    )
    bundle.read(other)
    env["HOT_FIXTURES"] = fixture + "," + other
    mock.BASE = case["sha256"]
    original = mock.configure

    def configure(h, i):
        # Instantiate the real per-rank host selector, with CPU only, no prepare.
        owner = cold_base.create_owner(
            NS(tp_rank=i), NS(launches=3, width=6, tp=16, dp=1, ep=16)
        )
        assert owner.build_id == case["sha256"] and owner.library == case["binary"]
        h.owner = owner
        original(h, i)

    mock.configure = configure

    def exercise(lab, root):
        def call(cmd, data=None, ok=True):
            lab.gaps.clear()
            r = lab.transaction(cmd, data or {})
            (root / f"{time.time_ns()}-{cmd}.json").write_text(
                json.dumps(dict(gaps=lab.gaps, result=r))
            )
            print(
                cmd,
                r["ok"],
                r.get("outcome"),
                r.get("active"),
                r.get("error", "")[:120],
                flush=True,
            )
            assert r["ok"] == ok and not lab.dirty
            assert all(
                len(g["parked"]) == len(g["released"]) == 16 and not g.get("reset")
                for g in lab.gaps
            )
            return r

        base = call("hsaco-status")
        assert base["base_device"] == fixture and base["active"] == case["sha256"]

        def ids(r):
            return [r["ranks"][0]["replies"][i]["run_id"] for i in range(16)]

        for phase in ("prepare", "commit"):
            refused = call("swap-hsaco", dict(sha256=fixture), False)
            assert phase in refused["error"] and refused["active"] == case["sha256"]
        swap = call("swap-hsaco", dict(sha256=fixture))
        assert swap["active"] == fixture
        current = call("hsaco-status")
        assert current["active"] == fixture and all(
            i != j for i, j in zip(ids(base), ids(current))
        )
        rejected = call("swap-hsaco", dict(sha256=other), False)
        assert "transition refused" in rejected["error"] and rejected["active"] == fixture
        result = call("rollback-hsaco", dict(id=swap["id"]))
        after = call("hsaco-status")
        assert (
            result["active"] == case["sha256"]
            and ids(after) == ids(base)
            and not after["stack"]
        )
        print(
            "PASS 16 ranks exact pinned base, same-image switch, incompatible cross-version veto, exact rollback"
        )

    mock.exercise = exercise
    test_nodes.main(case_path.parent.parent / "evidence" / case_path.name, rank)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
