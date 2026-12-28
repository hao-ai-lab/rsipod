"""Real 16-process CPU participants. Simulates the scheduler broadcast and GPU, not RSIPod."""

import contextlib
import importlib.util
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path
from types import SimpleNamespace as NS

from adapter import multirank_control as wire
from adapter import multirank_launch as ml

from control import BASE, MODULE, ClusterLab, edit, sha


def worker(rank, path, ch):
    # Standalone import of the exact Python policy module, no accelerator.
    spec = importlib.util.spec_from_file_location(MODULE, BASE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = mod
    spec.loader.exec_module(mod)
    sys.modules["torch"] = NS(
        cuda=NS(synchronize=lambda: None, is_initialized=lambda: False),
        manual_seed=lambda _: None,
    )
    import hooks

    class Scheduler:
        def __init__(self):
            self.tp_rank = rank
            self.tp_worker = NS(model_runner=NS(model=object()))
            owner = NS(
                failed=False,
                build_id="fixture",
                _stage_by_epoch={},
                _pool_raw={k: {} for k in ("target", "draft", "kda")},
                _req_last_gen={},
            )
            handle = NS(
                failed=False,
                native=NS(context=rank + 1),
                owner=owner,
                plan=NS(digest="cpu"),
            )
            if os.environ.get("HOT_FIXTURES"):
                from hsaco.mock import configure

                configure(handle, rank)
            self.draft_worker = NS(round_graph=NS(owns_glmxt=True, handle=handle))

        def is_fully_idle(self):
            return True

        def flush_cache(self):
            return True

        def handle_rpc_request(self, req):
            self.rsipod_gap(req.gap_id, quiescent=True)
            return NS(success=True)

    name = "sglang.srt.managers.scheduler"
    sys.modules[name] = NS(Scheduler=Scheduler)

    def serve():
        fixture = Scheduler()
        while True:
            kind, payload = ch.recv()
            if kind == "stop":
                break
            if kind == "gap":
                assert (
                    fixture.handle_rpc_request(
                        NS(
                            method="rsipod_gap",
                            gap_id=payload,
                            parameters={"quiescent": True, "gap_id": payload},
                        )
                    )
                    is None
                )
            if kind == "execute":
                mod.MonoRound.check_barrier(lambda: None)
                ch.send([7, 8, 9])

    hooks.entry(path, name, serve, arm_tier_a=False)


def main():
    ctx = mp.get_context("fork")
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as resources:
        folder = Path(tmp)
        os.environ["RSIPOD_HCU_RUN_DIR"] = tmp
        (folder / "gap").mkdir()
        stop = threading.Event()
        processes = []
        channels = []
        listeners = [
            resources.enter_context(
                Listener(str(folder / f"sock-{n}"), family="AF_UNIX", backlog=8)
            )
            for n in range(2)
        ]
        for i in range(16):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=worker, args=(i, listeners[i // 8].address, child), daemon=True
            )
            proc.start()
            processes.append(proc)
            channels.append(parent)
        try:
            for i in range(2):
                ml.accept_schedulers(
                    listeners[i], folder, i, range(i * 8, i * 8 + 8), resources, stop
                )

            def dispatch():
                while not stop.wait(0.01):
                    for path, c in wire._commands(folder / "gap"):
                        for ch in channels:
                            ch.send(("gap", c["payload"]))
                        wire.write(path, dict(id=c["id"], reply=dict(ok=True)))

            threading.Thread(target=dispatch, daemon=True).start()

            def generate(_):
                for ch in channels:
                    ch.send(("execute", 0))
                assert all(ch.poll(5) and ch.recv() == [7, 8, 9] for ch in channels)
                return {"tokens": [7, 8, 9]}

            lab = ClusterLab(folder, BASE.read_text(), generate, production=True)
            t = lab.transaction
            s = t("status", {})
            assert len(s["participants"]) == 16
            assert t("check", {})["ok"]
            start = time.monotonic()
            res = t("install", dict(source=edit(lab.source), base=sha(lab.source)))
            print(
                "INSTALL",
                res.get("outcome"),
                res.get("id"),
                res.get("codes"),
                str(res.get("findings"))[:400],
                time.monotonic() - start,
                flush=True,
            )
            assert res["ok"], str(res)[:900]
            chk = t("check", {})
            print(
                "CHECK",
                chk["ok"],
                chk["proven"],
                len(chk["witness"]),
                min(min(x.values()) for x in chk["witness_delta"][res["id"]].values()),
                flush=True,
            )
            assert chk["ok"] and len(chk["witness"]) == 16
            start = time.monotonic()
            undo = t("uninstall", dict(id=res["id"]))
            assert (
                undo["ok"] and t("status", {})["status"]["fingerprint"] == lab.base_fp
            )
            print("ROLLBACK", time.monotonic() - start, flush=True)
            assert t("check", {})["ok"]
            assert all(
                len(g["parked"]) == len(g["released"]) == 16
                and g["idle"]
                and g["reset"]
                for g in lab.gaps
            )
            print(
                "PASS CPU 16 registered, stable PIDs, gaps", len(lab.gaps), flush=True
            )
        finally:
            stop.set()
            for ch in channels:
                ch.send(("stop", None))
            for proc in processes:
                proc.join(0.3)
                if proc.is_alive():
                    proc.terminate()


if __name__ == "__main__":
    main()
