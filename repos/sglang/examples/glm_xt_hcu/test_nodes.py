"""CPU only. Two real node-local AF_UNIX listeners with shared storage and 16 participants."""

import concurrent.futures as cf
import contextlib
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

from adapter import multirank_control as wire
from adapter import multirank_launch as ml

from control import BASE, ClusterLab, edit, need, sha
from test_cluster import worker


def wait_for(fn):
    until = time.monotonic() + 125
    while not fn():
        need(time.monotonic() < until, "test timed out")
        time.sleep(0.05)


def main(root, node):
    if os.environ.get("HOT_FIXTURES"):
        wire.METHODS = wire.METHODS | {"hsaco_phase"}
        os.environ["GLMXT_RSIPOD_HSACO"] = "1"
    os.environ["RSIPOD_HCU_RUN_DIR"] = str(root)
    if node == 0:
        root.mkdir(mode=0o700, exist_ok=False)
    wait_for(root.is_dir)
    import nfs

    nfs.refresh(root)
    inbox = root / f"node{node}"
    inbox.mkdir(mode=0o700)
    ctx = mp.get_context("fork")
    stop = threading.Event()
    procs = []
    pipes = []
    with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
        listener = stack.enter_context(Listener(td + "/r", family="AF_UNIX", backlog=8))
        ranks = range(8 * node, 8 * node + 8)
        for rank in ranks:
            p, c = ctx.Pipe()
            process = ctx.Process(
                target=worker, args=(rank, listener.address, c), daemon=True
            )
            process.start()
            procs.append(process)
            pipes.append(p)
        try:
            ml.accept_schedulers(listener, root, node, ranks, stack, stop)

            def events():
                while not stop.wait(0.01):
                    for file, cmd in wire._commands(inbox):
                        for ch in pipes:
                            ch.send((cmd["method"], cmd["payload"]))
                        ok = cmd["method"] == "gap" or all(
                            ch.poll(5) and ch.recv() == [7, 8, 9] for ch in pipes
                        )
                        wire.write(file, dict(id=cmd["id"], reply={"ok": ok}))

            threading.Thread(target=events, daemon=True).start()
            if node == 1:
                wait_for(lambda: (nfs.refresh(root) or (root / "done").exists()))
                return
            (root / "gap").mkdir()

            def broadcast(method, data):
                with cf.ThreadPoolExecutor(2) as pool:
                    responses = list(
                        pool.map(
                            lambda i: wire.request(
                                root / f"node{i}", method, data, timeout=30
                            ),
                            [0, 1],
                        )
                    )
                    need(all(r["ok"] for r in responses), responses)

            def dispatch():
                while not stop.wait(0.01):
                    for file, cmd in wire._commands(root / "gap"):
                        broadcast("gap", cmd["payload"])
                        wire.write(file, dict(id=cmd["id"], reply={"ok": True}))

            threading.Thread(target=dispatch, daemon=True).start()

            def generate(_):
                broadcast("execute", 0)
                return {"tokens": [7, 8, 9]}

            wait_for(
                lambda: (nfs.refresh(root) or len(list(root.glob("rank-*.json"))) == 16)
            )
            lab = ClusterLab(root, BASE.read_text(), generate, production=True)

            def act(method, body=None):
                start = time.monotonic()
                lab.gaps.clear()
                result = lab.transaction(method, body or {})
                result.update(elapsed=time.monotonic() - start, gaps=lab.gaps)
                wire.write(root / f"{time.time_ns()}-{method}.json", result)
                print(
                    method,
                    result.get("outcome", ""),
                    result["ok"],
                    result.get("proven"),
                    result["elapsed"],
                    flush=True,
                )
                need(result["ok"], result)
                return result

            if os.environ.get("HOT_FIXTURES"):
                from hsaco.mock import exercise

                exercise(lab, root)
                return
            original = act("status")["participants"]
            base = act("check")
            install = act(
                "install", {"source": edit(lab.source), "base": sha(lab.source)}
            )
            proof = act("check")
            assert (
                proof["proven"]
                and len(proof["witness"]) == 16
                and len(proof["witness_delta"][install["id"]]) == 16
            )
            undo = act("uninstall", {"id": install["id"]})
            assert undo["status"]["fingerprint"] == lab.base_fp
            assert act("check")["output"] == base["output"]
            assert act("status")["participants"] == original
            print(
                "PASS two hosts 16 ranks positive witness and restored PIDs/fingerprint"
            )
        finally:
            if node == 0:
                (root / "done").touch()
            stop.set()
            for ch in pipes:
                ch.send(("stop", None))
            for p in procs:
                p.join(0.3)
                if p.is_alive():
                    p.terminate()


if __name__ == "__main__":
    assert all(
        os.environ.get(x) == "-1"
        for x in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    )
    main(Path(sys.argv[1]), int(sys.argv[2]))
