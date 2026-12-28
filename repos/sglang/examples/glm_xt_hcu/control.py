"""One resident controller owns the RSIPod session and transaction stack."""

import ast
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from adapter import multirank_control as wire
from adapter.lab import SglangLab
from kernel import coordinator as C
from rsipod.lab import RecaptureCoordinator

import nfs
from hooks import MODULE

nfs.enable()

BASE = Path(
    os.environ.get(
        "RSIPOD_GLMXT_BASE_PY",
        str(
            Path(os.environ.get("SGLANG_SRC_DIR", "."))
            / "python/sglang/srt/speculative/eagle_round_graph.py"
        ),
    )
)


def need(value, msg):
    if not value:
        raise RuntimeError(str(msg))


def sha(source):
    return hashlib.sha256(source.encode()).hexdigest()


def edit(base):
    old = "        if barrier is not None:\n            barrier()"
    need(base.count(old) == 1, "expected check_barrier anchor")
    return base.replace(
        old, "        if barrier is None:\n            return\n        barrier()"
    )


def validate_patch(base, new):
    # Top-level shape and all definitions except eligible method bodies stay fixed.
    def signature(source):
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "MonoRound":
                for fn in node.body:
                    if isinstance(fn, ast.FunctionDef) and fn.name in (
                        "check_barrier",
                        "can_run",
                        "run",
                        "_execute",
                        "publish_lengths",
                        "resolve_lengths",
                    ):
                        fn.body = [ast.Pass()]
        return ast.dump(tree)

    need(ast.dump(ast.parse(base)) != ast.dump(ast.parse(new)), "no-op edit")
    need(
        signature(base) == signature(new),
        "only existing eager MonoRound method bodies may change",
    )
    compile(new, str(BASE), "exec")


class ClusterLab(SglangLab):
    def __init__(self, folder, source, generate, production=True):
        self.folder = Path(folder)
        self.source = source
        self.generate = generate
        self.production = production
        self.records = []
        self.gaps = []
        super().__init__(
            {},
            [MODULE],
            receipts=str(self.folder / "receipts.jsonl"),
            rpc_timeout=90,
            check_timeout=300,
        )
        need(not self.session.poisoned(), "initial fingerprint failed")
        self.base_fp = self.status()["fingerprint"]
        self.versions = [self.base_fp]
        self.outputs = {}
        self.hot_stack = []

    def _start_engine(self):
        self.ranks = 16
        self.base_text = {MODULE: self.source}
        self.rank_locks = {i: threading.Lock() for i in range(16)}
        for i in range(16):
            rec = json.loads((self.folder / f"rank-{i:02d}.json").read_text())
            need(
                rec["rank"] == i and rec["node_rank"] == i // 8 and rec["pid"] > 0, rec
            )
            self.records.append(rec)
        need(
            len({(r["node_rank"], r["pid"]) for r in self.records}) == 16,
            "duplicate PID",
        )
        self.ping()
        if self.production:
            owners = [
                json.loads((self.folder / f"owner-{i:02d}.json").read_text())
                for i in range(16)
            ]
            need(
                all(
                    o["rank"] == i
                    and o["pid"] == self.records[i]["pid"]
                    and o["source"] == sha(self.source)
                    for i, o in enumerate(owners)
                ),
                "owner or source mismatch",
            )
            need(
                len({(o["build"], o["plan"]) for o in owners}) == 1,
                "different binaries or plans",
            )
        parts = [
            C.CallParticipant(f"rank{i}", lambda m, p, i=i: self.rank_call(i, m, p))
            for i in range(16)
        ]
        return RecaptureCoordinator(
            parts,
            gap=lambda job: self.at_gap(job, reset=True),
            writer=self.writer,
            interface_version="1-draft",
            phase2_deadline_s=90,
            engine={
                "name": "sglang",
                "version": "0.5.22",
                "commit": os.environ.get("SGLANG_REV"),
            },
        ), [MODULE]

    def _stop_engine(self):
        pass

    def rank_call(self, rank, method, payload=None, timeout=None):
        with self.rank_locks[rank]:
            try:
                return wire.request(
                    self.folder / f"requests-{rank:02d}",
                    method,
                    payload,
                    timeout or self.rpc_timeout,
                )
            except Exception:
                self.dirty = True
                raise

    def all(self, method, payload=None):
        replies, errors = self._fanout(method, payload, timeout=self.rpc_timeout)
        need(
            not errors
            and len(replies) == 16
            and all(v.get("ok") for v in replies.values()),
            (method, str(errors), str(replies)[:600]),
        )
        return replies

    def ping(self):
        responses = self.all("ping")
        for rank, reply in responses.items():
            need(
                reply == {"ok": True, "pid": self.records[rank]["pid"], "rank": rank},
                "PID changed",
            )
        return self.records

    def _probe_participants(self):
        self.ping()
        return True, None

    def at_gap(self, fn, timeout=None, reset=False):
        deadline = time.monotonic() + 90
        while True:
            gap = uuid.uuid4().hex
            try:
                need(
                    wire.request(self.folder / "gap", "gap", gap, timeout=30)["ok"],
                    "gap dispatch",
                )
                parked = self.all("park", gap)
                need(
                    all(
                        v.get("gap_id") == gap and v["rank"] == i
                        for i, v in parked.items()
                    ),
                    "rank mismatch",
                )
            except Exception:
                self.dirty = True
                raise
            idle = all(v.get("idle") is True for v in parked.values())
            record = dict(gap=gap, idle=idle, parked=sorted(parked))
            self.gaps.append(record)
            try:
                if idle:
                    result = fn()
                    if reset:
                        try:
                            self.all("reset", "state")
                            record["reset"] = True
                        except Exception:
                            self.dirty = True
                            raise
                    return result
            finally:
                if not self.dirty:
                    try:
                        released = self.all("release_gap", gap)
                        need(
                            all(
                                v.get("gap_id") == gap and v["rank"] == i
                                for i, v in released.items()
                            ),
                            "bad release",
                        )
                        record["released"] = sorted(released)
                    except Exception:
                        self.dirty = True
                        raise
            need(time.monotonic() < deadline, "not idle, stop traffic and retry")
            time.sleep(0.3)

    def _run_workload(self, workload):
        return self.generate(workload)

    def _build_plan(self, patch, live):
        plan, fs = super()._build_plan(patch, live)
        # Only eager functions, never graph rebuild. Reset is explicitly fanned
        # out in the same gap after commit/undo, including the paired pools.
        plan["undo_resets"] = []
        return plan, fs

    def transaction(self, cmd, body):
        need(not self.dirty, "unknown outcome, review evidence before recovery")
        self.ping()
        before = self.status()
        need(
            not before["poison"]
            and not before.get("recovery_required")
            and before["fingerprint"] == self.versions[-1],
            before,
        )
        if cmd in ("swap-hsaco", "rollback-hsaco", "hsaco-status"):
            from hsaco.transaction import transact

            reply = transact(self, cmd, body)
            if reply["ok"]:
                self.hot_stack = reply["stack"]
            return reply
        if cmd in ("install", "reset"):
            need(
                not self.hot_stack, "rollback HSACO before Python edits or state resets"
            )
        top = self.live_text[-1][MODULE]
        if cmd == "status":
            return {
                "ok": True,
                "status": before,
                "participants": self.records,
                "hsaco_stack": self.hot_stack,
                "sha256": sha(top),
            }
        if cmd == "source":
            return {"ok": True, "source": top, "sha256": sha(top)}
        if cmd == "reset":
            return self.at_gap(lambda: dict(ok=True, reset=self.all("reset", "state")))
        if cmd == "check":
            stack = list(self.session.stack)
            need(
                not stack or json.dumps(body, sort_keys=True) in self.outputs,
                "run this workload on the baseline before installing",
            )
            pre = {t: self.all("proof", t) for t in stack}
            response = self.check(body)
            need(response["ok"], response)
            positive = {}
            for t in stack:
                post = self.all("proof", t)
                counts = {
                    i: {
                        k: v - pre[t][i]["witness"].get(k, 0)
                        for k, v in p["witness"].items()
                    }
                    for i, p in post.items()
                }
                positive[t] = counts
                if not all(v and min(v.values()) > 0 for v in counts.values()):
                    response["ok"] = False
            if stack and not response.get("proven"):
                response["ok"] = False
            response["witness_delta"] = positive
            tokens = response["output"]["tokens"]
            need(bool(tokens), "empty output")
            need(
                isinstance(tokens, list) and all(type(t) is int for t in tokens),
                "invalid token list",
            )
            baseline = self.outputs.setdefault(json.dumps(body, sort_keys=True), tokens)
            response["matches_baseline"] = tokens == baseline
            response["ok"] &= response["matches_baseline"]
            self.ping()
            return response
        need(cmd in ("install", "uninstall"), cmd)
        if cmd == "install":
            need(not self.session.stack, "rollback the active edit first")
            need(self.outputs, "run a baseline check before install")
            new = body["source"]
            need(body["base"] == sha(top), "stale base source")
            validate_patch(top, new)
            (self.folder / f"candidate-{sha(new)}.py").write_text(new)
        else:
            need(
                self.session.stack and body["id"] == self.session.stack[-1],
                "top transaction required",
            )
        response = (
            self.install({"files": {MODULE: new}, "recapture": False})
            if cmd == "install"
            else self.uninstall(body["id"])
        )
        if response.get("ok"):
            state = self.status()
            if cmd == "install":
                need(
                    response["outcome"] == "committed"
                    and response["id"]
                    and state["txns"] == [response["id"]]
                    and state["fingerprint"] != before["fingerprint"],
                    state,
                )
                check = self.all("status", response["id"])
                need(all(v["state"] == "committed" for v in check.values()), check)
                self.versions.append(state["fingerprint"])
            else:
                need(
                    response["undone"] == [body["id"]]
                    and state["fingerprint"] == self.base_fp
                    and not state["txns"],
                    state,
                )
                self.versions.pop()
            response["status"] = state
            self.ping()
        return response


def generate(case, body):
    size = body["input"]
    count = body["out"]
    need(1 <= size <= 131072 and 6 <= count <= 1024, "workload")
    data = {
        "rid": "rsi-" + case["run"] + "-" + str(size) + "-" + str(count),
        "input_ids": [100 + i % 97 for i in range(size)],
        "sampling_params": dict(temperature=0, ignore_eos=True, max_new_tokens=count),
        "stream": False,
    }
    if case["prefill"] == "fake":
        data.update(bootstrap_host="2.2.2.2", bootstrap_room=0)
    request = urllib.request.Request(
        case["url"] + "/generate",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=270
    ) as stream:
        packet = json.load(stream)
    meta = packet["meta_info"]
    tokens = packet["output_ids"]
    need(
        meta["completion_tokens"] == len(tokens) == count
        and meta.get("prompt_tokens") == size
        and (meta.get("finish_reason") or {}).get("type") != "abort",
        meta,
    )
    return dict(tokens=tokens)


def serve(case_dir):
    case = json.loads((case_dir / "case.json").read_text())
    folder = case_dir / "participants"
    # Never reconstruct a live stack from disk after a controller crash.
    (case_dir / "controller.once").touch(exist_ok=False)
    os.environ["SGLANG_REV"] = case["sglang"]
    lab = ClusterLab(
        folder, (case_dir / "base.py").read_text(), lambda body: generate(case, body)
    )
    need(
        all(
            json.loads(p.read_text())["build"] == case["sha256"]
            for p in folder.glob("owner-*.json")
        ),
        "wrong MORI library",
    )
    wire.write(case_dir / "ready.json", lab.transaction("status", {}))
    while True:
        for path, c in wire._commands(case_dir / "commands"):
            start = time.monotonic()
            lab.gaps.clear()
            method = c["method"]
            try:
                reply = lab.transaction(method, c["payload"])
            except Exception as exc:
                reply = dict(ok=False, error=repr(exc))
            reply.update(
                elapsed=time.monotonic() - start, gaps=lab.gaps, dirty=lab.dirty
            )
            record = dict(method=method, wall=time.time(), id=c["id"], reply=reply)
            wire.write(case_dir / "history" / f"{time.time_ns()}-{method}.json", record)
            wire.write(path, dict(id=c["id"], reply=reply))
        time.sleep(0.03)


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
