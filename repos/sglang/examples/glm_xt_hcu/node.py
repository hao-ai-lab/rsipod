"""Commands run inside each task container. Only live start performs GPU preflight."""

import errno
import fcntl
import json
import os
import re
import subprocess as sp
import sys
import threading
import time
import urllib.request
from pathlib import Path

import m2_node as m2
from adapter import multirank_control as wire

import cold_base
import nfs
from control import BASE, edit, need, sha

ROOT = Path(__file__).resolve().parent
RSI = Path(os.environ.get("RSIPOD_DIR", Path(__file__).resolve().parents[4]))
MONO_ROOT = Path(os.environ.get("MONO_ROOT", str(ROOT.parent)))
MONO_REPO = Path(os.environ.get("MONO_REPO_DIR", "sgl-amd-mono"))


def trust_checkouts():
    # Job-local git settings only, never --global and never a wildcard.
    index = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    for repo in (RSI, m2.SRT, MONO_REPO):
        if repo.exists():
            os.environ[f"GIT_CONFIG_KEY_{index}"] = "safe.directory"
            os.environ[f"GIT_CONFIG_VALUE_{index}"] = str(repo.resolve())
            index += 1
    os.environ["GIT_CONFIG_COUNT"] = str(index)


def wait_case(run, timeout=60.0):
    path = run / "case.json"
    deadline = time.monotonic() + timeout
    while True:
        try:
            for p in (run.parent.parent, run.parent, run, path):
                nfs.refresh(p)
            case = json.loads(path.read_text())
            need(case["run"] == run.name, "foreign run ID")
            nfs.refresh(run / "participants")
            nfs.refresh(run / "base.py")
            return case
        except OSError as e:
            if e.errno not in (errno.ENOENT, errno.ESTALE, errno.EAGAIN):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(f"shared case not visible: {path}") from e
            time.sleep(0.2)


def git(path):
    return sp.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def launch_script():
    s = (MONO_ROOT / "start_mono.sh").read_text()
    target = "exec python3 -u -m sglang.launch_server "
    need(s.count(target) == 1, "launcher changed")
    repl = (
        'export PYTHONPATH="$RSI_DIR:$RSIPOD_DIR/core:$RSIPOD_DIR/repos/sglang:$PYTHONPATH"\n'
        'exec python3 -Bu "$RSI_DIR/launch.py" --rsipod-hcu '
    )
    return s.replace(target, repl)


def configure_base(env):
    # Preserve the v1 selector when no pinned base was requested.
    env.pop("RSI_BASE_DEVICE", None)
    meta = cold_base.select(env)
    if meta is not None:
        m2.inventory = lambda: cold_base.inventory(meta)
    return meta


def identity():
    rev = git(RSI)
    expected_rev = os.environ.get("RSIPOD_EXPECTED_REV")
    if expected_rev:
        need(rev == expected_rev, "wrong RSIPod revision")
    base, meta = m2.inventory()
    return dict(
        identity=base,
        rsipod=rev,
        sglang=git(BASE.parent),
        mono=git(m2.MONO),
        sha256=meta["sha256"],
        binary=meta["binary"],
        base_device=meta.get("hsaco_sha256"),
        base_manifest=meta.get(
            "manifest", str(Path(meta["binary"]).parent / "glmxt_build_manifest.json")
        ),
        base_manifest_sha=meta["manifest_sha"],
        approved_hsaco=meta.get("reviewed", []),
        base_source=meta.get("source", meta["binary"]),
        launcher=sha(launch_script()),
        adapter={p.name: m2.digest(p) for p in ROOT.glob("*.py")},
        hot_files={
            p.name: m2.digest(p)
            for p in (ROOT / "hsaco").iterdir()
            if p.suffix in (".py", ".so")
        },
    )


def spawn(run, tag, args, env):
    # Hold the same per-host lock as M2 through the launcher's exec.
    inherited = ()
    if tag.startswith("server"):
        lock = open("/tmp/glmxt_m2_bringup.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inherited = (lock.fileno(),)
    with (run / f"{tag}.boot.log").open("xb") as f:
        p = sp.Popen(
            pass_fds=inherited,
            args=args,
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdin=sp.DEVNULL,
            stdout=f,
            stderr=sp.STDOUT,
        )
    wire.write(run / f"{tag}.pid.json", dict(pid=p.pid, start=m2.pid_info(p.pid)))
    print(tag, p.pid, flush=True)


def main():
    os.umask(0o077)
    trust_checkouts()
    cmd, rid, rank, *extra = sys.argv[1:]
    rank = int(rank)
    need(re.fullmatch(r"[a-zA-Z0-9_-]{1,55}", rid), "run ID")
    run = ROOT / "runs" / rid
    master_host = os.environ.get("MASTER_HOST") or os.environ.get("NODE0_IP", "192.0.2.1")
    node_ip = os.environ.get("NODE_IP") or os.environ.get(
        f"NODE{rank}_IP", f"192.0.2.{rank + 1}"
    )
    master_addr = os.environ.get(
        "MASTER_ADDR", f"{master_host}:{os.getenv('DIST_PORT', '29909')}"
    )
    env = dict(
        os.environ,
        RUN_ID=rid,
        RUN_DIR=str(run),
        RSIPOD_HCU_RUN_DIR=str(run / "participants"),
        RSIPOD_DIR=str(RSI),
        RSI_DIR=str(ROOT),
        PREFILL=os.getenv("PREFILL", "fake"),
        TOPOLOGY="tp16ep16",
        MAX_TOTAL_TOKENS="2200000",
        AUDIT=os.getenv("AUDIT", "1"),
        SGLANG_GLMXT_MONO="strict",
        SGLANG_GLMXT_SHMEM="mori",
        SGLANG_GLMXT_SHMEM_AUTO_INIT="1",
        SGLANG_GLMXT_DISABLE_COMM="0",
        SGLANG_GLMXT_PROVIDER="m1_tests.glmxt_selected_provider",
        SGLANG_DIAG_BYPASS_HEALTH_GENERATE="1",
        SGLANG_PROFILE_V2="0",
        MONO_DEPS=os.environ.get("MONO_DEPS", ""),
        PORT=os.getenv("PORT", "30539"),
        MASTER_ADDR=master_addr,
        MODEL_PATH=os.environ.get("MODEL_PATH", ""),
        SRC_DIR=os.environ.get("SGLANG_SRC_DIR", ""),
        DRY_RUN="0",
        SIM_ACC="3.2",
        TOKEN_MODE="fixed",
    )
    for k in (
        "SGLANG_GLMXT_PEERS_JSON",
        "SGLANG_GLMXT_MORI_HANDLE_JSON",
        "SGLANG_GLMXT_DUSHMALLOC",
        "SGLANG_GLMXT_LIB",
    ):
        env.pop(k, None)
    os.environ.update(
        {k: env[k] for k in ("PORT", "MASTER_ADDR", "SGLANG_GLMXT_SHMEM")}
    )
    if cmd in ("preview", "preflight", "init", "case-ready", "start"):
        configure_base(env)
    tag = "server" + str(rank)
    args = [
        "bash",
        "-c",
        launch_script(),
        "start_mono.sh",
        str(rank),
        node_ip,
    ]
    if cmd == "preview":
        sp.run(["bash", "-n", "-c", args[2]], check=True)
        data = json.loads(sp.check_output(args, env=dict(env, DRY_RUN="json")))
        print(
            json.dumps(
                dict(
                    node=rank,
                    env=data["env"],
                    argv=data["argv"],
                    revision=git(RSI),
                    pinned=identity(),
                )
            )
        )
        return
    if cmd == "preflight" and env.get("GLMXT_RSIPOD_HSACO") == "1":
        import ast

        tree = ast.parse((m2.MONO / "native.py").read_text())
        need(
            any(
                isinstance(c, ast.ClassDef)
                and c.name == "_Owner"
                and any(
                    isinstance(f, ast.FunctionDef) and f.name == "hot_load_hsaco"
                    for f in c.body
                )
                for c in tree.body
            ),
            "native_hsaco_hook.patch not yet merged",
        )
        need(
            (ROOT / "hsaco" / "libglmxt_candidate_v1.so").is_file()
            and env["AUDIT"] == "1",
            "requires hot loader and AUDIT=1",
        )
    if cmd == "preflight":
        need(not run.exists(), "new run ID required")
        m2.preflight(rank, run)
        return
    if cmd == "init":
        run.mkdir(mode=0o700, parents=True, exist_ok=False)
        for sub in ("participants", "commands", "history"):
            (run / sub).mkdir(mode=0o700)
        (run / "base.py").write_text(BASE.read_text())
        wire.write(
            run / "case.json",
            dict(
                **identity(),
                url="http://127.0.0.1:" + env["PORT"],
                prefill=env["PREFILL"],
                run=rid,
                master=env["MASTER_ADDR"],
                audit=env["AUDIT"],
                hot=env.get("GLMXT_RSIPOD_HSACO", "0"),
            ),
        )
        return
    case = wait_case(run)
    if cmd == "case-ready":
        need(
            all(case[k] == v for k, v in identity().items()),
            "case does not match local checkout or artifacts",
        )
        need(case["hot"] == env.get("GLMXT_RSIPOD_HSACO", "0"), "hot mode mismatch")
        print(
            json.dumps(
                dict(
                    node=rank,
                    case_ready=True,
                    sha256=case["sha256"],
                    base_device=case.get("base_device"),
                )
            )
        )
        return

    env["GLMXT_RSIPOD_HSACO"] = case.get("hot", "0")
    if cmd == "connect":
        env["RSI_BASE_DEVICE"] = case.get("base_device") or ""
        env["RSI_BASE_SHA256"] = case["sha256"]
        env["RSI_HSACO_ALLOW"] = ",".join(case.get("approved_hsaco", []))

    def alive(which):
        f = run / f"{which}.pid.json"
        return f.is_file() and m2.owned(json.loads(f.read_text()), rid)

    if cmd == "start":
        need(all(case[k] == v for k, v in identity().items()), "mismatched artifacts")
        need(
            (case["prefill"], case["master"], case["audit"], case["url"])
            == (
                env["PREFILL"],
                env["MASTER_ADDR"],
                env["AUDIT"],
                "http://127.0.0.1:" + env["PORT"],
            ),
            "configuration changed",
        )
        m2.check_idle(m2.sample())
        spawn(run, tag, args, env)
        return
    if cmd in ("inspect", "connect"):
        nfs.refresh(run / "participants")
    if cmd == "inspect":
        path = run / f"rank{rank}.log"
        print(
            json.dumps(
                dict(
                    node=rank,
                    alive=alive(tag),
                    controller=alive("control") if not rank else None,
                    registered=len(list((run / "participants").glob("rank-*.json"))),
                    ready=(run / "ready.json").exists(),
                    errors=[
                        p.read_text() for p in (run / "participants").glob("*.error")
                    ],
                    log=sp.check_output(
                        [
                            "tail",
                            "-n",
                            "2",
                            str(path if path.exists() else run / f"{tag}.boot.log"),
                        ],
                        text=True,
                    )[-700:],
                )
            )
        )
        return
    if cmd == "connect":
        need(not rank and alive(tag), "rank0 absent")
        need(
            len(list((run / "participants").glob("rank-*.json"))) == 16,
            "incomplete registration",
        )
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            case["url"] + "/ready", timeout=8
        ) as resp:
            need(resp.status == 200, "service not ready")
        for k in (
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        ):
            env[k] = "-1"
        spawn(run, "control", [sys.executable, "-Bu", "control.py", str(run)], env)
        return
    if cmd == "stop":
        for t in ["control", tag] if rank == 0 else [tag]:
            if alive(t):
                m2.terminate(json.loads((run / f"{t}.pid.json").read_text()), rid)
                need(not alive(t), "shutdown incomplete")
        return
    need(alive("control") and (run / "ready.json").exists(), "controller not ready")

    def call(verb, payload=None):
        # NFSv3 may cache the .tmp entry if rename lands in the same metadata
        # tick. Invalidate the remote relay directory, never replay a command.
        done = threading.Event()

        def heartbeat():
            while not done.wait(0.65):
                for rank_idx in range(8, 16):
                    folder = run / "participants" / f"requests-{rank_idx:02d}"
                    nfs.refresh(folder)
                    if any(folder.iterdir()):
                        os.utime(folder, None)

        worker = threading.Thread(target=heartbeat, daemon=True)
        worker.start()
        try:
            return wire.request(run / "commands", verb, payload or {}, timeout=520)
        finally:
            done.set()
            worker.join(timeout=1)

    if cmd in ("swap-hsaco", "rollback-hsaco", "hsaco-status"):
        need(case.get("hot") == "1", "opt-in required before cold start")
        need(
            len(extra) == (0 if cmd == "hsaco-status" else 1),
            "expected HSACO SHA256 or rollback ID",
        )
        if cmd == "swap-hsaco":
            from hsaco.bundle import read

            read(extra[0])
            res = call(cmd, dict(sha256=extra[0]))
        elif cmd == "rollback-hsaco":
            res = call(cmd, dict(id=extra[0]))
        else:
            res = call(cmd)
    elif cmd == "install":
        top = call("source")
        need(top["ok"], top)
        if extra == ["demo"]:
            src = edit(top["source"])
        else:
            need(
                len(extra) == 2 and top["sha256"] == extra[1],
                "install requires shared .py path and current source hash",
            )
            src = Path(extra[0]).read_text()
        res = call(cmd, dict(source=src, base=top["sha256"]))
    elif cmd == "source":
        res = call(cmd)
        need(res["ok"], res)
        path = run / ("snapshot-" + res["sha256"] + ".py")
        path.write_text(res.pop("source"))
        res["path"] = str(path)
    elif cmd == "check":
        res = call(
            cmd,
            dict(
                input=int(extra[0])
                if extra
                else (131072 if case["prefill"] == "fake" else 128),
                out=int(extra[1]) if len(extra) > 1 else 12,
            ),
        )
    elif cmd == "uninstall":
        res = call(cmd, dict(id=extra[0]))
    else:
        need(cmd in ("status", "reset"), cmd)
        res = call(cmd)
    print(json.dumps(res, ensure_ascii=False))
    if not res.get("ok") or res.get("dirty"):
        sys.exit(1)


if __name__ == "__main__":
    main()
