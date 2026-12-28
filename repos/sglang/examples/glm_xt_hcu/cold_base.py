"""Pinned MORI cold base selection. No shared-checkout writes or HIP loads."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from hsaco import bundle

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "bases"
GX = bundle.GX
# These device programs are not cross-compatible; do not mix by filename.
LEGACY_V2 = "ddaed11f8bdf7838fe35a49f66219b06c858ef35a3fcaa80c040e4a9ceca327d"
MIXED_21 = "825dc3df9dab7999cd30fbd376b005781dc3c09389ba74c64a808093cc9949d8"
KNOWN_MIXED = {LEGACY_V2, MIXED_21}
EXPORTS = {
    "glmxt_create_v1",
    "glmxt_run_v1",
    "glmxt_destroy_v1",
    "glmxt_shmem_init_lane_v1",
    "glmxt_shmem_uid_size_v1",
    "glmxt_shmem_get_uid_v1",
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def canonical(o):
    return json.dumps(o, sort_keys=True, indent=2) + "\n"


def allowed(text):
    return sorted({bundle.key(s) for s in text.split(",") if s})


def check_swap(base, new, reviewed):
    """Reject old mixed-family jumps even when the device contract hashes coincide."""
    bundle.key(new)
    if new == base:
        return
    need(
        base not in KNOWN_MIXED and new not in KNOWN_MIXED,
        "mixed-v2 or unversioned v2 transition refused",
    )
    if base and reviewed:
        need(new in reviewed, "candidate not reviewed for this cold base")


def describe(lib, expected):
    need(file_sha(lib) == bundle.key(expected), "MORI .so digest mismatch")
    dyn = subprocess.check_output(["readelf", "--dyn-syms", "-W", str(lib)], text=True)
    symbols = {
        p[-1]
        for line in dyn.splitlines()
        if len(p := line.split()) >= 8
        and p[3] == "FUNC"
        and p[4] == "GLOBAL"
        and p[6] != "UND"
    }
    need(EXPORTS <= symbols, f"missing ABI exports {EXPORTS - symbols}")
    need(
        "libmori_shmem.so"
        in subprocess.check_output(["readelf", "-dW", str(lib)], text=True),
        "MORI linkage missing",
    )
    # Load the pure CPU extractor by absolute path. No import of the .so.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_rsi_extract", GX / "resource_report.py"
    )
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    with tempfile.TemporaryDirectory() as d:
        parts = rr.extract_amdgpu_elfs(lib, Path(d))
        need(
            len(parts) == 1 and parts[0][0].endswith("--gfx938"),
            "expected one gfx938 object",
        )
        device = parts[0][1].read_bytes()
    m = bundle.manifest(device)
    hsaco = m.pop("sha256")
    m.update(so=lib.name, artifact=lib.name, so_sha256=expected, hsaco_sha256=hsaco)
    from audit_mono_prof import manifest_contract

    for plan in ("decode", "round3", "split4"):
        need(manifest_contract(m, plan)[0] == expected, "invalid audit SHA")
    # Static bound only. The native create() remains responsible for runtime occupancy.
    report = dict(
        arch="gfx938",
        so_sha256=expected,
        hsaco_sha256=hsaco,
        all_c_abi_exported=True,
        core_kernels_present=True,
        core_kernels_fit_1cta_per_cu=True,
        verification="ELF static resource bounds only",
        resources=m["resources"],
    )
    return m, report


def verify(expected):
    dest = STORE / bundle.key(expected)
    lib = dest / "libglmxt_mono_mori.so"
    m, r = describe(lib, expected)
    mp = dest / "glmxt_build_manifest.json"
    rp = dest / "glmxt_resource_report.json"
    need(
        mp.read_text() == canonical(m) and rp.read_text() == canonical(r),
        "stale base manifest or resource report",
    )
    return dict(
        binary=str(lib),
        sha256=expected,
        hsaco_sha256=m["hsaco_sha256"],
        manifest=str(mp),
        manifest_sha=file_sha(mp),
        resource_sha=file_sha(rp),
    )


def select(env):
    src = env.get("RSI_BASE_SO", "")
    sha = env.get("RSI_BASE_SHA256", "")
    if not src:
        need(
            not sha and not env.get("RSI_HSACO_ALLOW"),
            "supply both RSI_BASE_SO and RSI_BASE_SHA256",
        )
        return None
    bundle.key(sha)
    src = Path(src)
    need(
        src.is_absolute() and src.is_file() and src.name.endswith(".so"),
        "absolute .so path required",
    )
    data = src.read_bytes()
    need(bundle.digest(data) == sha, "source SHA256 mismatch")
    dest = STORE / sha
    if not dest.exists():
        STORE.mkdir(exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(dir=STORE) as tmp:
            t = Path(tmp)
            lib = t / "libglmxt_mono_mori.so"
            lib.write_bytes(data)
            m, r = describe(lib, sha)
            (t / "glmxt_build_manifest.json").write_text(canonical(m))
            (t / "glmxt_resource_report.json").write_text(canonical(r))
            for p in t.iterdir():
                p.chmod(0o500 if p == lib else 0o400)
            try:
                os.rename(t, dest)
            except OSError:
                if not dest.is_dir():
                    raise
    meta = verify(sha)
    meta.update(source=str(src), reviewed=allowed(env.get("RSI_HSACO_ALLOW", "")))
    for candidate in meta["reviewed"]:
        check_swap(meta["hsaco_sha256"], candidate, meta["reviewed"])
    env.update(
        SGLANG_GLMXT_LIB=meta["binary"],
        SGLANG_GLMXT_PROVIDER=__name__,
        RSI_BASE_DEVICE=meta["hsaco_sha256"],
        RSI_BASE_SHA256=sha,
        RSI_HSACO_ALLOW=",".join(meta["reviewed"]),
    )
    return meta


def create_owner(worker, plan):
    from sgl_amd_mono.hcu.glm_xt import native

    need(
        os.getenv("SGLANG_GLMXT_DISABLE_COMM") != "1"
        and os.getenv("SGLANG_GLMXT_SHMEM") == "mori",
        "strict MORI required",
    )
    need(
        plan.launches == 3
        and plan.width == 6
        and (plan.tp, plan.dp, plan.ep) == (16, 1, 16),
        "unsupported plan",
    )
    meta = verify(os.environ["RSI_BASE_SHA256"])
    need(
        os.environ.get("SGLANG_GLMXT_LIB") == meta["binary"]
        and meta["hsaco_sha256"] == os.environ.get("RSI_BASE_DEVICE"),
        "unapproved binary",
    )
    owner = native.create_owner(worker, plan)
    need(
        owner.library == meta["binary"] and owner.build_id == meta["sha256"],
        "wrong initial owner",
    )
    return owner


def inventory(meta):
    import m2_node as m2

    model_dir = Path(os.environ.get("MODEL_PATH", "."))
    mono_root = Path(os.environ.get("MONO_ROOT", str(ROOT.parent)))

    def rev(p):
        return subprocess.check_output(
            ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
        ).strip()

    files = [
        GX / "native.py",
        GX / "runner.py",
        mono_root / "start_mono.sh",
        mono_root / "audit_mono_prof.py",
        ROOT / "cold_base.py",
        m2.SRT / "python/sglang/srt/speculative/eagle_round_graph.py",
        model_dir / "config.json",
    ]
    need(
        (model_dir / "model.safetensors.index.json").is_file(),
        "missing weights index",
    )
    data = dict(
        **meta,
        mono=rev(GX),
        sglang=rev(m2.SRT),
        files={str(p): file_sha(p) for p in files},
    )
    return bundle.digest(canonical(data).encode()), data
