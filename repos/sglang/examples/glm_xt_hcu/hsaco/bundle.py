"""CPU-only gfx938 MORI ELF gate. Manifest uses the existing native Prof schema."""

import hashlib
import json
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "artifacts"
GX = Path(os.environ.get("GLMXT_SRC_DIR", "."))
LOADER = HERE / "libglmxt_candidate_v1.so"
SYMBOL = "_ZN4mori5shmem15globalGpuStatesE"
NAMES = (
    "glmxt_mono_draft",
    "glmxt_mono_verify",
    "glmxt_mono_extend",
    "glmxt_mono_verify_lo",
    "glmxt_mono_verify_hi",
    "glmxt_mono_decode",
)


def require(value, why):
    if not value:
        raise ValueError(why)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def key(k):
    require(isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k), "expected SHA256")
    return k


def inspect_blob(data):
    require(
        data[:6] == b"\x7fELF\x02\x01"
        and struct.unpack_from("<HH", data, 16) == (3, 224),
        "expected ELF64-LE AMDGPU ET_DYN",
    )
    require(struct.unpack_from("<I", data, 48)[0] & 255 == 0x84, "wrong gfx938 flags")
    sh = struct.unpack_from("<Q", data, 40)[0]
    step, count = struct.unpack_from("<HH", data, 58)
    require(
        step == 64 and count and sh + step * count <= len(data), "bad section table"
    )

    def section(i):
        require(0 <= i < count, "section index")
        _, kind, _, _, off, n, link, _, _, ent = struct.unpack_from(
            "<IIQQQQIIQQ", data, sh + i * step
        )
        require(kind == 8 or off + n <= len(data), "truncated ELF")
        return kind, data[off : off + n], link, ent

    records = {}
    symbols = {}
    tables = 0
    for index in range(count):
        kind, part, link, ent = section(index)
        if kind == 11:
            tables += 1
            strings = section(link)[1]
            require(ent == 24 and len(part) % 24 == 0, "bad dynsym")
            for offset, info, _, idx, addr, sz in struct.iter_unpack("<IBBHQQ", part):
                if not idx or not addr or not sz:
                    continue
                name = strings[offset : strings.index(0, offset)].decode()
                if name.startswith("glmxt_mono_") or name == SYMBOL:
                    require(
                        name not in symbols and info >> 4 in (1, 2),
                        "duplicate/local symbol",
                    )
                    symbols[name] = (info & 15, sz)
        if kind != 7:
            continue
        import msgpack

        pos = 0
        while pos < len(part):
            n, z, t = struct.unpack_from("<III", part, pos)
            pos += 12
            owner = part[pos : pos + n].rstrip(b"\0")
            pos += (n + 3) & ~3
            raw = part[pos : pos + z]
            pos += (z + 3) & ~3
            if owner != b"AMDGPU" or t != 32:
                continue
            doc = msgpack.unpackb(raw, raw=False)
            require(
                doc["amdhsa.target"] == "amdgcn-amd-amdhsa--gfx938",
                "wrong AMDGPU target",
            )
            for rec in doc["amdhsa.kernels"]:
                name = rec[".name"]
                if name.startswith(
                    "_ZN4mori5shmem12_GLOBAL__N_131_shmem_barrier_all_block_kernelEv"
                ):
                    continue
                require(
                    name in NAMES and name not in records,
                    "unexpected or duplicate kernel " + name,
                )
                args = [
                    a
                    for a in rec[".args"]
                    if not a[".value_kind"].startswith("hidden_")
                ]
                require(
                    [
                        (
                            a[".offset"],
                            a[".size"],
                            a[".value_kind"],
                            a[".address_space"],
                        )
                        for a in args
                    ]
                    == [(n, 8, "global_buffer", "global") for n in (0, 8, 16)],
                    "signature " + name,
                )
                require(
                    rec[".symbol"] == name + ".kd"
                    and rec[".kernarg_segment_size"] == 280
                    and rec[".wavefront_size"] == 64
                    and rec[".max_flat_workgroup_size"] == 256,
                    "kernel ABI " + name,
                )
                regs, lds = rec[".vgpr_count"], rec[".group_segment_fixed_size"]
                require(0 < regs <= 256 and 0 <= lds <= 65536, "resource bounds")
                records[name] = dict(
                    vgpr=regs, lds=lds, private=rec[".private_segment_fixed_size"]
                )
    require(
        tables == 1 and symbols.get(SYMBOL) == (1, 200),
        "missing/invalid MORI state symbol",
    )
    require(
        set(records) == set(NAMES)
        and set(symbols) == set(NAMES) | {n + ".kd" for n in NAMES} | {SYMBOL},
        "symbol inventory",
    )
    for name in NAMES:
        require(
            symbols[name][0] == 2 and symbols[name + ".kd"] == (1, 64),
            "function/descriptor " + name,
        )
    return records


def contract(gx=GX):
    return {
        name: digest((gx / "csrc" / name).read_bytes())
        for name in (
            "glmxt_mono_abi_v1.h",
            "glmxt_layout_v1.h",
            "glmxt_internal_v1.h",
            "glmxt_hashes_v1.h",
        )
    }


def manifest(blob, gx=GX):
    # Keep host ABI/arena sources fixed; candidate author also attests to protocol compatibility.
    require(contract(gx) == contract(GX), "candidate ABI/arena changed")
    base = json.loads((GX / "build/glmxt_build_manifest.json").read_text())
    m = {
        k: base[k]
        for k in ("format", "profiles", "counts_expected", "kernel_symbols", "arch")
    }
    m.update(
        sha256=digest(blob),
        backend="mori",
        artifact="kernel.hsaco",
        contract=contract(gx),
        abi="0x1eb1967fefda2700",
        resources=inspect_blob(blob),
        state_bytes=200,
        grid=64,
        block=256,
    )
    from audit_mono_prof import manifest_contract

    for profile in ("round3", "split4", "decode"):
        manifest_contract(m, profile)
    return m


def read(k):
    folder = ROOT / key(k)
    raw = (folder / "manifest.json").read_bytes()
    blob = (folder / "kernel.hsaco").read_bytes()
    require(digest(blob) == k, "HSACO digest mismatch")
    require(json.loads(raw) == manifest(blob), "invalid manifest")
    return blob, digest(raw)


def publish(src, gx):
    if src.suffix == ".so":
        sys.path.insert(0, str(GX))
        from resource_report import extract_amdgpu_elfs

        with tempfile.TemporaryDirectory() as tmp:
            objs = extract_amdgpu_elfs(src, Path(tmp))
            require(
                len(objs) == 1 and objs[0][0].endswith("--gfx938"),
                "expected one gfx938 code object",
            )
            data = objs[0][1].read_bytes()
    else:
        data = src.read_bytes()
    m = manifest(data, gx)
    ROOT.mkdir(exist_ok=True, mode=0o700)
    dst = ROOT / m["sha256"]
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            t = Path(tmp)
            (t / "kernel.hsaco").write_bytes(data)
            (t / "manifest.json").write_text(
                json.dumps(m, sort_keys=True, indent=2) + "\n"
            )
            for f in t.iterdir():
                f.chmod(0o400)
            os.rename(t, dst)
    read(dst.name)
    return dst.name


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: python -m hsaco.bundle LIB_OR_HSACO GLMXT_BUILD_SOURCE_DIR"
        )
    print(publish(Path(sys.argv[1]), Path(sys.argv[2])))
