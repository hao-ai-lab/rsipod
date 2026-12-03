"""Tier A on SGLang: patch the Triton kernel nodes of captured graphs in place, no recapture.

A Triton-only commit (`rsipod.graph_kernels.snapshot_triton_commit` says eligible) first tries
this; any mismatch falls back to R1 recapture (`recapture.py`), with nothing changed.

Graphs scanned, on one scheduler rank:
- decode, `FullCudaGraphBackend._graphs`: one `torch.cuda.CUDAGraph` per batch size;
- prefill, `BreakableCudaGraphBackend._graphs`: a `BreakableCUDAGraph` per token count whose
  `_segments` are `torch.cuda.CUDAGraph`s split at eager breaks.
A graph built by the dedup registry (`SGLANG_ENABLE_CUDA_GRAPH_DEDUP=1`, off by default) shares
one exec across shapes; that is not supported and falls back (`dedup_graph_unsupported`).
`keep_graph` must be on before the first capture (`arm()` in the scheduler process), or the
templates are gone and the swap falls back (`keep_graph_unavailable`).

Witness: replaying a patched graph runs no Python, so a target reached only through graphs
reads `capture > 0, live == 0` (`proven: False`) until a live eager call runs it.
"""
import time

from rsipod import graph_kernels as GK
from rsipod.lab import RecaptureCoordinator

# Per-rank keys kept in `receipt["rebuild"]["ranks"]`: which tier ran, what it patched, and why
# it fell back. Without them a receipt cannot tell a pointer swap from a recapture.
RANK_FIELDS = RecaptureCoordinator.DEFAULT_RANK_FIELDS + (
    "tier", "patched_nodes", "patched_graphs", "compiled_specializations", "compile_ms", "patch_ms",
    "tier_a_fallback", "prefill_captured", "prefill_eager")


def arm():
    """Keep CUDA graph templates from the first capture on (scheduler process, before Scheduler)."""
    return GK.arm_keep_graph_on_import()


def _graphs_of(entry):
    """torch CUDAGraphs inside one graph-dict value, or a fallback reason."""
    if GK._is_cuda_graph(entry): return [entry], None
    segments = getattr(entry, "_segments", None)
    if segments is None: return None, f"unsupported_graph_type:{type(entry).__name__}"
    out = []
    for seg in segments:
        if GK._is_cuda_graph(seg): out.append(seg)
        elif hasattr(seg, "registry") and hasattr(seg, "raw_graph"): return None, "dedup_graph_unsupported"
        else: return None, f"unsupported_segment_type:{type(seg).__name__}"
    return out, None


def _graph_infos(runners):
    infos, seen = [], set()
    for runner in runners.values():
        if runner is None: continue
        gmap = runner.graphs if hasattr(runner, "graphs") else getattr(getattr(runner, "backend", None), "_graphs", None)
        for entry in (gmap or {}).values():
            graphs, err = _graphs_of(entry)
            if err: return None, err
            for g in graphs:
                raw, exe = GK._safe_handle(g, "raw_cuda_graph"), GK._safe_handle(g, "raw_cuda_graph_exec")
                if raw == 0 or exe == 0: return None, "keep_graph_unavailable"
                if (raw, exe) not in seen:
                    seen.add((raw, exe)); infos.append({"raw_graph_handle": raw, "raw_exec_handle": exe})
    return (infos, None) if infos else (None, "no_captured_graphs")


def _sync():
    import sys
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized(): torch.cuda.synchronize()


class TierA:
    """Per-rank state: the Triton snapshot taken at each commit, used by the recapture after it."""
    def __init__(self):
        self.snapshots = {}

    def snapshot(self, participant, txn):
        """Before `commit`: read the loaded specializations `JIT.apply` is about to clear."""
        staged = getattr(participant, "_staged", {}).get(txn)
        if staged is None: return
        try:
            self.snapshots[txn] = GK.snapshot_triton_commit(staged[0], staged[1])
        except Exception as exc:
            self.snapshots[txn] = {"eligible": False, "reason": f"snapshot_failed:{type(exc).__name__}"}

    def forget(self, txn):
        self.snapshots.pop(txn, None)

    def try_swap(self, runners, txn, journal, witness, *, driver=None, compiler=None, sync=_sync):
        """Patch every matching node in place. Returns {"applied": True, "report"} or
        {"applied": False, "fallback_reason"}; on fallback nothing is left changed."""
        t0 = time.perf_counter()
        snap = self.snapshots.pop(txn, None)
        if not snap: return GK._fail("no_triton_snapshot")
        if not snap.get("eligible"): return GK._fail(snap.get("reason") or "ineligible_snapshot")
        entries = snap.get("entries_by_func") or {}
        if not entries: return GK._fail("no_loaded_triton_kernels")
        if driver is None:
            try:
                from cuda.bindings import driver
            except ImportError:
                return GK._fail("cuda_driver_unavailable")
        infos, err = _graph_infos(runners)
        if err: return GK._fail(err)
        matched, err = GK._scan_matching_nodes(driver, infos, entries, set(snap.get("affected_kernel_names") or ()))
        if err: return GK._fail(err)
        olds = list(dict.fromkeys(m["old_func_int"] for m in matched))
        compiled, saved = {}, []
        t_compile = time.perf_counter()
        for old in olds:
            record = entries[old]
            try:
                new = compiler(record) if compiler is not None else GK.recompile_specialization(record, insert_cache=False)
                saved.append(GK._insert_device_cache(record, new))
            except Exception as exc:
                GK._restore_cache_entries(saved)
                return GK._fail(f"compile_failed: {type(exc).__name__}: {exc}")
            ok, why = GK.check_abi_compatible(record["old_kernel"], new)
            if not ok:
                GK._restore_cache_entries(saved)
                return GK._fail(f"abi_mismatch: {why}")
            compiled[old] = new
        compile_ms = round((time.perf_counter() - t_compile) * 1000, 3)
        t_patch = time.perf_counter()
        sync()
        patched, err, poisoned = GK._apply_node_patches(driver, matched, compiled)
        sync()
        if err:
            GK._restore_cache_entries(saved)
            return GK._fail(err, poisoned=poisoned)
        patch_ms = round((time.perf_counter() - t_patch) * 1000, 3)
        with witness.capture():
            for m in patched:
                for key, launch_key in entries[m["old_func_int"]]["witness_pairs"]:
                    witness.hit(key); witness.hit(launch_key)
        handles = {(m["graph_info"]["raw_graph_handle"], m["graph_info"]["raw_exec_handle"]) for m in patched}
        GK.pin_graph_kernels(handles, [entries[o]["old_kernel"] for o in olds] + list(compiled.values()))

        def undo():
            sync()
            errors = []
            for m in reversed(patched):
                try: GK._restore_node_params(driver, m, strict=True)
                except Exception as exc: errors.append(str(exc))
            GK._restore_cache_entries(saved)
            sync()
            if errors: raise GK._DriverPatchError("; ".join(errors))
        journal.record_call(undo, f"Tier A pointer swap of {txn}")
        return {"applied": True, "report": {"tier": "A", "patched_nodes": len(patched), "patched_graphs": len(handles),
                                            "compiled_specializations": len(compiled), "compile_ms": compile_ms,
                                            "patch_ms": patch_ms, "seconds": round(time.perf_counter() - t0, 6)}}
