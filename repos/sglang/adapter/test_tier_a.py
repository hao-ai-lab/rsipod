"""Tier A on SGLang graphs, with a fake CUDA driver (CPU).

Golden cases, shaped like the nightly runners: a decode `torch.cuda.CUDAGraph` per batch size
and a prefill `BreakableCUDAGraph` whose `_segments` are CUDAGraphs.
1. A Triton-only commit: every node running the old `CUfunction` (decode graph and prefill
   segment) is switched to the new one, in the exec and the template; other kernels are left;
   undo puts back the old function and the old Triton cache entry.
2. A recompiled kernel with another signature: no node and no cache entry changes, and the
   reason (`abi_mismatch: signature_mismatch`) is returned so R1 recapture runs instead.
3. Graphs Tier A cannot patch safely fall back: dedup-shared execs, and graphs captured before
   keep_graph was on (no template).
Does not prove the real driver calls; the GPU run does.
"""
import contextlib
import types
import unittest

from adapter import tier_a as TA

OLD, NEW, OTHER = 100, 200, 300


class Params:
    def __init__(self, func):
        self.func, self.extra, self.sharedMemBytes = func, 0, 0
        self.blockDimX, self.blockDimY, self.blockDimZ = 128, 1, 1
        self.gridDimX, self.gridDimY, self.gridDimZ = 4, 1, 1

    def copy(self):
        p = Params(self.func); p.__dict__.update(self.__dict__); return p


class Driver:
    CUresult = types.SimpleNamespace(CUDA_SUCCESS=0)
    CUgraphNodeType = types.SimpleNamespace(CU_GRAPH_NODE_TYPE_KERNEL=1, CU_GRAPH_NODE_TYPE_GRAPH=2, CU_GRAPH_NODE_TYPE_MEMCPY=3)

    def __init__(self, graphs):            # {raw_graph: [func, ...]}
        self.template = {(g, i): Params(f) for g, fs in graphs.items() for i, f in enumerate(fs)}
        self.exec = {k: v.func for k, v in self.template.items()}
        self.nodes = {g: [(g, i) for i in range(len(fs))] for g, fs in graphs.items()}

    CUgraph = CUgraphExec = CUfunction = staticmethod(lambda h: int(h))
    def cuGraphGetNodes(self, g, n): return (0, None, len(self.nodes[g])) if n == 0 else (0, list(self.nodes[g]), n)
    def cuGraphNodeGetType(self, node): return (0, 1)
    def cuGraphKernelNodeGetParams(self, node): return (0, self.template[node].copy())
    def cuGraphExecKernelNodeSetParams(self, exe, node, p): self.exec[node] = int(p.func); return (0,)
    def cuGraphKernelNodeSetParams(self, node, p): self.template[node] = p.copy(); return (0,)


class Graph:
    def __init__(self, raw, kept=True): self.raw, self.kept = raw, kept
    def raw_cuda_graph(self): return self.raw if self.kept else 0
    def raw_cuda_graph_exec(self): return self.raw + 1000


def kernel(func, sig="*fp32"):
    meta = types.SimpleNamespace(shared=0, warp_size=32, num_warps=4, global_scratch_size=0)
    return types.SimpleNamespace(function=func, src=types.SimpleNamespace(signature={"x": sig}, constants={}, attrs={}), metadata=meta)


class Journal:
    def __init__(self): self.calls = []
    def record_call(self, fn, label): self.calls.append(fn)


class Witness:
    def __init__(self): self.hits = []
    @contextlib.contextmanager
    def capture(self): yield
    def hit(self, key): self.hits.append(key)


def setup(decode_graph=None, segments=None):
    decode = types.SimpleNamespace(capture_bs=[1], backend=types.SimpleNamespace(_graphs={1: decode_graph or Graph(1)}))
    prefill = types.SimpleNamespace(capture_num_tokens=[8], backend=types.SimpleNamespace(
        _graphs={8: types.SimpleNamespace(_segments=segments if segments is not None else [Graph(2), Graph(3)])}))
    old = kernel(OLD)
    jit = types.SimpleNamespace(device_caches={0: ({"ck": old}, {})})
    ta = TA.TierA()
    ta.snapshots["t1"] = {"eligible": True, "affected_kernel_names": ["k"], "entries_by_func": {OLD: {
        "jit_fn": jit, "kernel_label": "k", "device_id": 0, "cache_key": "ck", "old_kernel": old,
        "old_func_int": OLD, "cache_tuple": (), "witness_pairs": [("w", "w:launch")]}}}
    return ta, {"decode": decode, "prefill": prefill}, jit, old


class TierATests(unittest.TestCase):
    def test_swaps_every_matching_node_and_undo_restores(self):
        ta, runners, jit, old = setup()
        drv = Driver({1: [OLD, OTHER], 2: [OLD], 3: [OTHER]})
        new = kernel(NEW)
        journal, witness = Journal(), Witness()
        res = ta.try_swap(runners, "t1", journal, witness, driver=drv, compiler=lambda rec: new, sync=lambda: None)
        self.assertTrue(res["applied"], res)
        self.assertEqual((res["report"]["patched_nodes"], res["report"]["patched_graphs"]), (2, 2))
        self.assertEqual(drv.exec, {(1, 0): NEW, (1, 1): OTHER, (2, 0): NEW, (3, 0): OTHER})
        self.assertEqual([drv.template[k].func for k in sorted(drv.template)], [NEW, OTHER, NEW, OTHER])
        self.assertIs(jit.device_caches[0][0]["ck"], new)
        self.assertEqual(witness.hits, ["w", "w:launch", "w", "w:launch"])
        journal.calls[-1]()                                   # undo
        self.assertEqual(drv.exec, {(1, 0): OLD, (1, 1): OTHER, (2, 0): OLD, (3, 0): OTHER})
        self.assertEqual(drv.template[(2, 0)].func, OLD)
        self.assertIs(jit.device_caches[0][0]["ck"], old)

    def test_abi_change_falls_back_and_changes_nothing(self):
        ta, runners, jit, old = setup()
        drv = Driver({1: [OLD], 2: [OLD], 3: [OTHER]})
        res = ta.try_swap(runners, "t1", Journal(), Witness(), driver=drv, compiler=lambda rec: kernel(NEW, "*fp16"), sync=lambda: None)
        self.assertEqual((res["applied"], res["fallback_reason"]), (False, "abi_mismatch: signature_mismatch"))
        self.assertEqual(set(drv.exec.values()), {OLD, OTHER})
        self.assertIs(jit.device_caches[0][0]["ck"], old)

    def test_unpatchable_graphs_fall_back(self):
        dedup_seg = types.SimpleNamespace(registry=object(), raw_graph=5)
        ta, runners, _, _ = setup(segments=[dedup_seg])
        res = ta.try_swap(runners, "t1", Journal(), Witness(), driver=Driver({1: [OLD]}), compiler=lambda r: kernel(NEW), sync=lambda: None)
        self.assertEqual(res["fallback_reason"], "dedup_graph_unsupported")
        ta, runners, _, _ = setup(decode_graph=Graph(1, kept=False))
        res = ta.try_swap(runners, "t1", Journal(), Witness(), driver=Driver({1: [OLD]}), compiler=lambda r: kernel(NEW), sync=lambda: None)
        self.assertEqual(res["fallback_reason"], "keep_graph_unavailable")
        self.assertEqual(TA.TierA().try_swap(runners, "t9", Journal(), Witness())["fallback_reason"], "no_triton_snapshot")


class ReceiptKeepsTier(unittest.TestCase):
    """Golden case: a Tier A swap commits on rank 0 and its rebuild receipt names the tier.
    Before the fix the SGLang coordinators kept only the core default keys, so the receipt read
    `{"ok": true, "captured": [], "eager": []}`: a pointer swap looked like a recapture of nothing
    (seen on the 1x B200 run). Builds the real standby-shadow coordinator over a fake rank."""
    def test_rebuild_receipt_names_tier_a(self):
        from kernel import findings as F
        from adapter import shadow
        rank0 = {"ok": True, "rank": 0, "tier": "A", "patched_nodes": 101, "patched_graphs": 101,
                 "compiled_specializations": 1, "compile_ms": 400.0, "patch_ms": 30.0, "captured": [], "eager": []}
        lab = types.SimpleNamespace(ranks=1, at_gap=lambda fn: fn(), name="sglang", rpc_timeout=None,
                                    rank_call=lambda r, m, p: F.ok(staged={}) if m == "prepare" else F.ok(),
                                    _rebuild_all_ranks=lambda txn, spec: {"ok": True, "ranks": [rank0]})
        co = shadow._rebuild_coordinator(lab)
        res = co.run({"id": "t1", "rebuild": ["recapture"], "modules": {}})
        self.assertEqual(res["outcome"], "committed")
        got = res["receipt"]["rebuild"]["ranks"]["0"]
        self.assertEqual((got["tier"], got["patched_nodes"], got["compiled_specializations"]), ("A", 101, 1))


if __name__ == "__main__":
    unittest.main()
