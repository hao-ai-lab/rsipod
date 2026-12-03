"""Engine-agnostic Tier A pieces (`rsipod.graph_kernels`), on CPU with fakes.

Golden cases: (1) `enable_keep_graph` makes a CUDAGraph-shaped class keep its template and
instantiate at capture end, and `disable_keep_graph` restores the class exactly; (2) the ABI
check refuses a recompiled kernel whose signature or shared-memory tier changed, which would
launch with the wrong arguments or carve-out if its pointer were swapped into a graph node.
Does not prove a real driver patch; the vLLM suite and the GPU receipts cover that.
"""
import types
import unittest

from rsipod import graph_kernels as GK


class FakeGraph:
    def __new__(cls, *args, keep_graph=False, **kwargs):
        obj = object.__new__(cls)
        obj.keep = keep_graph
        obj.instantiated = False
        return obj

    def raw_cuda_graph(self): return 7 if self.keep else 0
    def raw_cuda_graph_exec(self): return 9 if self.instantiated else 0
    def instantiate(self): self.instantiated = True
    def capture_end(self): return "ended"


def kernel(sig, shared):
    meta = types.SimpleNamespace(shared=shared, warp_size=32, num_warps=4, global_scratch_size=0)
    return types.SimpleNamespace(function=1, src=types.SimpleNamespace(signature=sig, constants={}, attrs={}), metadata=meta)


class GraphKernels(unittest.TestCase):
    def test_keep_graph_patches_and_restores_the_class(self):
        orig_new = FakeGraph.__new__
        self.assertTrue(GK.enable_keep_graph(FakeGraph))
        try:
            g = FakeGraph()
            self.assertTrue(g.keep)
            self.assertEqual(g.capture_end(), "ended")
            self.assertTrue(g.instantiated)            # template kept, exec built at capture end
            self.assertFalse(FakeGraph(keep_graph=False).keep)   # explicit choice wins
        finally:
            self.assertTrue(GK.disable_keep_graph())
        self.assertIs(FakeGraph.__new__, orig_new)
        self.assertFalse(FakeGraph().keep)

    def test_abi_check_refuses_signature_and_shared_tier_changes(self):
        old = kernel({"x": "*fp32"}, 1024)
        self.assertEqual(GK.check_abi_compatible(old, kernel({"x": "*fp32"}, 2048)), (True, None))
        self.assertEqual(GK.check_abi_compatible(old, kernel({"x": "*fp16"}, 1024)), (False, "signature_mismatch"))
        ok, reason = GK.check_abi_compatible(old, kernel({"x": "*fp32"}, 300 * 1024))
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("shared_mem_tier_changed"))


if __name__ == "__main__":
    unittest.main()
