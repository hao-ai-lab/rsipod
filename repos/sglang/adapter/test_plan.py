"""What `SglangLab._build_plan` asks the ranks to recapture.

Golden case: `rsipod install --r1-sizes 1,2,4,8` sends `{"rebuild": ["R1"], "r1": {"sizes": [1, 2, 4, 8]}}`.
Before the fix the SGLang lab read only a top-level `sizes`, so the plan carried no recapture
spec and every rank recaptured every batch size (seconds instead of under one). Runs on CPU:
the plan is built from the patch alone, no engine.
"""
import unittest

from adapter.lab import SglangLab

MOD = "sglang.srt.layers.layernorm"
LIVE = {MOD: "def f():\n    return 1\n"}
EDIT = {MOD: "def f():\n    return 2\n"}


def plan_for(patch):
    lab = SglangLab.__new__(SglangLab)   # no engine: _build_plan reads only the patch and live text
    plan, findings = lab._build_plan(patch, LIVE)
    assert findings == []
    return plan


class RecaptureSpec(unittest.TestCase):
    def test_cli_r1_sizes_reach_the_plan(self):
        plan = plan_for({"files": EDIT, "rebuild": ["R1"], "r1": {"sizes": [1, 2, 4, 8]}})
        self.assertEqual(plan["recapture"], {"sizes": [1, 2, 4, 8]})
        self.assertEqual(plan["rebuild"], ["R1"])

    def test_recapture_key_and_top_level_sizes_still_work(self):
        self.assertEqual(plan_for({"files": EDIT, "recapture": {"sizes": [2]}})["recapture"], {"sizes": [2]})
        self.assertEqual(plan_for({"files": EDIT, "sizes": [4]})["recapture"], {"sizes": [4]})

    def test_no_sizes_means_every_size(self):
        plan = plan_for({"files": EDIT, "rebuild": ["R1"]})
        self.assertNotIn("recapture", plan)
        self.assertIn("R1 recapture", plan["recipes"])


class GraphModules(unittest.TestCase):
    def test_kernel_ops_moved_to_sglang_kernels_still_recapture(self):
        """The nightly keeps Triton kernels in `sglang.kernels.ops.*` (for example the gated
        RMSNorm of Qwen3.5's linear attention). An edit there must rebuild graphs too."""
        mod = "sglang.kernels.ops.attention.fla.layernorm_gated"
        plan, _ = SglangLab.__new__(SglangLab)._build_plan({"files": {mod: EDIT[MOD]}}, {mod: LIVE[MOD]})
        self.assertEqual(plan["rebuild"], ["recapture"])
        plan, _ = SglangLab.__new__(SglangLab)._build_plan({"files": {"sglang.srt.layers.sampler": EDIT[MOD]}},
                                                          {"sglang.srt.layers.sampler": LIVE[MOD]})
        self.assertEqual(plan["rebuild"], [])


if __name__ == "__main__":
    unittest.main()
