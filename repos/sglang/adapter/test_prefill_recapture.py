"""Prefill CUDA graphs are recaptured with the decode graphs.

SGLang nightly captures prefill graphs (backend `breakable`, keyed by token count) besides the
decode graphs. Golden case: an edit of a layer that runs inside both. Before this change R1
recaptured only the decode graphs, so prefill kept replaying the old layer: the output differed
from a fresh engine with the edit. Runs on CPU with the toy engine, whose prefill graph runner
has the upstream attribute names (`capture_num_tokens`, `max_num_tokens`, `backend._graphs`).
What it does not prove: that the real breakable backend recaptures cleanly; that is the GPU run.
"""
import unittest

from adapter.fixture.harness import edit_once
from adapter.toy_lab import LAYERNORM, ToySglangLab

ONE = {"input_ids": [[5, 9, 2, 7, 1]], "max_new_tokens": 4, "temperature": 0.0}   # 5 prefill tokens -> bucket 8


class PrefillRecapture(unittest.TestCase):
    def setUp(self):
        self.lab = ToySglangLab(tp_size=2, cuda_graph_backend_prefill="breakable")
        src = self.lab._base(LAYERNORM)
        self.edit = edit_once(src, "(h * 7 + 1) % MODULUS", "(h * 11 + 1) % MODULUS")
        self.fresh = self.lab.fresh_check({"files": {LAYERNORM: self.edit}}, ONE)["output"]

    def tearDown(self):
        self.lab.close()

    def graphs(self):
        return [self.lab.rank_call(r, "graphs") for r in range(self.lab.ranks)]

    def test_default_install_recaptures_prefill_and_matches_fresh(self):
        base = self.lab.check(ONE)["output"]
        self.assertNotEqual(base, self.fresh)
        res = self.lab.install({"files": {LAYERNORM: self.edit}})
        self.assertTrue(res["ok"], res)
        self.assertEqual(self.lab.check(ONE)["output"], self.fresh)
        self.assertTrue(self.lab.uninstall()["ok"])
        self.assertEqual(self.lab.check(ONE)["output"], base)
        for g in self.graphs():
            self.assertEqual(g["prefill_num_tokens"], [4, 8, 16, 32])

    def test_prefill_sizes_and_modes_leave_the_rest_eager(self):
        res = self.lab.install({"files": {LAYERNORM: self.edit}, "r1": {"sizes": [4], "prefill_sizes": [16]}})
        self.assertTrue(res["ok"], res)
        for g in self.graphs():
            self.assertEqual((g["capture_bs"], g["prefill_num_tokens"], g["prefill_graphs"]), ([4], [16], 1))
        self.assertEqual(self.lab.check(ONE)["output"], self.fresh)     # 5 tokens pad to 16: new graph
        ext = self.lab.recapture_extend(res["id"], prefill_sizes=[4, 8])
        self.assertTrue(ext["ok"], ext)
        for g in self.graphs():
            self.assertEqual((g["capture_bs"], g["prefill_num_tokens"]), ([4], [4, 8, 16]))
        self.assertEqual(self.lab.check(ONE)["output"], self.fresh)
        self.assertTrue(self.lab.uninstall()["ok"])

        res = self.lab.install({"files": {LAYERNORM: self.edit}, "r1": {"modes": []}})
        self.assertTrue(res["ok"], res)
        for g in self.graphs():
            self.assertEqual((g["graphs"], g["prefill_graphs"]), (0, 0))   # nothing captured, all eager
        self.assertEqual(self.lab.check(ONE)["output"], self.fresh)
        self.assertTrue(self.lab.uninstall()["ok"])

        res = self.lab.install({"files": {LAYERNORM: self.edit}, "r1": {"modes": ["decode"]}})
        self.assertTrue(res["ok"], res)
        for g in self.graphs():
            self.assertEqual((g["prefill_num_tokens"], g["prefill_graphs"]), ([], 0))
        self.assertEqual(self.lab.check(ONE)["output"], self.fresh)     # prefill eager on new code
        self.assertTrue(self.lab.uninstall()["ok"])
        for g in self.graphs():
            self.assertEqual(g["prefill_num_tokens"], [4, 8, 16, 32])


if __name__ == "__main__":
    unittest.main()
