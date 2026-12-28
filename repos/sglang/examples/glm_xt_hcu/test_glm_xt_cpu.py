"""Pure-CPU stdlib unit tests for the GLM-XT HCU RSIPod adaptation."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import cold_base
import control
import launch
from hsaco import bundle, runtime, transaction


def _valid_cfg(**overrides):
    base = dict(
        nnodes=2,
        tp_size=16,
        dp_size=1,
        attn_dp_size=1,
        ep_size=16,
        pp_size=1,
        node_rank=0,
        enable_dp_attention_local_control_broadcast=False,
        tokenizer_worker_num=1,
        is_ep_scale_joiner=False,
        elastic_ep_backend=None,
        max_total_tokens=2200000,
        enable_amd_monokernel=True,
        cuda_graph_config=NS(decode=NS(backend="disabled"), prefill=NS(backend="disabled")),
        disaggregation_mode="decode",
        disaggregation_transfer_backend="fake",
    )
    base.update(overrides)
    return NS(**base)


class LaunchPlacementTests(unittest.TestCase):
    def test_accepts_dual_node_tp16_ep16_fake_and_real(self):
        env_fake = {"PREFILL": "fake", "SGLANG_GLMXT_MONO": "strict", "SGLANG_GLMXT_SHMEM": "mori"}
        with patch.dict(os.environ, env_fake, clear=False):
            self.assertEqual(list(launch.placement(_valid_cfg(node_rank=0))), list(range(8)))
            self.assertEqual(list(launch.placement(_valid_cfg(node_rank=1))), list(range(8, 16)))

        env_real = {"PREFILL": "real", "SGLANG_GLMXT_MONO": "strict", "SGLANG_GLMXT_SHMEM": "mori"}
        with patch.dict(os.environ, env_real, clear=False):
            cfg = _valid_cfg(node_rank=1, disaggregation_mode=None, disaggregation_transfer_backend=None)
            self.assertEqual(list(launch.placement(cfg)), list(range(8, 16)))

    def test_rejects_invalid_topology_graphs_or_backend(self):
        env = {"PREFILL": "fake", "SGLANG_GLMXT_MONO": "strict", "SGLANG_GLMXT_SHMEM": "mori"}
        with patch.dict(os.environ, env, clear=False):
            for bad in (
                {"tp_size": 8},
                {"dp_size": 2},
                {"attn_dp_size": 2},
                {"node_rank": 2},
                {"max_total_tokens": 1000},
                {"enable_amd_monokernel": False},
                {"cuda_graph_config": NS(decode=NS(backend="cudagraph"), prefill=NS(backend="disabled"))},
                {"disaggregation_transfer_backend": "mooncake"},
            ):
                with self.subTest(**bad), self.assertRaises(ValueError):
                    launch.placement(_valid_cfg(**bad))

        with patch.dict(os.environ, {**env, "SGLANG_GLMXT_SHMEM": "dushmem"}, clear=False):
            with self.assertRaises(ValueError):
                launch.placement(_valid_cfg())


class PatchGuardTests(unittest.TestCase):
    SAMPLE = (
        "class MonoRound:\n"
        "    def check_barrier(self, barrier):\n"
        "        if barrier is not None:\n"
        "            barrier()\n"
        "    def forbidden_helper(self):\n"
        "        return 1\n"
    )

    def test_accepts_demo_edit_and_rejects_noop_or_disallowed_changes(self):
        edited = control.edit(self.SAMPLE)
        control.validate_patch(self.SAMPLE, edited)

        with self.assertRaises(RuntimeError):
            control.validate_patch(self.SAMPLE, self.SAMPLE)

        bad_method = self.SAMPLE.replace("return 1", "return 2")
        with self.assertRaises(RuntimeError):
            control.validate_patch(self.SAMPLE, bad_method)

        bad_sig = self.SAMPLE.replace("def check_barrier(self, barrier):", "def check_barrier(self, barrier, x=0):")
        with self.assertRaises(RuntimeError):
            control.validate_patch(self.SAMPLE, bad_sig)


class ColdBasePolicyTests(unittest.TestCase):
    def test_mixed_family_veto_and_allowlist(self):
        a = "1" * 64
        b = "2" * 64
        c = "3" * 64
        cold_base.check_swap(cold_base.LEGACY_V2, cold_base.LEGACY_V2, [])
        with self.assertRaises(ValueError):
            cold_base.check_swap(cold_base.LEGACY_V2, a, [a])
        with self.assertRaises(ValueError):
            cold_base.check_swap(a, cold_base.MIXED_21, [cold_base.MIXED_21])
        cold_base.check_swap(a, b, [b])
        with self.assertRaises(ValueError):
            cold_base.check_swap(a, c, [b])
        self.assertEqual(cold_base.allowed(f"{b},{a},{b}"), [a, b])


class HsacoProtocolTests(unittest.TestCase):
    def test_disabled_by_default_and_bad_elf_rejected(self):
        with patch.dict(os.environ, {"GLMXT_RSIPOD_HSACO": "0"}, clear=False):
            self.assertFalse(runtime.enabled())
        with self.assertRaises(ValueError):
            bundle.key("not-a-sha256")
        with self.assertRaises(ValueError):
            bundle.inspect_blob(b"not an elf binary" * 8)

    def test_unanimous_16_rank_swap_compensation_and_rollback(self):
        base = "a" * 64
        cand_a = "b" * 64
        cand_b = "c" * 64
        manifest_a = "1" * 64
        manifest_b = "2" * 64

        with tempfile.TemporaryDirectory() as tmp:
            loader_file = Path(tmp) / "libglmxt_candidate_v1.so"
            loader_file.write_bytes(b"fake-loader")

            def make_handle(rank):
                owner = NS(
                    build_id=base,
                    rank=rank,
                    backend="mori",
                    _shmem_lib_ref=object(),
                    _prepare_done=True,
                    failed=False,
                    _stage_by_epoch={},
                    _shmem_info=dict(
                        sym_base=700,
                        obj_cpu=701,
                        obj_gpu=702,
                        pe=rank // 8,
                        heap_bytes=1048576,
                        backend="mori",
                    ),
                )
                handle = NS(
                    epoch=17,
                    failed=False,
                    ptr=NS(value=41),
                    native=NS(context=rank + 1, io=42, workspace=43),
                    lib=NS(run=lambda *_: base),
                    owner=owner,
                    plan=NS(digest="cpu"),
                )

                def load(plan, blob, expected):
                    def run(*_):
                        return expected

                    run.build_id = expected
                    run.occupancy = [1] * 6
                    return run

                owner.hot_load_hsaco = load
                return handle

            with (
                patch.dict(os.environ, {"GLMXT_RSIPOD_HSACO": "1"}, clear=False),
                patch.object(bundle, "LOADER", loader_file),
                patch.object(runtime, "LOADER", loader_file),
                patch.object(transaction, "LOADER", loader_file),
                patch.object(runtime, "contract", lambda: {"abi": "ok"}),
                patch.object(
                    runtime,
                    "read",
                    lambda k: (b"blob-" + k.encode(), manifest_a if k == cand_a else manifest_b),
                ),
                patch.object(
                    transaction,
                    "read",
                    lambda k: (b"blob-" + k.encode(), manifest_a if k == cand_a else manifest_b),
                ),
            ):
                states = [runtime.State(make_handle(i)) for i in range(16)]
                fail_once = {"prepare": True, "commit": True}

                class MockLab:
                    def __init__(self):
                        self.session = NS(stack=[])
                        self.rpc_timeout = 10
                        self.dirty = False
                        self.gaps = []

                    def at_gap(self, fn, reset=False):
                        self.gaps.append({"gap": "g1", "reset": reset})
                        return fn()

                    def _fanout(self, method, payload, timeout=10):
                        assert method == "hsaco_phase"
                        replies = {}
                        for rank, st in enumerate(states):
                            if rank == 9 and payload["phase"] == "prepare" and fail_once["prepare"]:
                                fail_once["prepare"] = False
                                replies[rank] = {"ok": False, "error": "prepare failure rank 9"}
                                continue
                            res = st.phase(payload)
                            if rank == 5 and payload["phase"] == "commit" and fail_once["commit"]:
                                fail_once["commit"] = False
                                replies[rank] = {"ok": False, "error": "commit failure rank 5"}
                                continue
                            replies[rank] = res
                        return replies, {}

                lab = MockLab()
                r_fail_prep = transaction.transact(lab, "swap-hsaco", {"sha256": cand_a})
                self.assertFalse(r_fail_prep["ok"])
                self.assertEqual(r_fail_prep["outcome"], "aborted")
                self.assertEqual(r_fail_prep["active"], base)
                self.assertFalse(lab.dirty)

                r_fail_commit = transaction.transact(lab, "swap-hsaco", {"sha256": cand_a})
                self.assertFalse(r_fail_commit["ok"])
                self.assertEqual(r_fail_commit["outcome"], "aborted")
                self.assertEqual(r_fail_commit["active"], base)
                self.assertFalse(lab.dirty)

                r1 = transaction.transact(lab, "swap-hsaco", {"sha256": cand_a})
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["active"], cand_a)

                r2 = transaction.transact(lab, "swap-hsaco", {"sha256": cand_b})
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["active"], cand_b)

                # Non-top rollback must fail
                with self.assertRaises(ValueError):
                    transaction.transact(lab, "rollback-hsaco", {"id": r1["id"]})

                rb2 = transaction.transact(lab, "rollback-hsaco", {"id": r2["id"]})
                self.assertTrue(rb2["ok"])
                self.assertEqual(rb2["active"], cand_a)

                rb1 = transaction.transact(lab, "rollback-hsaco", {"id": r1["id"]})
                self.assertTrue(rb1["ok"])
                self.assertEqual(rb1["active"], base)
                self.assertEqual(rb1["stack"], [])


if __name__ == "__main__":
    unittest.main()
