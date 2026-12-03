"""`reset("respawn", keep=...)` reinstalls the kept edits on the new engine.

Golden case: three stacked edits, then a respawn. Before this change the SGLang lab refused any
`keep` (`unsupported`), so a respawn always came back at base and the agent had to reinstall by
hand. Now `keep="all"` brings back the same ids in order with the same output; `keep=<id>` keeps
up to that edit; an unknown id or `kind="state"` is refused before anything restarts.
Runs the toy engine on CPU; the respawn is a real process restart of its schedulers.
"""
import unittest

from adapter.toy_lab import ToySglangLab


class KeepReplay(unittest.TestCase):
    def test_respawn_keeps_the_stack_it_is_told_to_and_drops_the_rest(self):
        lab = ToySglangLab(tp_size=2)
        try:
            base_out = lab.check()["output"]
            ids = [lab.install(p)["id"] for p in lab.patches()["chain"]]
            self.assertEqual(len(ids), 3)
            edited = lab.check()
            self.assertNotEqual(edited["output"], base_out)

            unknown = lab.reset("respawn", keep="txn-nope")
            self.assertEqual((unknown["ok"], unknown["codes"], lab.status()["txns"]), (False, ["unknown_txn"], ids))
            self.assertFalse(lab.reset("state", keep="all")["ok"])

            rep = lab.reset("respawn", keep="all")
            self.assertEqual((rep["ok"], rep["replayed"], rep["dropped"]), (True, ids, []), rep)
            self.assertEqual(lab.status()["txns"], ids)
            again = lab.check()
            self.assertEqual((again["output"], again["proven"]), (edited["output"], True))

            rep = lab.reset("respawn", keep=ids[1])
            self.assertEqual((rep["replayed"], rep["dropped"]), (ids[:2], ids[2:]))
            self.assertEqual(lab.status()["txns"], ids[:2])
            self.assertTrue(lab.uninstall(ids[1])["ok"])            # old ids still undo
            self.assertEqual(lab.status()["txns"], ids[:1])

            rep = lab.reset("respawn")
            self.assertEqual((rep["ok"], "replayed" in rep, lab.status()["state"]), (True, False, "base"))
            self.assertEqual(lab.check()["output"], base_out)
        finally:
            lab.close()


if __name__ == "__main__":
    unittest.main()
