"""Which graph-size argument the real-engine config passes, read from the SGLang source tree.

Golden case: the 2026-10 nightly declares `cuda_graph_max_bs_decode` in
`srt/arg_groups/fields/exec_.py`, not in `server_args.py`. The probe read only `server_args.py`,
answered "old layout", and the config passed `cuda_graph_max_bs`, which that `ServerArgs`
rejects at engine start (`TypeError: Unexpected keyword argument`). CPU only: fake source trees.
"""
import os
import tempfile
import unittest

from adapter.fixture.harness import srt_declares_decode_max_bs

FIELD = "class ExecArgs:\n    cuda_graph_max_bs_decode: int = 4\n"


def tree(files):
    root = tempfile.mkdtemp()
    for rel, text in files.items():
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
        with open(os.path.join(root, rel), "w") as fh:
            fh.write(text)
    return root


class Probe(unittest.TestCase):
    def test_nightly_layout_fields_in_arg_groups(self):
        srt = tree({"server_args.py": "class ServerArgs(ExecArgs):\n    pass\n", "arg_groups/fields/exec_.py": FIELD})
        self.assertTrue(srt_declares_decode_max_bs(srt))

    def test_older_layout_field_on_server_args(self):
        srt = tree({"server_args.py": "class ServerArgs:\n    cuda_graph_max_bs_decode: int = 4\n"})
        self.assertTrue(srt_declares_decode_max_bs(srt))

    def test_oldest_layout_has_only_cuda_graph_max_bs(self):
        srt = tree({"server_args.py": "class ServerArgs:\n    cuda_graph_max_bs: int = 4\n"})
        self.assertFalse(srt_declares_decode_max_bs(srt))


if __name__ == "__main__":
    unittest.main()
