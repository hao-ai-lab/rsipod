"""Negative ELF/manifest gates and real Python audit stamping with CPU mock."""

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from control import BASE, MODULE

from . import bundle as b
from .runtime import enabled


def _fixture_hsaco():
    path = os.environ.get("GLMXT_TEST_HSACO")
    if path and Path(path).is_file():
        return Path(path)
    return None


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = _fixture_hsaco()
        cls.image = fixture.read_bytes() if fixture is not None else None

    def test_disabled(self):
        with patch.dict(os.environ, {"GLMXT_RSIPOD_HSACO": "0"}):
            self.assertFalse(enabled())

    def test_bad_image(self):
        if self.image is None:
            self.skipTest("Set GLMXT_TEST_HSACO to a gfx938 kernel.hsaco fixture")
        for data in [
            self.image[:100],
            self.image[:48] + b"\0" * 4 + self.image[52:],
            self.image.replace(b"glmxt_mono_draft", b"xlmxt_mono_draft"),
            self.image.replace(b.SYMBOL.encode(), b"x" * len(b.SYMBOL)),
        ]:
            with self.assertRaises(ValueError):
                b.inspect_blob(data)

    def test_malformed_manifest(self):
        if self.image is None:
            self.skipTest("Set GLMXT_TEST_HSACO to a gfx938 kernel.hsaco fixture")
        with tempfile.TemporaryDirectory() as tmp, patch.object(b, "ROOT", Path(tmp)):
            k = b.digest(self.image)
            folder = b.ROOT / k
            folder.mkdir()
            file = folder / "kernel.hsaco"
            file.write_bytes(self.image)
            m = b.manifest(self.image)
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(m))
            self.assertEqual(b.read(k)[0], self.image)
            for key, value in [
                ("grid", 32),
                ("kernel_symbols", m["kernel_symbols"][:-1]),
                ("backend", "dushmem"),
                ("sha256", "f" * 64),
                ("abi", 0),
            ]:
                manifest.write_text(json.dumps({**m, key: value}))
                with self.assertRaises(ValueError):
                    b.read(k)
            manifest.write_text(json.dumps(m))
            file.write_bytes(self.image + b"x")
            with self.assertRaises(ValueError):
                b.read(k)

    def test_marker(self):
        if not BASE.is_file():
            self.skipTest("Set RSIPOD_GLMXT_BASE_PY or SGLANG_SRC_DIR to eagle_round_graph.py")
        spec = importlib.util.spec_from_file_location(MODULE, BASE)
        mod = importlib.util.module_from_spec(spec)
        marks = []

        def mark(tag):
            marks.append(tag)
            return contextlib.nullcontext()

        mock = NS(cuda=NS(current_device=lambda: 5), profiler=NS(record_function=mark))
        candidate = b.digest(self.image) if self.image is not None else "b" * 64
        with (
            patch.dict(sys.modules, {MODULE: mod, "torch": mock}),
            patch.dict(
                os.environ, {"SGLANG_GLMXT_AUDIT": "1", "SGLANG_GLMXT_RUN_ID": "cpu"}
            ),
        ):
            spec.loader.exec_module(mod)
            owner = NS(build_id="a" * 64)
            graph = NS(
                handle=NS(epoch=7, native=NS(rank=13), owner=owner),
                _execute=lambda b, p: True,
            )
            for key in ("a" * 64, candidate, "a" * 64):
                owner.build_id = key
                self.assertTrue(mod.MonoRound.run(graph, NS(reqs=[0]), None))
                self.assertEqual(
                    marks[-3:],
                    [
                        f"{label}:cpu:13:8:5:{key}"
                        for label in ("glmxt_round", "glmxt_batch:1", "glmxt_ok")
                    ],
                )


if __name__ == "__main__":
    unittest.main()
