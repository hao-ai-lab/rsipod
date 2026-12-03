"""vLLM adapter for the rsipod transaction kernel (`core/kernel`): an engine-core
host in the busy loop, a worker extension, and a file control channel. See README.md.

Importing the package puts the framework's live-engine folder (RSIPOD_CORE, default
`<repo>/core`) on sys.path, so `from kernel import ...` resolves in the engine
core and in every worker process that imports `adapter.worker_ext`."""
import os
import sys

ENGINE_DIR = os.path.abspath(os.environ.get("RSIPOD_CORE") or os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "core"))
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from .graph_guard import GraphReplayGuard, StaleGraphReplayError, graph_key, input_signature  # noqa: E402
from .native import BackgroundBuildJob, BackgroundBuildPool, compile_async  # noqa: E402
from .recapture import teardown_graph_pool  # noqa: E402
from .snapshot_hooks import (  # noqa: E402
    VllmQuiesceHooks,
    VllmShadowPromoter,
    make_shadow_recovery_driver,
    park_shadow_server,
)

__all__ = [
    "BackgroundBuildJob", "BackgroundBuildPool", "GraphReplayGuard", "ENGINE_DIR",
    "StaleGraphReplayError", "VllmQuiesceHooks", "VllmShadowPromoter",
    "compile_async", "graph_key", "input_signature",
    "make_shadow_recovery_driver", "park_shadow_server", "teardown_graph_pool",
]
