"""SGLang adapter for the rsipod transaction kernel (`core/kernel`)."""
import os
import sys

ENGINE_DIR = os.path.abspath(os.environ.get("RSIPOD_CORE") or os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "core"))
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from .shadow import (  # noqa: E402
    ParkedSglangShadow,
    SglangShadowPromoter,
    make_shadow_recovery_driver,
    park_shadow_lab,
    stop_sglang_engine_targeted,
)
from .snapshot_hooks import SglangQuiesceHooks  # noqa: E402

__all__ = [
    "ENGINE_DIR",
    "ParkedSglangShadow",
    "SglangQuiesceHooks",
    "SglangShadowPromoter",
    "make_shadow_recovery_driver",
    "park_shadow_lab",
    "stop_sglang_engine_targeted",
]
