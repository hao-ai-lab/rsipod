"""CPU-only SGLang/HCU server-args & topology placement validation."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[name] = "-1"
os.environ.update(
    SGLANG_PLUGINS="none",
    HCU_ADAPTER_HOST="none",
    HCU_TVMFFI_WARMUP="0",
    SGLANG_USE_AITER="0",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)
import torch


def forbid(*a, **kw):
    raise AssertionError("GPU init denied")


torch.cuda._lazy_init = forbid
props = NS(
    name="BW1100",
    gcnArchName="gfx938",
    major=9,
    minor=3,
    total_memory=138 * 2**30,
    multi_processor_count=64,
    warp_size=64,
)
torch.cuda.get_device_properties = lambda *a, **kw: props
torch.cuda.get_device_capability = lambda *a, **kw: (9, 3)
torch.cuda.current_device = lambda: 0
torch.cuda.device_count = lambda: 8
torch.cuda.get_device_name = lambda *a, **kw: "BW1100"
import launch

launch.initialize()
import sglang.srt.utils as utils
from sglang.srt.utils import common

common.get_device_capability = utils.get_device_capability = lambda *a, **kw: (9, 3)
common.get_device = utils.get_device = lambda *a, **kw: "cuda"
common.get_device_memory_capacity = utils.get_device_memory_capacity = (
    lambda *a, **kw: 141824
)
import inspect

from sglang.srt import plugins, server_args
from sglang.srt.entrypoints import http_server
from sglang.srt.kernel_plugins.amd import binding
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import override_platform

assert (
    "run_scheduler_process_func"
    in inspect.signature(http_server.launch_server).parameters
)
assert all(
    hasattr(Scheduler, k)
    for k in ["handle_rpc_request", "is_fully_idle", "flush_cache"]
)
mono_root = Path(os.environ.get("MONO_ROOT", str(Path(__file__).resolve().parent.parent)))
with (
    override_platform(is_cuda=False, is_hip=True, is_hcu=True, has_flashinfer=False),
    patch.object(common, "get_amdgpu_memory_capacity", lambda: 141824),
    patch.object(binding, "device_isa", lambda: "gfx938"),
    patch.object(plugins, "load_plugins", wraps=plugins.load_plugins) as plugins_called,
    patch.object(
        server_args, "prepare_server_args", wraps=server_args.prepare_server_args
    ) as parsed,
):
    for mode in ("fake", "real"):
        allr = []
        for node in (0, 1):
            os.environ.update(
                TOPOLOGY="tp16ep16",
                PREFILL=mode,
                SGLANG_GLMXT_SHMEM="mori",
                RUN_ID="rsi_cpu",
            )
            data = json.loads(
                subprocess.check_output(
                    [
                        "bash",
                        str(mono_root / "start_mono.sh"),
                        str(node),
                        f"192.0.2.{node + 1}",
                    ],
                    env=dict(os.environ, DRY_RUN="json"),
                )
            )
            os.environ.update(data["env"])
            local = launch.parse_only(data["argv"])
            allr += local
            print("PASS", mode, node, local, flush=True)
        assert allr == list(range(16))
    assert parsed.call_count == 4 and plugins_called.call_count >= 4
    assert not torch.cuda.is_initialized()
print("PASS no accelerator", sys.executable, server_args.__file__)
