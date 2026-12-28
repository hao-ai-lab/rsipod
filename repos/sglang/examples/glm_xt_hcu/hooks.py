"""Per-process integration. Imported in parent and spawned scheduler children."""

import hashlib
import os
import sys
from pathlib import Path

from adapter import agent
from adapter import multirank_control as wire

_original_entry = agent.run_scheduler_entry
_original_reset = agent._reset_state
_original_rpc = agent.rpc
MODULE = "sglang.srt.speculative.eagle_round_graph"


def graph(s):
    g = s.draft_worker.round_graph
    if not getattr(g, "owns_glmxt", False) or g.handle.failed:
        raise RuntimeError("No healthy paired Mono owner")
    return g


def reset(s):
    import torch

    if not s.is_fully_idle() or getattr(s, "_deferred_input_requests", ()):
        raise RuntimeError("not drained")
    g = graph(s)
    h = g.handle
    o = h.owner
    if o.failed or o._stage_by_epoch:
        raise RuntimeError("Mono stage outstanding")
    torch.cuda.synchronize()
    # Drop only retired outputs. Flushing to reused request rows here is unsafe.
    g.pending = g._produced = g._last_lengths = None
    tags = _original_reset(s)

    # Native scratch, weights, IPC, SHMEM, event pools and monotonic epoch survive.
    # Reset the actual target/draft/KDA pool views, including the fake-PD prefix.
    def zero(v):
        if isinstance(v, dict):
            if "tensor" in v:
                v["tensor"].zero_()
            else:
                for t in v.values():
                    zero(t)
        elif isinstance(v, (list, tuple)):
            for t in v:
                zero(t)

    for k in ("target", "draft", "kda"):
        zero(o._pool_raw[k])
    o._carry_ready = o._carry_selection_valid = False
    o._committed_carry_sig = None
    o._req_last_gen.clear()
    torch.cuda.synchronize()
    return tags + ["mono-carry", "csa", "kda"]


def rpc(s, method, payload=None):
    if method == "hsaco_phase":
        from hsaco.runtime import enabled, state

        if not (
            enabled()
            and payload.get("gap")
            and getattr(s, "_rsipod_hot_gap", None) == payload["gap"]
            and s.is_fully_idle()
            and not getattr(s, "_deferred_input_requests", ())
        ):
            raise RuntimeError("HSACO operation requires a drained scheduler gap")
        return state(graph(s).handle).phase(payload)
    if method == "ping":
        g = graph(s)
        h = g.handle
        baseline = h.owner.build_id
        if os.getenv("GLMXT_RSIPOD_HSACO") == "1":
            from hsaco.runtime import state

            hot = state(h)
            hot.verify()
            baseline = hot.base
        receipt = dict(
            pid=os.getpid(),
            rank=agent._rank(s),
            source=hashlib.sha256(
                Path(sys.modules[MODULE].__file__).read_bytes()
            ).hexdigest(),
            build=baseline,
            plan=h.plan.digest,
            owner=id(h.owner),
            context=int(h.native.context),
            model=id(s.tp_worker.model_runner.model),
        )
        path = (
            Path(os.environ["RSIPOD_HCU_RUN_DIR"]) / f"owner-{receipt['rank']:02d}.json"
        )
        if not path.exists():
            wire.write(path, receipt)
        else:
            import json

            if json.loads(path.read_text()) != receipt:
                raise RuntimeError("resident owner or baseline changed")
    return _original_rpc(s, method, payload)


def entry(sock, module_name, real_entry, *args, **kwargs):
    # Callback is pickled by name. Never rely on parent-process monkeypatches.
    from sglang.srt.managers.scheduler import Scheduler

    if os.getenv("GLMXT_RSIPOD_HSACO") == "1":
        agent.GAP_METHODS = agent.GAP_METHODS | {"hsaco_phase"}
    original = Scheduler.handle_rpc_request

    def handle(self, req):
        params = getattr(req, "parameters", None) or {}
        if req.method == "rsipod_gap" and params.get("quiescent"):
            self._rsipod_hot_gap = params["gap_id"]
        try:
            reply = original(self, req)  # retains global CPU-group barrier
        finally:
            self._rsipod_hot_gap = None
        # This command came from tokenizer via gap_dispatch. No Engine DEALER
        # exists in HTTP mode to drain an RPC response for this particular gap.
        if req.method == "rsipod_gap":
            if not reply.success:
                raise RuntimeError(reply.message)
            return None
        return reply

    Scheduler.handle_rpc_request = handle
    agent._reset_state = reset
    agent.rpc = rpc
    return _original_entry(sock, module_name, real_entry, *args, **kwargs)
