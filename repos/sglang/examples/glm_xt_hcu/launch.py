"""Fixed GLM-XT deployment. Use the pinned adapter's actual launcher and agent."""

import os

from adapter import multirank_launch as ml


def placement(cfg):
    actual = (
        cfg.nnodes,
        cfg.tp_size,
        cfg.dp_size,
        cfg.attn_dp_size,
        cfg.ep_size,
        cfg.pp_size,
    )
    if (
        actual != (2, 16, 1, 1, 16, 1)
        or cfg.node_rank not in (0, 1)
        or cfg.enable_dp_attention_local_control_broadcast
        or getattr(cfg, "tokenizer_worker_num", 1) != 1
        or getattr(cfg, "is_ep_scale_joiner", False)
        or getattr(cfg, "elastic_ep_backend", None)
        or cfg.max_total_tokens != 2200000
        or not cfg.enable_amd_monokernel
        or cfg.cuda_graph_config.decode.backend != "disabled"
        or cfg.cuda_graph_config.prefill.backend != "disabled"
    ):
        raise ValueError(f"unexpected topology/graph/config {actual}")
    fake = (
        cfg.disaggregation_mode == "decode"
        and cfg.disaggregation_transfer_backend == "fake"
    )
    real = cfg.disaggregation_mode in ("null", None)
    if not (fake or real) or ("fake" if fake else "real") != os.environ["PREFILL"]:
        raise ValueError("Only local prefill or decode with fake handoff")
    if (
        os.environ.get("SGLANG_GLMXT_MONO") != "strict"
        or os.environ.get("SGLANG_GLMXT_SHMEM") != "mori"
    ):
        raise ValueError("strict MORI required")
    return range(8 * cfg.node_rank, 8 * (cfg.node_rank + 1))


def initialize():
    from hcu_sglang.compat.aiter import bootstrap_aiter_compat

    bootstrap_aiter_compat()


def parse_only(argv):
    initialize()
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    args = prepare_server_args(argv)
    args.resolve_once()
    cfg = resolving_view(args)
    return list(placement(cfg))


def main():
    import nfs

    nfs.enable()
    import sys

    from adapter import agent

    import hooks

    if sys.argv[1:2] != ["--rsipod-hcu"]:
        raise RuntimeError("HCU bootstrap required")
    if os.getenv("GLMXT_RSIPOD_HSACO") == "1":
        from adapter import multirank_control as wire

        wire.METHODS = wire.METHODS | {"hsaco_phase"}
    ml.node_ranks = placement
    agent.run_scheduler_entry = hooks.entry
    # Upstream main calls bootstrap_aiter_compat, load_plugins, prepare_server_args
    # and resolve_once. Preserve its HTTP lifespan, local AF_UNIX sockets and relay.
    ml.main()


if __name__ == "__main__":
    main()
