# Engines

One folder per engine, each with the same structure:

```
repos/<engine>/
  docs/        architecture: process tree, restart boundaries, costs
  kb/          knowledge base: costs, workload, mechanisms, reset rules, raw measurements
  adapter/     the engine's live adapter, built on core/
  services/    its restart and warm-weight services
  tools/       proven probes and tools
  examples/    real upstream PRs, replayed in the lab, with receipts
```

Everything about one engine lives in its folder. Code under `repos/<engine>/` never imports from another `repos/<other>/`.

| Engine | Knowledge base | Lab | Replay examples |
|---|---|---|---|
| vllm | Costs, workload, mechanisms, lessons | Adapter (`adapter/`), step-gap coordinator, zygote preload, CUDA graph recapture | `examples/dsv41-prefill` (DeepSeek-V4.1 Flash prefill PRs) |
| sglang | Planned | Planned | |

