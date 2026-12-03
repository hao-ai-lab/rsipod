# SGLang

The SGLang sandbox adapter: its process tree and restart boundaries, the measured timings in its
knowledge base, and its live-edit runtime.

| Folder | Holds |
|---|---|
| [docs/](docs/README.md) | Process tree, restart boundaries, their costs, and how the RSIPod sandbox maps onto them |
| [kb/](kb/README.md) | Costs, target workload F(x), and lessons |
| `adapter/` | Step-gap adapter, decode and prefill graph recapture |
| `services/` | Pre-warmed fork server |

## Live engine

Two boundaries:

- `adapter/`: scheduler step-gap host (`lab.py`), per-rank `LocalParticipant` and overlap drain
  (`agent.py`), selective decode and prefill graph recapture (`recapture.py`), the real
  `sglang.Engine` conformance wrapper (`conformance_lab.py`), and the CPU `toysgl` harness
  (`toy_lab.py`, `fixture/`).
- `services/`: `forksafe`-guarded pre-import fork server (`zygote.py`).

### CPU verification (no GPU or `sglang` install required)

From the repository root:

```sh
PYTHONWARNINGS=error python3 -m unittest discover -s repos/sglang/adapter -t repos/sglang -v
PYTHONWARNINGS=error python3 -m unittest discover -s repos/sglang/services -t repos/sglang -v
PYTHONPATH=repos/sglang python3 -m adapter.test_bug_replays
(cd core && PYTHONPATH=../repos/sglang python3 -m conformance --lab adapter.toy_lab:ToySglangLab)
```

### Real-GPU conformance (`sglang.Engine`)

```sh
export RSIPOD_SGLANG_MODEL=<model-path-or-hf-id>
export RSIPOD_SGLANG_TP=1
cd core
PYTHONPATH=../repos/sglang python3 -m conformance --lab adapter.conformance_lab:SglangConformanceLab
```
