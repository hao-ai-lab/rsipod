# Engine Onboarding Scaffold (`template/`)

Minimal starter layout and runnable `LabUnderTest` skeleton for onboarding a new engine under
`repos/<new-engine>/`.

The shared live-engine transaction kernel (`core/kernel/`), stdlib runtime kit
(`core/rsipod/`: `BaseLab`, `RecaptureCoordinator`, `RoleEndpoint`, IPC, process-tree,
import hooks, package overlays, fault injectors, and the `rsipod` CLI), Ray actor participant
helpers (`core/ray_participants.py`), pre-fork CUDA guards (`core/forksafe.py`),
and conformance suite (`core/conformance/`)
live in `core/` and must **never** be copied into `repos/<new-engine>/`. Instead, each
engine's live engine (`repos/<new-engine>/`) imports them directly from `core/`.

## Target Layout for `repos/<new-engine>/`

```
repos/<new-engine>/
├── README.md                  Engine overview, scorecard summary, and replay highlights.
├── docs/
│   └── architecture.md        Process tree, state holders, and priced restart boundaries.
├── kb/
│   ├── costs.md               Measured cold/warm start and restart ladder costs.
│   ├── lessons.md             Engine-specific lessons and failure modes.
│   └── workload.md            Representative benchmark workload and invariants.
├── adapter/
│   ├── __init__.py        Puts `<repo>/core` on `sys.path`.
│   ├── lab.py             `LabUnderTest` driver (`<Engine>Lab`) over the live engine.
│   ├── toy_lab.py         CPU stand-in (`Toy<Engine>Lab`) exercising the real adapter.
│   └── test_adapter.py    Golden unit tests (`<= 600` non-test LOC per boundary).
└── services/
    └── zygote.py          Optional pre-import forkserver using `core/forksafe.py`.
```

## Step-by-Step Bootstrapping (`0/11` to `11/11` Conformance)

1. Copy `template/` into `repos/<new-engine>/` as your starting package skeleton.
2. Run the conformance suite out of the box (either via the unified `rsipod` CLI or directly):
   ```sh
   PYTHONPATH=core python3 -m rsipod conformance template
   # Or, once copied to repos/<new-engine>/, discovery picks it up automatically:
   PYTHONPATH=core python3 -m rsipod list
   PYTHONPATH=core python3 -m rsipod conformance <new-engine>
   ```
   `TemplateLab` instantiates and tears down cleanly, failing all `11/11` cases (`c0`–`c10`) with
   numbered `NotImplementedError` instructions. Subclassing `rsipod.BaseLab` implements `install`,
   `check`, `reset`, `uninstall`, `status`, `live_text` stack tracking, witness merging, and
   poison-on-fault handling out of the box (~60–100 LOC for a complete ToyLab):

   | Step | Method(s) to implement | `core/` primitive | Conformance cases unlocked |
   |---|---|---|---|
   | **1/6** | `_start_engine()` (`status`) | `rsipod.BaseLab`, `kernel.coordinator`, `kernel.session.Session` | Base state & fingerprint entry across `c0`–`c10` |
   | **2/6** | `_run_workload(workload)` (`check`) | `rsipod.BaseLab` + `coordinator.prove(txn)` | Repeatable check path for `c0` |
   | **3/6** | `_reset_state()`, `_stop_engine()` (`reset`) | `rsipod.BaseLab` + `rsipod.proc.stop_tree` | `c0_repeatable` (`1/11`), respawn half of `c8` |
   | **4/6** | `patches()` (`install` & `uninstall` inherited from `BaseLab`) | `rsipod.BaseLab`, `rsipod.edit_once` | `c1_noop`, `c2_visible`, `c4_uninstall`, `c6_refusal`, `c7_chain`, `c9_soak` (`7/11`) |
   | **5/6** | `fresh_check(patch, workload)` | `rsipod.PackageOverlay` + `rsipod.run_fresh_subprocess` | `c3_fresh_equivalence`, `c10_not_proven` (`9/11`) |
   | **6/6** | `inject(fault, **kwargs)` | `rsipod.inject_participant_fault` (`fail_apply`, `fail_commit`, `tamper`) + engine crash/hang/lost hooks | `c5_failed_install`, `c8_crash_and_hang` (`11/11`) |

3. Follow `core/agents/toolsmith_offline.md` for hotspot mining, offline fail-closed checks, and
   `kb/` documentation.

## Onboarding LOC Scorecard Template

Copy this table into `repos/<new-engine>/README.md` (or PR description) when onboarding a new
engine to verify that engine-specific code stays within the `<= 600` non-test Python LOC boundary
budget and reuses `core/` rather than duplicating runtime machinery:

| Layer / File | Owner | Non-Test Python LOC | Test Python LOC | Reused `core/` Primitives |
|---|---|---:|---:|---|
| `adapter/__init__.py` | `repos/<engine>` | `0`–`25` | `0` | `RSIPOD_CORE` path bootstrap |
| `adapter/<gap_or_gate>.py` | `repos/<engine>` | `<fill>` | `<fill>` | `Coordinator` / `StepGapCoordinator`, `LocalParticipant` / `RayActorParticipant` |
| `adapter/<state_reset>.py` | `repos/<engine>` | `<fill>` | `<fill>` | Coupled weight/cache snapshot & epoch drain |
| `adapter/lab.py` | `repos/<engine>` | `<fill>` | `<fill>` | `Session`, `ReceiptWriter`, `LabUnderTest` (`c0`–`c10`) |
| `adapter/toy_lab.py` | `repos/<engine>` | `<fill>` | `<fill>` | CPU stand-in driving the real adapter (`11/11`) |
| **Adapter boundary total** | **`repos/<engine>/adapter/`** | **`<= 600`** | **`<fill>`** | **`0` cross-`repos/` imports; `0` duplicated kernel files** |
| Shared runtime (reused, 0 new LOC) | `core/` | `0` (shared) | `0` (shared) | `kernel/*`, `ray_participants.py`, `forksafe.py`, `conformance/*` |

## The skeleton

Runnable `LabUnderTest` scaffold for onboarding a new engine. Out of the box, `TemplateLab` loads
and closes cleanly while failing all `11/11` conformance cases (`c0`–`c10`) with step-by-step
`NotImplementedError` guidance.

### Run Conformance (`0/11` Expected on Unmodified Skeleton)

From `core`:

```sh
PYTHONPATH=../template python3 -m conformance --lab adapter.lab:TemplateLab
```

### Run Skeleton Unit Tests

From the repository root:

```sh
python3 -m unittest discover -s template/adapter -t template -v
```
