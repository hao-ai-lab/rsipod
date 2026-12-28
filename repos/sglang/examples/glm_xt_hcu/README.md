# GLM-XT Dual-Node HCU Adaptation (`TP=16`, `EP=16`, `DP=1`) + HSACO Swap Channel

Resident dual-node RSIPod integration for 16-accelerator (`2 × 8` gfx938 HCU) SGLang
deployments running the GLM-XT MORI monokernel (`TP=16`, `EP=16`, `DP=1`, `PP=1`), plus an
opt-in, unanimous-vote HSACO device-kernel hot-swap channel.

## Scope & Architecture

This adaptation layers on top of [`repos/sglang/adapter/`](../../adapter/README.md) without
modifying upstream `core/` or `repos/sglang/adapter/`:

- **`launch.py` & `hooks.py`**:
  - Overrides `adapter.multirank_launch.node_ranks` with a fixed `2 × 8` `TP=16 / EP=16 / DP=1 / PP=1`
    placement check (`strict` MORI, CUDA graphs disabled, `max_total_tokens=2200000`, fake-PD or
    local real prefill).
  - Overrides `adapter.agent.run_scheduler_entry`, `_reset_state`, and `rpc` in spawned scheduler
    children: suppresses the orphaned `rsipod_gap` RPC reply in HTTP tokenizer-dispatch mode while
    preserving the global CPU-group barrier; zeros `target`/`draft`/`kda` pools and carry state on
    reset while retaining weights, IPC, SHMEM, and monotonic communication epochs; verifies resident
    PID/owner/source/plan receipts on every `ping`.
- **`nfs.py`**:
  - Forces NFSv3 directory attribute refresh via Linux `statx(..., AT_STATX_FORCE_SYNC, ...)` and
    periodic `os.utime` heartbeats for the shared-directory `multirank_control` protocol, eliminating
    stale `.tmp` / `.reply` visibility delays across hosts.
- **`control.py`**:
  - Resident `ClusterLab(SglangLab)` controller managing the 16-rank transaction stack, AST
    signature guard (`validate_patch`) restricting live Python edits to eligible eager `MonoRound`
    method bodies (`check_barrier`, `can_run`, `run`, `_execute`, `publish_lengths`,
    `resolve_lengths`), witness verification, and strict baseline output parity.
- **`cold_base.py`**:
  - Pinned MORI `.so` cold-base selector with static ELF/dynamic-symbol/manifest verification and
    mixed-family swap refusal.
- **`hsaco/`** (opt-in via `GLMXT_RSIPOD_HSACO=1`, disabled by default):
  - `loader.hip` / `build.sh`: immutable per-candidate HIP module loader (`glmxt_candidate_v1`,
    `glmxt_candidate_run_v1`) that verifies `PlanV1`, gfx938/64-CU/wave64 device properties,
    200-byte `mori::shmem::globalGpuStates`, all 6 required kernel symbols with occupancy `>= 1`,
    and initializes module-private MORI device state via `ShmemModuleInit` without re-initializing
    or tearing down resident symmetric heaps. Retired modules stay loaded until process exit.
  - `bundle.py`: CPU-only ELF64-LE AMDGPU gfx938 + AMDHSA msgpack metadata + MORI symbol gate and
    SHA256-addressed artifact publisher.
  - `runtime.py` & `transaction.py`: synchronous unanimous 16-rank `state -> prepare -> commit -> state`
    vote at a single drained scheduler gap, with automatic `abort` compensation on prepare/commit
    errors and exact top-of-stack rollback.
  - `native_hsaco_hook.patch`: minimal `_Owner.hot_load_hsaco` hook for `sgl_amd_mono/hcu/glm_xt/native.py`.
- **`node.py` & `run.sh`**:
  - Environment-parameterized dual-node lifecycle wrapper (`preview`, `start`, `inspect`, `connect`,
    `status`, `reset`, `source`, `install`, `check`, `uninstall`, `swap-hsaco`, `rollback-hsaco`,
    `hsaco-status`, `stop`).

## Native MORI `.so` Constraint

Online replacement of `libglmxt_mono_mori.so` via `dlclose`/`dlopen` is intentionally unsupported:
DTK MORI registers static `globalGpuStates` callbacks on library load with no symmetric unregister
API, and re-running symmetric heap or 2-PE lane initialization would corrupt live `sym_base`,
ready flags, and monotonic epochs. The opt-in `hsaco/` channel avoids replacing the resident host
`.so` by loading immutable device-only HSACO modules and calling `ShmemModuleInit` once per staged
module inside a drained scheduler gap.

## CPU Verification

### Standalone pure-CPU checks (macOS or Linux, no GPU or SGLang install required)

From the repository root:

```sh
PYTHONPATH="$PWD/core:$PWD/repos/sglang:$PWD/repos/sglang/examples/glm_xt_hcu" \
  python3 -m unittest discover -s repos/sglang/examples/glm_xt_hcu -p 'test_glm_xt_cpu.py' -v

bash repos/sglang/examples/glm_xt_hcu/hsaco/test_loader.sh
```

### Container CPU integration checks (requires SGLang + HCU mono checkout, GPU hidden)

```sh
export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export RSIPOD_DIR="<path-to-rsipod>"
export SGLANG_SRC_DIR="<path-to-sglang>"
export MONO_REPO_DIR="<path-to-sgl-amd-mono>"
export GLMXT_SRC_DIR="$MONO_REPO_DIR/sgl_amd_mono/hcu/glm_xt"
export MONO_ROOT="<path-to-mono-16gpu-dir>"
export PYTHONPATH="$PWD:$RSIPOD_DIR/core:$RSIPOD_DIR/repos/sglang:$SGLANG_SRC_DIR/python:$MONO_REPO_DIR:$MONO_ROOT"

python3 -B parse_cpu.py
python3 -B test_cluster.py
python3 -B -m unittest -v hsaco.test_cpu
# Dual-host CPU transport test (run concurrently on node 0 and node 1 with a fresh shared dir):
python3 -B test_nodes.py "<shared-test-dir>" "$NODE"
```

## Operational Notes

- Apply `hsaco/native_hsaco_hook.patch` to `sgl-amd-mono` and build `libglmxt_candidate_v1.so` via
  `hsaco/build.sh` before cold-starting with `HSACO_HOT=1`.
- Export `RSIPOD_GLMXT_DIR`, `RSIPOD_DIR`, `SGLANG_SRC_DIR`, `MONO_REPO_DIR`, `MONO_DEPS`,
  `MODEL_PATH`, `CONTAINER`, `NODE0_HOST`, `NODE1_HOST`, `MASTER_HOST`, `NODE0_IP`, and `NODE1_IP`
  before invoking `run.sh`.
- Stop external traffic before running `install`, `uninstall`, `reset`, `swap-hsaco`, or
  `rollback-hsaco`. If any transaction reports `dirty=true`, halt traffic and inspect the run
  directory rather than retrying or force-clearing the transaction stack.
