"""Tier-A surgical in-place CUDA graph kernel-node pointer swapping for Triton edits.

Locates matching `CUfunction` nodes in captured `CUgraph` templates, recompiles affected
specializations via Triton's compiler, verifies ABI compatibility, and atomically updates
exec (`cuGraphExecKernelNodeSetParams`) then template (`cuGraphKernelNodeSetParams`) nodes.
"""
import threading, time
from typing import Any
from rsipod import graph_kernels as _GK
from rsipod.graph_kernels import (  # noqa: F401  (re-exported for callers and tests)
    _KEEP_GRAPH_LOCK,
    _PINNED_KERNELS_LOCK,
    _KEEP_GRAPH_STATE,
    _PINNED_KERNELS,
    _SHARED_MEM_CARVE_LIMIT,
    _SAFE_NON_KERNEL_NODE_NAMES,
    _DriverPatchError,
    _FallbackSignal,
    _fail,
    _safe_int,
    _safe_handle,
    _freeze_option_value,
    _is_cuda_graph,
    extract_graphs,
    pin_graph_kernels,
    release_graph_kernels,
    enable_keep_graph,
    disable_keep_graph,
    arm_keep_graph_on_import,
    is_keep_graph_enabled,
    snapshot_triton_commit,
    check_abi_compatible,
    _insert_device_cache,
    _restore_cache_entries,
    _restore_node_params,
    _scan_matching_nodes,
    _apply_node_patches,
    _KeepGraphOnImport,
    _LoaderThatKeepsGraphs,
)
from .graph_guard import graph_key

def recompile_specialization(record: dict[str, Any], *, insert_cache: bool = True) -> Any:
    """Compile one matched Triton specialization on the worker's device (`cuda_device_context`)."""
    from .recapture import cuda_device_context
    return _GK.recompile_specialization(record, insert_cache=insert_cache, device_context=cuda_device_context)

def _lora_compatible(first_desc: Any, second_desc: Any) -> bool:
    return all(getattr(first_desc, attr) == getattr(second_desc, attr) for attr in ("num_active_loras", "has_lora") if hasattr(first_desc, attr) and hasattr(second_desc, attr))

def _partition_wrapper_entries(selected, wrappers, chosen, left):
    chosen_by_mode = {getattr(mode, "name", None) or str(mode): list(chosen[mode]) for mode in selected}
    left_by_mode = {getattr(mode, "name", None) or str(mode): list(left[mode]) for mode in selected}
    mode_by_name = {getattr(mode, "name", None) or str(mode): mode for mode in selected}
    graph_infos, info_by_handles, left_entry_refs = [], {}, []
    chosen_guard_keys = {graph_key(mode, desc) for mode in selected for desc in chosen[mode]}
    for wrapper, attr_name in wrappers:
        wrapper_mode = getattr(getattr(wrapper, "runtime_mode", None), "name", None) or str(getattr(wrapper, "runtime_mode", None) or "PIECEWISE")
        mode_chosen, mode_left = chosen_by_mode.get(wrapper_mode, ()), left_by_mode.get(wrapper_mode, ())
        chosen_set, left_set, mode_obj, entry_dict = set(mode_chosen), set(mode_left), mode_by_name.get(wrapper_mode, wrapper_mode), getattr(wrapper, attr_name)
        for entry_desc, entry_obj in entry_dict.items():
            entry_size = getattr(entry_desc, "num_tokens", entry_desc)
            if entry_desc not in chosen_set and (entry_desc in left_set or any(getattr(left_desc, "num_tokens", left_desc) == entry_size and _lora_compatible(entry_desc, left_desc) for left_desc in mode_left)):
                left_entry_refs.append((entry_dict, entry_desc))
                continue
            if entry_desc in chosen_set:
                entry_keys = [graph_key(getattr(entry_desc, "cg_mode", None) or wrapper_mode, entry_desc), graph_key(mode_obj, entry_desc)]
            else:
                matches = [candidate for candidate in mode_chosen if getattr(candidate, "num_tokens", candidate) == entry_size and _lora_compatible(entry_desc, candidate)]
                if not matches: continue
                entry_keys = [graph_key(getattr(entry_desc, "cg_mode", None) or wrapper_mode, entry_desc)] + [graph_key(mode_obj, candidate) for candidate in matches]
            deduped_keys = list(dict.fromkeys(entry_keys))
            chosen_guard_keys.update(deduped_keys)
            for graph_obj in extract_graphs(entry_obj):
                raw_graph, raw_exec = _safe_handle(graph_obj, "raw_cuda_graph"), _safe_handle(graph_obj, "raw_cuda_graph_exec")
                if raw_graph == 0 or raw_exec == 0: return None, None, None, "keep_graph_unavailable"
                if (existing_info := info_by_handles.get((raw_graph, raw_exec))) is None:
                    graph_info = {"raw_graph_handle": raw_graph, "raw_exec_handle": raw_exec, "guard_keys": list(deduped_keys)}
                    info_by_handles[(raw_graph, raw_exec)] = graph_info
                    graph_infos.append(graph_info)
                else: existing_info["guard_keys"].extend(key for key in deduped_keys if key not in existing_info["guard_keys"])
    return (graph_infos, chosen_guard_keys, left_entry_refs, None) if graph_infos else (None, None, None, "no_captured_graphs")

def _rollback_patch_state(driver: Any, engine: Any, guard: Any, rollback_ctx: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    try: engine.sync()
    except Exception as sync_error: errors.append(f"pre_undo_sync: {sync_error}")
    finally:
        for patched in rollback_ctx["undo_nodes"]:
            try: _restore_node_params(driver, patched, strict=True)
            except Exception as node_error: errors.append(str(node_error))
        for entry_dict, entry_desc, saved_entry in reversed(rollback_ctx["saved_left_entries"]): entry_dict[entry_desc] = saved_entry
        for mode, left_descs in rollback_ctx["removed_left"].items(): engine.keys[mode].update(left_descs)
        _restore_cache_entries(rollback_ctx["saved_cache_entries"])
        if rollback_ctx["registered_witness_keys"] and hasattr(guard, "clear_replay_witnesses"):
            guard.clear_replay_witnesses(rollback_ctx["registered_witness_keys"], owner=rollback_ctx["txn"])
        try: engine.sync()
        except Exception as sync_error: errors.append(f"post_undo_sync: {sync_error}")
        if selected_names := rollback_ctx["selected_names"]:
            if not errors:
                guard.restore_modes(rollback_ctx["pre_pool_epochs"], rollback_ctx["pre_stamps"])
                if hasattr(guard, "restore_replay_witnesses"): guard.restore_replay_witnesses(rollback_ctx["pre_replay_witnesses"], modes=selected_names)
            else:
                guard.invalidate_modes(selected_names)
                guard.bump_pool_epoch(f"poison:{rollback_ctx['txn']}", modes=selected_names)
    return errors

def try_pointer_swap(
    engine: Any, txn: str, journal: Any, witness: Any, guard: Any, selected: list[Any],
    wrappers: list[tuple[Any, str]], chosen: dict[Any, list[Any]], left: dict[Any, list[Any]],
    jit_snapshot: dict[str, Any] | None, *, driver: Any = None, compiler: Any = None,
) -> dict[str, Any]:
    """Attempt Tier-A surgical kernel-node pointer swapping; fail closed to R1 on any mismatch."""
    total_start = time.perf_counter()
    if pre_err := next((reason for cond, reason in (
        (not jit_snapshot, "no_triton_snapshot"),
        (bool(jit_snapshot) and not jit_snapshot.get("eligible"), (jit_snapshot or {}).get("reason") or "ineligible_snapshot"),
        (bool(jit_snapshot) and not (jit_snapshot.get("entries_by_func") or {}), "no_loaded_triton_kernels"),
    ) if cond), None): return _fail(pre_err)
    entries_by_func = jit_snapshot["entries_by_func"]
    if driver is None:
        try:
            from cuda.bindings import driver as cuda_driver
            driver = cuda_driver
        except ImportError: return _fail("cuda_driver_unavailable")
    graph_infos, chosen_guard_keys, left_entry_refs, collect_err = _partition_wrapper_entries(selected, wrappers, chosen, left)
    if collect_err is not None: return _fail(collect_err)
    matched_nodes, scan_err = _scan_matching_nodes(driver, graph_infos, entries_by_func, set(jit_snapshot.get("affected_kernel_names") or ()))
    if scan_err is not None: return _fail(scan_err)

    unique_old_funcs = list(dict.fromkeys(match["old_func_int"] for match in matched_nodes))
    compiled_by_old_func, saved_cache_entries, compile_start = {}, [], time.perf_counter()
    for old_func_int in unique_old_funcs:
        record = entries_by_func[old_func_int]
        try:
            new_kernel = compiler(record) if compiler is not None else recompile_specialization(record, insert_cache=False)
            saved_cache_entries.append(_insert_device_cache(record, new_kernel))
        except Exception as error:
            _restore_cache_entries(saved_cache_entries)
            return _fail(f"compile_failed: {type(error).__name__}: {error}")
        abi_ok, abi_reason = check_abi_compatible(record["old_kernel"], new_kernel)
        if not abi_ok:
            _restore_cache_entries(saved_cache_entries)
            return _fail(f"abi_mismatch: {abi_reason}")
        compiled_by_old_func[old_func_int] = new_kernel
    compile_ms = round((time.perf_counter() - compile_start) * 1000.0, 3)

    selected_names = [getattr(mode, "name", None) or str(mode) for mode in selected]
    pre_pool_epochs, pre_stamps = guard.snapshot_modes(selected_names)
    pre_replay_witnesses = guard.snapshot_replay_witnesses(selected_names) if hasattr(guard, "snapshot_replay_witnesses") else {}
    patch_start = time.perf_counter()
    engine.sync()
    patched_records, patch_err, poisoned = _apply_node_patches(driver, matched_nodes, compiled_by_old_func)
    if patch_err is not None:
        _restore_cache_entries(saved_cache_entries)
        engine.sync()
        return _fail(patch_err, poisoned=poisoned)
    engine.sync()
    patch_ms = round((time.perf_counter() - patch_start) * 1000.0, 3)

    rollback_ctx: dict[str, Any] = {
        "txn": txn, "undo_nodes": list(reversed(patched_records)), "saved_left_entries": [], "removed_left": {}, "saved_cache_entries": saved_cache_entries,
        "registered_witness_keys": [], "selected_names": selected_names, "pre_pool_epochs": pre_pool_epochs, "pre_stamps": pre_stamps, "pre_replay_witnesses": pre_replay_witnesses,
    }
    try:
        rollback_ctx["saved_left_entries"] = [(entry_dict, entry_desc, entry_dict.pop(entry_desc)) for entry_dict, entry_desc in left_entry_refs if entry_desc in entry_dict]
        rollback_ctx["removed_left"] = {mode: list(descs) for mode, descs in left.items() if descs}
        for mode, left_descs in rollback_ctx["removed_left"].items():
            for left_desc in left_descs: engine.keys[mode].discard(left_desc)
        witness_keys_by_guard_key, patched_graph_handles = {}, set()
        with witness.capture():
            for match in patched_records:
                graph_info = match["graph_info"]
                patched_graph_handles.add((graph_info["raw_graph_handle"], graph_info["raw_exec_handle"]))
                for witness_key, launch_witness_key in entries_by_func[match["old_func_int"]]["witness_pairs"]:
                    witness.hit(witness_key)
                    witness.hit(launch_witness_key)
                    for guard_entry_key in graph_info["guard_keys"]:
                        witness_keys_by_guard_key.setdefault(guard_entry_key, []).extend((witness_key, launch_witness_key))
        for guard_entry_key in chosen_guard_keys: guard.stamp(guard_entry_key)
        for guard_entry_key, key_list in witness_keys_by_guard_key.items():
            guard.register_replay_witness(guard_entry_key, witness, key_list, owner=txn)
            rollback_ctx["registered_witness_keys"].append(guard_entry_key)
        retained_kernels = [entries_by_func[func_id]["old_kernel"] for func_id in unique_old_funcs] + list(compiled_by_old_func.values())
        pin_graph_kernels(patched_graph_handles, retained_kernels)
        undo_lock, undo_done = threading.Lock(), False
        def undo_pointer_swap() -> None:
            nonlocal undo_done
            with undo_lock:
                if undo_done: return
                undo_done = True
            if errors := _rollback_patch_state(driver, engine, guard, rollback_ctx): raise _DriverPatchError("; ".join(errors))
        undo_pointer_swap.retained_kernels = retained_kernels
        journal.record_call(undo_pointer_swap, f"Tier-A pointer swap of {txn}")
    except Exception as error:
        return _fail(f"post_patch_failed: {type(error).__name__}: {error}", poisoned=bool(_rollback_patch_state(driver, engine, guard, rollback_ctx)))
    return {"applied": True, "restore": undo_pointer_swap, "report": {
        "tier": "A", "patched_nodes": len(patched_records), "patched_graphs": len(patched_graph_handles), "compiled_specializations": len(compiled_by_old_func),
        "patch_ms": patch_ms, "compile_ms": compile_ms, "seconds": round(time.perf_counter() - total_start, 6), "graphs": len(patched_graph_handles), "captured": [],
    }}
