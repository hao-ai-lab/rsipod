"""Selective CUDA-graph recapture (recipe R1) on one SGLang scheduler rank.

SGLang keeps two graph runners per rank: decode graphs keyed by batch size (`capture_bs`,
`max_bs`) and, when `--cuda-graph-backend-prefill` is not `disabled`, prefill graphs keyed by
token count (`capture_num_tokens`, `max_num_tokens`). A graph replays the code that was live at
capture, so an edit of graph code must recapture both phases. Sizes not chosen are dropped, not
kept: a batch that falls outside the captured sizes runs eagerly with the new code."""
import time
from kernel import findings as F

PHASES = ("decode", "prefill")


def _bs_of_key(key):
    if isinstance(getattr(key, "size", None), int): return key.size
    tail = key if isinstance(key, int) else str(key).rsplit("_", 1)[-1]
    return tail if isinstance(tail, int) else (int(tail) if tail.isdigit() else None)


def _attrs(runner):
    """(sizes attribute, max attribute) of a graph runner, or None for an eager runner."""
    if isinstance(getattr(runner, "capture_num_tokens", None), list): return "capture_num_tokens", "max_num_tokens"
    if isinstance(getattr(runner, "capture_bs", None), list): return "capture_bs", "max_bs"
    return None


def _graph_dicts(runner):
    if hasattr(runner, "graphs"): return [runner.graphs, runner.output_buffers]
    backend = runner.backend
    return [d for d in (backend._graphs, backend._outputs, getattr(backend, "_capture_inputs", None)) if d is not None]


def _sync(runner):
    fn = getattr(getattr(runner, "device_module", None), "synchronize", None)
    if callable(fn): fn()


class _Phase:
    """Graph state of one runner: its size list, max size and graph dicts."""
    def __init__(self, runner):
        self.runner = runner
        self.sizes_attr, self.max_attr = _attrs(runner)
        self.has_max = hasattr(runner, self.max_attr)
        self.dicts = _graph_dicts(runner)

    @property
    def sizes(self): return list(getattr(self.runner, self.sizes_attr))

    def save(self):
        return self.sizes, [dict(d) for d in self.dicts], getattr(self.runner, self.max_attr, 0)

    def load(self, saved):
        sizes, dicts, max_size = saved
        setattr(self.runner, self.sizes_attr, list(sizes))
        for live, old in zip(self.dicts, dicts): live.clear(); live.update(old)
        if self.has_max: setattr(self.runner, self.max_attr, max_size)

    def set_sizes(self, sizes):
        setattr(self.runner, self.sizes_attr, sorted(sizes))
        if self.has_max: setattr(self.runner, self.max_attr, max(sizes, default=0))

    def capture(self, chosen, merge_with, witness):
        """Capture `chosen`, then expose `merge_with | chosen` as the live sizes."""
        if chosen:
            setattr(self.runner, self.sizes_attr, list(chosen))
            with witness.capture():
                self.runner.capture()
        self.set_sizes(set(merge_with) | set(chosen))
        _sync(self.runner)

    def drop(self, sizes):
        for d in self.dicts:
            for key in [k for k in list(d) if _bs_of_key(k) in sizes]: d.pop(key, None)
        self.set_sizes([s for s in self.sizes if s not in sizes])


def _pick(sizes, wanted):
    return [s for s in sizes if wanted is None or s in wanted]


def _wanted(spec):
    return None if spec is None else {int(s) for s in spec}


def _failed(chosen, exc):
    finding = F.finding("rebuild_failed", f"{chosen}: {type(exc).__name__}: {exc}", "every size captured")
    return F.not_ok(f"recapture: {type(exc).__name__}: {exc}", [finding], captured=[])


class Recapture:
    def __init__(self):
        self.live = {}

    def run(self, runners, txn, journal, witness, sizes=None):
        """Recapture every graph phase in `runners` ({"decode": r, "prefill": r}).
        `sizes` is {phase: [sizes]}; a phase missing from it recaptures every size."""
        phases = {name: _Phase(r) for name, r in runners.items()
                  if r is not None and _attrs(r) and getattr(r, _attrs(r)[0])}
        if not phases: return F.ok(skipped="this worker runs no CUDA graphs", captured=[], seconds=0.0)
        if txn in self.live or not journal.marks or journal.marks[-1][0] != txn:
            return F.not_ok(f"cannot recapture {txn}: already recaptured or not newest")
        sizes = sizes or {}
        started, saved, entry = time.perf_counter(), {}, {}

        def restore():
            for name, old in saved.items(): phases[name].load(old)
        for name, phase in phases.items():
            old_sizes, wanted = phase.sizes, _wanted(sizes.get(name))
            saved[name] = phase.save()
            chosen, left = _pick(old_sizes, wanted), [s for s in old_sizes if wanted is not None and s not in wanted]
            for d in phase.dicts: d.clear()
            try:
                phase.capture(chosen, (), witness)
            except Exception as exc:
                restore()
                _sync(phase.runner)
                return _failed(chosen, exc)
            entry[name] = {"old": old_sizes, "left": left, "captured": chosen}
        journal.record_call(restore, f"R1 graphs of {txn}")
        self.live[txn] = entry
        journal.record_call(lambda: self.live.pop(txn, None), f"R1 state of {txn}")
        out = {"captured": entry.get("decode", {}).get("captured", []), "eager": entry.get("decode", {}).get("left", []),
               "graphs": sum(len(phases[n].dicts[0]) for n in phases), "seconds": round(time.perf_counter() - started, 6)}
        if "prefill" in entry:
            out.update(prefill_captured=entry["prefill"]["captured"], prefill_eager=entry["prefill"]["left"])
        return F.ok(**out)

    def extend(self, runners, txn, journal, witness, sizes=None, extend_id=None):
        """Capture more of the sizes `run` left eager. `sizes` is {phase: [sizes] | None};
        None extends every phase fully, and a phase missing from a given `sizes` is not extended."""
        entry = self.live.get(txn)
        if entry is None or not journal.marks or journal.marks[-1][0] != txn: return F.not_ok(f"cannot extend recapture for {txn}")
        entry.pop("extend", None)
        started, done, prev = time.perf_counter(), {}, {}
        phases = {n: _Phase(runners[n]) for n in PHASES if n in entry and runners.get(n) is not None}

        def unextend():
            for name, chosen in done.items():
                phases[name].drop(set(chosen))
                entry[name]["left"] = [s for s in entry[name]["old"] if s not in phases[name].sizes]
        for name, phase in phases.items():
            if sizes is not None and name not in sizes: continue
            chosen = _pick(entry[name]["left"], _wanted(sizes.get(name) if sizes else None))
            prev[name] = phase.save()
            try:
                phase.capture(chosen, prev[name][0], witness)
            except Exception as exc:
                for n, old in prev.items(): phases[n].load(old)
                for n, ch in done.items(): entry[n]["left"] = sorted(set(entry[n]["left"]) | set(ch))
                _sync(phase.runner)
                return _failed(chosen, exc)
            entry[name]["left"] = [s for s in entry[name]["left"] if s not in chosen]
            done[name] = chosen
        journal.record_call(unextend, f"R1 extend of {txn}")
        if extend_id is not None: entry["extend"] = (extend_id, journal.entries[-1], unextend)
        out = {"captured": done.get("decode", []), "eager": entry.get("decode", {}).get("left", []),
               "seconds": round(time.perf_counter() - started, 6)}
        if "prefill" in entry: out.update(prefill_captured=done.get("prefill", []), prefill_eager=entry["prefill"]["left"])
        return F.ok(**out)

    def drop_extend(self, txn, journal, extend_id):
        last = (self.live.get(txn) or {}).get("extend")
        if last is None or last[0] != extend_id: return F.ok(dropped=False)
        _, jentry, unextend = self.live[txn].pop("extend")
        if not journal.entries or journal.entries[-1] is not jentry: return F.not_ok(f"extend {extend_id} of {txn} is no longer the newest entry")
        journal.entries.pop(); unextend()
        return F.ok(dropped=True)


def runners_of(model_runner):
    """{"decode": runner, "prefill": runner} of one SGLang ModelRunner; either may be None."""
    decode = getattr(model_runner, "graph_runner", None) or getattr(model_runner, "decode_cuda_graph_runner", None)
    return {"decode": decode, "prefill": getattr(model_runner, "prefill_cuda_graph_runner", None)}


def phase_sizes(info):
    """Per-phase sizes from an RPC payload: `sizes` holds decode batch sizes and `prefill_sizes`
    prefill token counts. Returns None when neither is given."""
    if info.get("sizes") is None and info.get("prefill_sizes") is None: return None
    return {k: info[v] for k, v in (("decode", "sizes"), ("prefill", "prefill_sizes")) if info.get(v) is not None}


def recapture(state_holder, runners, txn, journal, witness, sizes=None):
    return state_holder.run(runners, txn, journal, witness, sizes=sizes)
