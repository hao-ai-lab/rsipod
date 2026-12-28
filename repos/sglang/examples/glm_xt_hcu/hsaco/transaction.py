"""Synchronous unanimous vote at one scheduler gap. No reset, re-init, or unload."""

import uuid

from .bundle import LOADER, digest, key, read, require
from .runtime import enabled


def transact(lab, cmd, body):
    require(enabled(), "opt in at startup with HSACO_HOT=1")
    require(not lab.session.stack, "uninstall Python edits first")
    tx = uuid.uuid4().hex
    rollback = body["id"] if cmd == "rollback-hsaco" else None
    if cmd == "rollback-hsaco":
        require(rollback, "missing rollback transaction")
    new = None
    manifest = None
    if cmd == "swap-hsaco":
        new = key(body["sha256"])
        _, manifest = read(new)

    def job():
        nonlocal new
        request = dict(
            tx=tx,
            gap=lab.gaps[-1]["gap"],
            loader=digest(LOADER.read_bytes()),
            rollback=rollback,
            manifest=manifest,
        )
        log = []

        def vote(phase, active=None, stack=None):
            replies, errors = lab._fanout(
                "hsaco_phase", dict(request, phase=phase), timeout=lab.rpc_timeout
            )
            log.append(
                dict(
                    phase=phase,
                    replies=replies,
                    errors={str(k): str(v) for k, v in errors.items()},
                )
            )
            if errors or len(replies) != 16:
                lab.dirty = True
                raise RuntimeError("unknown HSACO outcome, no release")
            first = replies[0]
            for rank, r in replies.items():
                require(
                    r.get("ok")
                    and r.get("phase") == phase
                    and r.get("rank") == rank
                    and r.get("tx") == tx,
                    f"{phase} rank {rank}: {r}",
                )
                require(
                    all(
                        r[k] == first[k]
                        for k in (
                            "active",
                            "epoch",
                            "plan",
                            "base",
                            "base_device",
                            "stack",
                            "loader",
                        )
                    ),
                    "rank disagreement",
                )
                require(r["loader"] == request["loader"], "loader mismatch")
                if active is not None:
                    require(
                        r["active"] == active
                        and r["stack"] == stack
                        and r["epoch"] == request["epoch"],
                        "divergent hot state",
                    )
                if phase == "prepare":
                    require(
                        r["staged"] == new and r["manifest"] == manifest,
                        "staged identity",
                    )
                    if not rollback:
                        require(
                            len(r["occupancy"]) == 6 and min(r["occupancy"]) > 0,
                            "occupancy",
                        )
            return first

        try:
            before = vote("state")
        except Exception:
            lab.dirty = True
            raise
        old = before["active"]
        stack = before["stack"]
        if cmd == "hsaco-status":
            return dict(
                ok=True,
                active=old,
                base=before["base"],
                base_device=before["base_device"],
                stack=stack,
                epoch=before["epoch"],
                ranks=log,
            )
        if rollback:
            require(
                stack and stack[-1][0] == rollback,
                "rollback requires exact top transaction",
            )
            new = stack[-2][1] if len(stack) > 1 else before["base"]
        require(new and old != new, "no-op swap")
        after = stack[:-1] if rollback else [*stack, [tx, new]]
        request.update(old=old, new=new, epoch=before["epoch"])
        try:
            vote("prepare", old, stack)
            vote("commit", new, after)
            vote("state", new, after)
        except Exception as exc:
            if lab.dirty:
                raise
            try:
                vote("abort", old, stack)
                vote("state", old, stack)
                require(
                    all(
                        r["run_id"] == log[0]["replies"][rank]["run_id"]
                        for rank, r in log[-1]["replies"].items()
                    ),
                    "different rollback handle",
                )
            except Exception:
                lab.dirty = True
                raise
            return dict(
                ok=False,
                id=tx,
                outcome="aborted",
                active=old,
                error=str(exc),
                ranks=log,
            )
        return dict(
            ok=True,
            id=tx,
            outcome="rolled_back" if rollback else "committed",
            active=new,
            previous=old,
            stack=after,
            epoch=before["epoch"],
            ranks=log,
        )

    return lab.at_gap(job, reset=False)
