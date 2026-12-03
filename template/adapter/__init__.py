"""Minimal onboarding skeleton for `repos/<new-engine>/adapter/__init__.py`.

When copied to `repos/<new-engine>/adapter/__init__.py`, importing this package puts
`<repo>/core` (or `RSIPOD_CORE` when set) on `sys.path` so `from kernel import ...`,
`import ray_participants`, and `import forksafe` resolve directly from the shared runtime in
`core/`.
"""
import os
import sys

# From repos/<new-engine>/adapter/__init__.py, four parent hops reach <repo>/.
# From template/adapter/__init__.py in-place, three parent hops reach <repo>/.
_HERE = os.path.dirname(os.path.realpath(__file__))
_CANDIDATES = (
    os.path.join(_HERE, "..", "..", "..", "core"),
    os.path.join(_HERE, "..", "..", "core"),
)
CORE_DIR = os.path.abspath(
    os.environ.get("RSIPOD_CORE")
    or next((candidate for candidate in _CANDIDATES if os.path.isdir(candidate)), _CANDIDATES[0])
)
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)
