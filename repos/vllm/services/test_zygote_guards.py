"""The zygote's forksafe guards and its child's start order. Found on B200 (exp 010, Qwen3.5
TP2): every warm respawn spawned the engine core and the workers instead of forking them (62 s
instead of ~40 s), because vLLM's flash-linear-attention asks torch.cuda.get_device_name(0) at
import in the zygote-forked API server, and the zygote guarded only the capability."""
import os, sys, textwrap, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zygote

FAKE_CUDA = textwrap.dedent("""
    initialized = False
    def is_initialized():
        return initialized
    def _lazy_init():
        global initialized
        initialized = True
    def get_device_properties(device=None):
        _lazy_init()
        return types.SimpleNamespace(name="from CUDA")
    def get_device_name(device=None):          # torch: get_device_properties(device).name
        return get_device_properties(device).name
    def get_device_capability(device=None):
        _lazy_init()
        return (10, 0)
    def current_device():
        _lazy_init()
        return 0
""")


def fake_cuda():
    mod = types.ModuleType("fake_torch_cuda")
    mod.types = types
    exec(FAKE_CUDA, mod.__dict__)              # module globals, as torch.cuda's functions see them
    return mod


def test_guards_answer_get_device_name_without_initializing_cuda(monkeypatch):
    """Input: a torch.cuda stand-in whose get_device_name calls the module's
    get_device_properties, which initializes CUDA; install_guards with a probe that reports one
    B200. Action: get_device_name(0), as flash-linear-attention does at import. Expected:
    "NVIDIA B200" and CUDA still uninitialized; the report says the properties guard is
    installed. Pain point: a zygote-forked API server that initialized CUDA, so vLLM spawned
    every later process. Not: what a real GPU reports (the helper process does that)."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cuda = fake_cuda()
    rep = zygote.install_guards(cuda, probe=lambda: [{"name": "NVIDIA B200", "major": 10, "minor": 0}])
    assert cuda.get_device_name(0) == "NVIDIA B200"
    assert cuda.is_initialized() is False
    assert rep["installed"] is True and rep["properties"]["installed"] is True


def test_guards_step_aside_once_cuda_is_initialized(monkeypatch):
    """Input: the same stand-in, guards installed, then CUDA initialized by real work.
    Expected: get_device_name answers from CUDA again. Pain point: a guard that keeps answering
    stale probe values inside a worker that owns the GPU. Not: multi-GPU index mapping."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cuda = fake_cuda()
    zygote.install_guards(cuda, probe=lambda: [{"name": "NVIDIA B200", "major": 10, "minor": 0}])
    cuda._lazy_init()
    assert cuda.get_device_name(0) == "from CUDA"


def test_child_imports_the_host_after_taking_the_request_env_and_before_vllm(tmp_path):
    """Input: a forked `_child` with a request whose env sets RSIPOD_KERNEL_DIR and names a
    module in RSIPOD_ZYGOTE_CHILD_IMPORTS, and a stand-in vllm CLI main. Expected: the module
    imports first and sees the request's RSIPOD_KERNEL_DIR, then vLLM's main runs; exit 0.
    Pain point: a forked server that never loaded the lab host (no live channel), or loaded it
    with the zygote's environment (the wrong kernel folder). Not: a real `vllm serve`."""
    out = tmp_path / "order.txt"
    (tmp_path / "zyg_probe_host.py").write_text(
        f"import os\nopen({str(out)!r}, 'a').write('host ' + os.environ.get('RSIPOD_KERNEL_DIR', '-') + '\\n')\n")
    cli = types.ModuleType("vllm.entrypoints.cli.main")
    cli.main = lambda: open(str(out), "a").write("vllm main\n")
    for name in ("vllm", "vllm.entrypoints", "vllm.entrypoints.cli"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["vllm.entrypoints.cli.main"] = cli
    sys.path.insert(0, str(tmp_path))
    req = {"log": str(tmp_path / "child.log"), "cwd": str(tmp_path), "argv": ["vllm", "serve", "m"],
           "env": {"RSIPOD_KERNEL_DIR": str(tmp_path / "kdir-7"), zygote.CHILD_IMPORTS_ENV: "zyg_probe_host"}}
    try:
        pid = os.fork()
        if pid == 0:
            zygote._child(req, [])
        _, status = os.waitpid(pid, 0)
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("vllm.entrypoints.cli.main", None)
    assert os.waitstatus_to_exitcode(status) == 0, (tmp_path / "child.log").read_text()
    assert out.read_text().splitlines() == [f"host {tmp_path / 'kdir-7'}", "vllm main"]
