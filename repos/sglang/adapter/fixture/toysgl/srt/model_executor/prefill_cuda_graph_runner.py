"""Prefill graphs per token count (sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py).

Built only when `cuda_graph_backend_prefill` is not `disabled`, as upstream. Shaped like the
upstream runner: sizes in `capture_num_tokens`, the largest in `max_num_tokens`, graphs in
`backend._graphs` keyed by a `ShapeKey` with a `size`. A batch pads up to the next captured
token count; a batch above `max_num_tokens` runs eagerly. Like the decode graphs, a captured
graph is a lookup table that keeps running the layer code live at capture time."""
from collections import namedtuple

from adapter.fixture.toysgl.srt.layers.layernorm import MODULUS
from adapter.fixture.toysgl.srt.model_executor import cuda_graph_runner as decode_graphs

ShapeKey = namedtuple("ShapeKey", "size variant_label", defaults=(None,))


class BreakableCudaGraphBackend:
    def __init__(self):
        self._graphs, self._outputs, self._capture_inputs = {}, {}, {}


class PrefillCudaGraphRunner:
    def __init__(self, model_runner):
        self.model_runner = model_runner
        self.capture_num_tokens = list(model_runner.server_args.get("prefill_capture_num_tokens", (4, 8, 16, 32)))
        self.max_num_tokens = max(self.capture_num_tokens)
        self.backend = BreakableCudaGraphBackend()
        self.capture()

    def capture(self):
        decode_graphs.is_capture_mode = True
        try:
            model = self.model_runner.model
            for num_tokens in reversed(self.capture_num_tokens):
                key = ShapeKey(num_tokens)
                self.backend._graphs[key] = [model.layers_forward(h) for h in range(MODULUS)]
                self.backend._outputs[key] = [0] * num_tokens
                self.backend._capture_inputs[key] = None
        finally:
            decode_graphs.is_capture_mode = False

    def can_run_graph(self, num_tokens):
        return bool(self.capture_num_tokens) and num_tokens <= self.max_num_tokens

    def replay(self, num_tokens):
        """The table of the smallest captured token count that fits `num_tokens`."""
        bucket = min(n for n in self.capture_num_tokens if n >= num_tokens)
        return self.backend._graphs[ShapeKey(bucket)]
