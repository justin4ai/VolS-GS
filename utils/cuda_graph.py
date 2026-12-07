import torch


class GraphedFunction:
    def __init__(self, fn, warmup=3):
        self.fn = fn
        self.warmup = warmup
        self.graph = None

    def _capture(self, inputs):
        self.inputs = [t.detach().clone() for t in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(self.warmup):
                self.fn(*self.inputs)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self.fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, *inputs):
        if self.graph is None:
            self._capture(inputs)
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src)
        self.graph.replay()
        return self.outputs
