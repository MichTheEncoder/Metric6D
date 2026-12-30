"""Warm inference calls before serving images."""

import warnings

import torch


def warmup_forward(forward, *args, compile_model=False, max_batch=None, **kwargs):
    """Return the warmed callable and its output. Only the leading batch dimension may vary."""
    # Populate model caches (notably rotary embeddings) outside the compiled graph.
    output = forward(*args, **kwargs)
    if not compile_model:
        return forward, output
    try:
        if max_batch is not None:
            for tensor in (*args, *kwargs.values()):
                if isinstance(tensor, torch.Tensor):
                    torch._dynamo.mark_dynamic(tensor, 0, min=2, max=max_batch)
        compiled = torch.compile(forward, mode="default", fullgraph=True)
        return compiled, compiled(*args, **kwargs)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        warnings.warn(f"Could not compile {forward.__qualname__}, using eager execution: {exc}", RuntimeWarning)
        return forward, output
