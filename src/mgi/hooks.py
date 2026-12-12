"""Read, swap and steer the residual stream, and record MoE expert choices.

Two facts about Gemma 4 E4B that change how you read results:

1. The last 18 of 42 layers (24 to 41) reuse keys and values from layers 22 and 23. Swapping the output of
   layer 23 or later at any token except the last CANNOT change the last token's prediction. A zero effect
   there is a property of the architecture and says nothing about MedGemma. See last_mixing_layer().
2. Every layer also gets a signal computed from the token embeddings. Swapping the residual stream does not
   swap that signal, so a swapped run still carries the host model's own per layer embeddings.
"""
from contextlib import contextmanager

import torch

from .models import text_model


def last_mixing_layer(model):
    """Last layer whose output at earlier tokens can still affect the final token."""
    cfg = text_model(model).config
    n, shared = cfg.num_hidden_layers, cfg.num_kv_shared_layers
    return (n - shared if shared else n) - 2


@contextmanager
def _hooks(handles):
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def capture(model, inputs, layers):
    """Residual stream after each layer: {layer: [batch, seq, hidden]} on CPU, plus logits."""
    out, stack = {}, text_model(model).layers
    handles = [
        stack[i].register_forward_hook(lambda m, a, o, i=i: out.__setitem__(i, o.detach().to("cpu", copy=True)))
        for i in layers
    ]
    with _hooks(handles):
        # logits_to_keep=0 keeps every position. Otherwise layers 24+ may only see the last token.
        logits = model(**inputs, use_cache=False, logits_to_keep=0).logits
    return out, logits


@torch.no_grad()
def capture_only(model, inputs, layers):
    """capture() without the logits, which take several GB of GPU memory on long texts."""
    out, stack = {}, text_model(model).layers
    handles = [
        stack[i].register_forward_hook(lambda m, a, o, i=i: out.__setitem__(i, o.detach().to("cpu", copy=True)))
        for i in layers
    ]
    with _hooks(handles):
        text_model(model)(**inputs, use_cache=False)
    return out


@contextmanager
def patch(model, layer, donor, positions=slice(None)):
    """Replace the residual stream after `layer` with another model's activations."""

    def hook(m, a, o):
        if o.shape[1] != donor.shape[1]:
            raise ValueError("patch() needs the full sequence: pass use_cache=False and logits_to_keep=0")
        o = o.clone()
        o[:, positions] = donor[:, positions].to(o.device, o.dtype)
        return o

    with _hooks([text_model(model).layers[layer].register_forward_hook(hook)]):
        yield


@contextmanager
def steer(model, layer, vector, scale=1.0):
    """Add scale * vector after `layer` at every token, including generated ones."""
    hook = lambda m, a, o: o + scale * vector.to(o.device, o.dtype)
    with _hooks([text_model(model).layers[layer].register_forward_hook(hook)]):
        yield


def random_like(vector, seed):
    """Random direction with the same length. The control for every steering result."""
    r = torch.randn(vector.shape, generator=torch.Generator().manual_seed(seed))
    return r / r.norm() * vector.float().norm().cpu()


@torch.no_grad()
def capture_experts(model, inputs):
    """26B only. Which experts each token used: {layer: [tokens, 8]}."""
    out = {}
    handles = [
        layer.router.register_forward_hook(lambda m, a, o, i=i: out.__setitem__(i, o[2].detach().to("cpu", copy=True)))
        for i, layer in enumerate(text_model(model).layers)
        if hasattr(layer, "router")
    ]
    if not handles:
        raise ValueError("This model has no experts. E4B is dense.")
    with _hooks(handles):
        model(**inputs, use_cache=False, logits_to_keep=0)
    return out
