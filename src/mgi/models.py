"""Load Gemma 4 models onto Karl's cards.

E4B ("single"): the per layer embedding (PLE) table is about 5.6 GB and is only a lookup. It stays in
system RAM, and the unused vision and audio towers are dropped, leaving about 9 GB of weights on the GPU.

Do not replace this with device_map={"...embed_tokens_per_layer": "cpu"}. Accelerate treats "cpu" in a
mixed device_map as offload and copies the whole table to the GPU on every forward pass.
"""
import torch

from .paths import load_yaml


def text_model(model):
    """The decoder stack, for both the multimodal and text only classes."""
    return getattr(model.model, "language_model", model.model)


def place_single(model, device, table_on_gpu=False):
    tm = text_model(model)
    ple = getattr(tm, "embed_tokens_per_layer", None)
    if model.model is not tm:
        # Text only study. Drop the vision and audio parts: generate() takes its device from the model's first
        # parameter, which would otherwise be a vision weight sitting in RAM.
        for name, child in list(model.model.named_children()):
            if child is not tm:
                setattr(model.model, name, None)
    for module in [*tm.children(), model.lm_head]:
        if module is not ple or table_on_gpu:
            module.to(device)
    if ple is not None and not table_on_gpu:
        ple.to("cpu")
        ple.register_forward_pre_hook(lambda m, args: (args[0].to("cpu"), *args[1:]))
        ple.register_forward_hook(lambda m, args, out: out.to(device))
    return model.eval().requires_grad_(False)


def find_gpus(name):
    return [i for i in range(torch.cuda.device_count()) if name in torch.cuda.get_device_name(i)]


def load(key, gpu=None):
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    cfg = load_yaml("models.yaml")[key]
    tok = AutoTokenizer.from_pretrained(cfg["repo"], padding_side="left")
    if cfg["mode"] == "single":
        name = gpu or cfg["gpu"]
        ids = find_gpus(name)
        if not ids:
            raise SystemExit(f"No GPU matching '{name}'. Run scripts/check_setup.py.")
        model = AutoModelForMultimodalLM.from_pretrained(cfg["repo"], dtype=torch.bfloat16)
        # A card with over 20 GB free (the 3090 when idle) can hold the table too, which avoids a trip to RAM per token.
        roomy = torch.cuda.mem_get_info(ids[0])[0] > 20 * 2**30
        return place_single(model, f"cuda:{ids[0]}", table_on_gpu=roomy), tok

    mem = {i: f"{gb}GiB" for name, gb in cfg["max_memory_gb"].items() if name != "cpu" for i in find_gpus(name)}
    if not mem:
        raise SystemExit("No GPU found for the split model. Run scripts/check_setup.py.")
    mem["cpu"] = f"{cfg['max_memory_gb']['cpu']}GiB"
    model = AutoModelForMultimodalLM.from_pretrained(
        cfg["repo"], dtype=torch.bfloat16, device_map="auto", max_memory=mem
    )
    return model.eval().requires_grad_(False), tok
