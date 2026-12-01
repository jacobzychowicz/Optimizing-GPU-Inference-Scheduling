"""A real language model on the GPU: Hugging Face transformers, one request at a time.

Used by defaults/models/llm.json. On the GPU machine:

    pip install torch "transformers>=4.57"      (a CUDA build of torch)

The default model is Qwen2.5-1.5B-Instruct (Apache 2.0, about 3 GB in fp16, fits in
10 GB of GPU memory). It downloads from Hugging Face on first use.

Each request generates exactly input.max_tokens new tokens from input.prompt, greedy,
so a request's cost depends only on its size and runs are repeatable.

config:
  model    Hugging Face model id (default Qwen/Qwen2.5-1.5B-Instruct)
  device   default "cuda"; "auto" picks cuda, then mps, then cpu if allow_cpu is set
  dtype    default float16 on a GPU, float32 on the CPU
  allow_cpu  let device "auto" fall back to the CPU (slow; for testing)
"""

import time


def _require(module, package):
    import importlib.util
    import sys

    if importlib.util.find_spec(module) is None:
        raise RuntimeError(
            f"the LLM backend needs {package}, which is not installed for {sys.executable}. "
            f'Install it with: {sys.executable} -m pip install torch "transformers>=4.57"'
        )


def _device(torch, config):
    device = config.get("device", "cuda")
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        if config.get("allow_cpu"):
            return "cpu"
        device = "cuda"
    if device.startswith("cuda") and not torch.cuda.is_available():
        if torch.version.cuda is None:
            raise RuntimeError(f"PyTorch {torch.__version__} is a CPU-only build. Install a CUDA build from "
                               "https://pytorch.org/get-started/locally/.")
        raise RuntimeError(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) can't see a CUDA GPU. "
                           "Check that nvidia-smi works and the driver supports this CUDA version.")
    return device


def load(config):
    _require("torch", "torch")
    _require("transformers", "transformers")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _device(torch, config)
    dtype = getattr(torch, config.get("dtype") or ("float32" if device == "cpu" else "float16"))
    name = config.get("model", "Qwen/Qwen2.5-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device)
    model.eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return {"torch": torch, "tokenizer": tokenizer, "model": model, "device": device, "pad": pad}


def _sync(state):
    torch = state["torch"]
    if state["device"].startswith("cuda"):
        torch.cuda.synchronize()
    elif state["device"] == "mps":
        torch.mps.synchronize()


def _generate(state, prompt, tokens):
    torch = state["torch"]
    inputs = state["tokenizer"](prompt, return_tensors="pt").to(state["device"])
    with torch.inference_mode():
        out = state["model"].generate(
            **inputs,
            max_new_tokens=tokens,
            min_new_tokens=tokens,  # exactly this many, so cost depends only on the request's size
            do_sample=False,
            pad_token_id=state["pad"],
        )
    _sync(state)
    return out.shape[-1] - inputs["input_ids"].shape[-1]


def warmup(state):
    _generate(state, "Hello", 8)


def infer(state, job):
    payload = job.get("input") or {}
    tokens = max(1, int(payload.get("max_tokens", 32)))
    started = time.perf_counter()
    generated = _generate(state, str(payload.get("prompt") or "Hello"), tokens)
    return {"tokens": generated, "seconds": time.perf_counter() - started}


def close(state):
    if state["device"].startswith("cuda"):
        state["torch"].cuda.empty_cache()
