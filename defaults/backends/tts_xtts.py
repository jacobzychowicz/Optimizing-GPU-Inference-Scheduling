"""Real voice-cloning text-to-speech on the GPU with Coqui XTTS-v2.

Used by defaults/models/xtts.json. On the GPU machine:

    sudo apt install ffmpeg
    pip install torch torchaudio "coqui-tts[codec]" six "transformers>=4.57,<5"     (a CUDA build of torch)

XTTS-v2 is released under the Coqui Public Model License (non-commercial). Read it
at https://coqui.ai/cpml and set "agree_to_cpml": true in the model's config (or
COQUI_TOS_AGREED=1 in the environment) to confirm you accept it. The model
(about 2 GB) downloads on first use.

config:
  model          Coqui model name (default tts_models/multilingual/multi-dataset/xtts_v2)
  speaker_wav    path on the GPU machine to a 3-15 s reference clip to clone; if not set,
                 the built-in speaker below is used
  speaker        built-in XTTS speaker (default "Ana Florence")
  language       default "en"
  device         default "cuda"
"""

import os
import time


def _require(module, package):
    import importlib.util
    import sys

    if importlib.util.find_spec(module) is None:
        raise RuntimeError(
            f"XTTS needs {package}, which is not installed for {sys.executable}. "
            f"Install everything it needs with: {sys.executable} -m pip install torch torchaudio \"coqui-tts[codec]\" six \"transformers>=4.57,<5\" "
            "(and FFmpeg for torchcodec: sudo apt install ffmpeg)"
        )


def _check_transformers():
    """coqui-tts asks for transformers>=4.57 with no upper bound, but XTTS breaks on 5.x
    ('NoneType' object has no attribute 'get_seq_length' during generation)."""
    import sys
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("transformers")
    except PackageNotFoundError:
        return
    if int(installed.split(".")[0]) >= 5:
        raise RuntimeError(
            f"XTTS doesn't work with transformers {installed} (5.x changed its generation cache). "
            f'Install the 4.57 series: {sys.executable} -m pip install "transformers>=4.57,<5"'
        )


def load(config):
    if config.get("agree_to_cpml"):
        os.environ["COQUI_TOS_AGREED"] = "1"
    if os.environ.get("COQUI_TOS_AGREED") != "1":
        raise RuntimeError(
            "XTTS-v2 needs you to accept the Coqui Public Model License (https://coqui.ai/cpml). "
            "In the app, press Run and accept it when asked. On the command line, add --accept-cpml. "
            '(Or set "agree_to_cpml": true in the model config, or COQUI_TOS_AGREED=1 on the GPU machine.)'
        )
    _require("torch", "torch")
    _require("torchaudio", "torchaudio (install it together with torch so the versions match: pip install torch torchaudio)")
    _require("TTS", "coqui-tts")
    _require("torchcodec", "torchcodec (with FFmpeg: sudo apt install ffmpeg, then pip install \"coqui-tts[codec]\")")
    _check_transformers()
    import torch
    from TTS.api import TTS

    device = config.get("device", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        if torch.version.cuda is None:
            raise RuntimeError(f"PyTorch {torch.__version__} is a CPU-only build. Install a CUDA build from "
                               "https://pytorch.org/get-started/locally/.")
        raise RuntimeError(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) can't see a CUDA GPU. "
                           "Check that nvidia-smi works and the driver supports this CUDA version.")
    tts = TTS(config.get("model", "tts_models/multilingual/multi-dataset/xtts_v2")).to(device)
    voice = {"language": config.get("language", "en")}
    if config.get("speaker_wav"):
        voice["speaker_wav"] = os.path.expanduser(config["speaker_wav"])
    else:
        voice["speaker"] = config.get("speaker", "Ana Florence")
    return {"torch": torch, "tts": tts, "voice": voice, "device": device}


def _sync(state):
    if state["device"].startswith("cuda"):
        state["torch"].cuda.synchronize()


def warmup(state):
    for text in ("Warming up.", "This is a slightly longer sentence to warm up the voice model."):
        state["tts"].tts(text=text, **state["voice"])
    _sync(state)


def infer(state, job):
    text = (job.get("input") or {}).get("text") or ""
    started = time.perf_counter()
    audio = state["tts"].tts(text=text, **state["voice"])
    _sync(state)
    return {"seconds": time.perf_counter() - started, "samples": len(audio)}


def close(state):
    if state["device"].startswith("cuda"):
        state["torch"].cuda.empty_cache()
