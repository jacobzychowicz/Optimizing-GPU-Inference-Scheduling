"""A Python backend with no GPU or PyTorch: sleeps for the job's size. Used by tests and
the release smoke test to check that the packaged app runs Python backends live."""

import sys
import time


def load(config):
    return {"ms_per_token": float(config.get("ms_per_token", 1)), "python": sys.executable}


def infer(state, job):
    time.sleep(state["ms_per_token"] * float((job.get("input") or {}).get("max_tokens", 1)) / 1000.0)
