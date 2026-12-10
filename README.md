# GPU Inference Scheduler

[![tests](https://github.com/jacobzychowicz/Optimizing-GPU-Inference-Scheduling/actions/workflows/tests.yml/badge.svg)](https://github.com/jacobzychowicz/Optimizing-GPU-Inference-Scheduling/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

When several people share one GPU, the order requests run in decides who waits. This tool replays realistic inference traffic through different scheduling policies and measures the result, either in a fast simulation or live on a real GPU, locally or on a server over SSH.

I've been interested in scheduling for a while: when many requests compete for one resource, the order they run in quietly decides who has a good experience and who doesn't. I ran into a concrete case of it while building a voice-cloning narration app. Each script is split into one text-to-speech request per sentence, so a single long script can put hundreds of requests on the GPU at once. When another user re-records one line, that request waits behind all of them under first-come-first-served. The same thing happens in any shared AI service: one user's batch job of long generations makes everyone else's quick question wait. So I tested both, a language model and a voice model, on the same GPU.

I wanted to optimize that, and to do it with measurements rather than guesses: which policy actually fixes the wait, what it costs everyone else, and whether a simulation can predict the answer before touching real hardware. This tool is how I found out.

## Results on an RTX 3080

Both runs used one NVIDIA RTX 3080 in a Linux server, driven from a Windows laptop over SSH. Every scheduler ran each workload 3 times, and the numbers are averages. "Interactive" means someone is waiting on that one request; "batch" means it's part of a big job someone submitted.

### Language model: Qwen2.5-1.5B-Instruct

Two users each submit a batch job (59 long generations in total, about 100 tokens each) while four other users send 20 short chat requests (about 40 tokens) spread over the run.

![Latency by scheduler for the language model on the RTX 3080](docs/images/llm-charts.png)

Same run with FIFO left out, to compare the other three up close. Every chat request finished within 5 s under all three. Shortest-job-first has the fastest typical chat request (median 1.9 s vs 2.2–2.5 s) but the slowest single one (4.9 s), because a chat request that asks for more tokens can be passed over by shorter work. Fair share and earliest-deadline-first keep every request under about 4 s. (Curves show the last of the 3 repeats.)

![The same chart without FIFO: chat-request latency for fair share, earliest deadline, and shortest-job-first](docs/images/llm-charts-no-fifo.png)

| scheduler | interactive latency | batch latency | all requests | throughput |
| --- | ---: | ---: | ---: | ---: |
| fifo | 71.9 s | 62.1 s | 64.6 s | 0.55 req/s |
| **fair_share** | **2.4 s** | 70.6 s | 53.3 s | 0.56 req/s |
| **retake_first** (earliest deadline) | **2.2 s** | 68.3 s | 51.5 s | 0.58 req/s |
| shortest_predicted | 2.2 s | 50.7 s | 38.4 s | 0.57 req/s |

Under FIFO, a chat request waited 72 s behind the batch jobs. Fair share brought that down to 2.4 s, 30× faster, with batch requests finishing 14% later and the same throughput. Shortest-job-first did even better on average here, because the chat requests really are the short ones.

### Voice cloning: Coqui XTTS-v2

Two users submit scripts (70 sentences in total) while a third makes 8 one-line retakes.

![Latency by scheduler and request kind for voice cloning on the RTX 3080](docs/images/live-charts.png)

| scheduler | retake latency | script sentence latency | all requests | throughput |
| --- | ---: | ---: | ---: | ---: |
| fifo | 158.0 s | 89.3 s | 96.4 s | 0.39 req/s |
| **fair_share** | **6.2 s** | 106.2 s | 96.0 s | 0.40 req/s |
| **retake_first** (earliest deadline) | **6.0 s** | 107.3 s | 96.9 s | 0.39 req/s |
| priority | 6.1 s | 108.6 s | 98.1 s | 0.39 req/s |
| shortest_predicted | 79.2 s | 76.7 s | 77.0 s | 0.39 req/s |
| aging | 153.7 s | 87.4 s | 94.2 s | 0.40 req/s |

Fair share cut a retake from 158 s to 6.2 s, about 25× faster, with script sentences finishing 19% later. Here the average over all requests barely moves (96.4 s vs 96.0 s), so a dashboard showing mean latency would call the two policies equal.

### What the two runs show

- **Fair share and earliest-deadline-first fixed the wait on both models**, 25–30× faster for the person waiting, at a 10–20% cost to batch work.
- **Throughput never changed.** The GPU does the same work in a different order; only who waits changes.
- **Shortest-job-first only works when "urgent" happens to mean "short".** On the language model, chat requests are shorter than batch ones, so it shone. On voice cloning, a retake is an ordinary sentence, and it left retakes waiting 79 s.
- **The simulator predicts the hardware.** Calibrated on one short live run (18.3 ms per generated token, R² 0.999), it predicted the full language-model comparison, a different workload, within 1–4% on overall latency for every scheduler, and the 30× gap itself.
- **The GPU was only about 42% busy** in both runs, because each model handles one request at a time. Batching requests is the next thing to measure.

![The desktop app after the voice-cloning run: per-scheduler table and a timeline of every request. Red bars are retakes.](docs/images/live-results.png)

Full numbers (p95, GPU use, memory, simulation vs. live) and how to reproduce each run are in [docs/results.md](docs/results.md).

## What it does

- Simulates a workload in milliseconds from a model's timing formula, and calibrates that formula from a real GPU run so simulations match your hardware.
- Replays arrivals in real time on a real model: a Hugging Face language model (Qwen2.5 by default), XTTS-v2 voice cloning, a PyTorch load generator, your own Python model, or your own model server in any language. It records GPU utilization and memory while it runs.
- Runs on any Linux GPU server over SSH with nothing installed there. Each run copies the code over, streams results back, and deletes its files. Key or password login.
- Generates traffic: batch jobs alongside interactive chat requests, narration bursts with retakes, or steady, bursty, and ramping request streams. Arrival times follow the chosen model's speed.
- Comes as a desktop app (Windows and Linux) with charts, a per-request timeline, run history, and CSV/JSON/PNG export, and as a command line with the same features.

Scheduling is non-preemptive and per request: whenever the GPU is free, the scheduler picks which waiting request runs next. A scheduler is one Python function, so trying a new policy takes a few lines.

## Setup

You need Python 3.10 or newer on the computer you run the app from (Python 3.8+ works for the command line alone). The real-model tests also need an NVIDIA GPU, on that computer or on a Linux server you can SSH into.

### 1. Install the app

**Windows (PowerShell)**

```powershell
git clone https://github.com/jacobzychowicz/Optimizing-GPU-Inference-Scheduling.git
cd Optimizing-GPU-Inference-Scheduling
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-gui.txt
python -m gpu_bench gui
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**Linux or macOS**

```bash
git clone https://github.com/jacobzychowicz/Optimizing-GPU-Inference-Scheduling.git
cd Optimizing-GPU-Inference-Scheduling
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gui.txt
python -m gpu_bench gui
```

On Ubuntu the window needs two system libraries: `sudo apt install libxcb-cursor0 libegl1`.

`requirements-gui.txt` installs PySide6 (the window), paramiko (password logins over SSH) and keyring (saving passwords in Windows Credential Manager, macOS Keychain or the Linux keyring). The command line works without any of them.

**Prebuilt apps.** The [Releases](https://github.com/jacobzychowicz/Optimizing-GPU-Inference-Scheduling/releases/latest) page has `GPU-Inference-Scheduler.exe` for Windows and a Linux binary for Ubuntu 20.04+ and similar. They need nothing installed and take the same commands as `python -m gpu_bench`, for example `GPU-Inference-Scheduler.exe hosts test gpu-box`.

### 2. Try a simulation

No GPU needed. Press **Run** in the window with `narration-small` selected, or in a terminal:

```
python -m gpu_bench narration-small fifo fair_share retake_first
```

You should see FIFO leave retakes waiting about 14 s and fair share cut that to under a second.

### 3. Prepare the GPU machine

This is the machine with the NVIDIA GPU: a Linux server you'll reach over SSH, or the computer you're on. Make sure the driver works:

```
nvidia-smi
```

It should list your GPU. If it doesn't, install the NVIDIA driver first (on Ubuntu: `sudo ubuntu-drivers install`, then reboot).

Then create a Python environment with PyTorch. On Linux, the standard `torch` package from pip already includes CUDA:

```bash
python3 -m venv ~/gpu-bench-env
~/gpu-bench-env/bin/pip install torch
~/gpu-bench-env/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `True` and your GPU's name. On Windows, pick the CUDA build at [pytorch.org](https://pytorch.org/get-started/locally/) instead, because the default Windows package is CPU only.

For the language model (`llm`, Qwen2.5-1.5B-Instruct), add Hugging Face transformers. The model is about 3 GB and fits on a 10 GB GPU:

```bash
~/gpu-bench-env/bin/pip install "transformers>=4.57,<5"
```

For the voice-cloning model (`xtts`), also install Coqui TTS and its audio dependencies:

```bash
sudo apt install ffmpeg
~/gpu-bench-env/bin/pip install torchaudio "coqui-tts[codec]" six "transformers>=4.57,<5"
```

Keep the `transformers` pin. XTTS doesn't work with transformers 5.x yet. Both models download the first time they run.

### 4. Connect to the server (skip if the GPU is on this computer)

Check that you can log in with plain SSH first, which also accepts the server's host key:

```
ssh you@your-server
```

Then, in the window, open **Run on → Manage hosts...**, add the server, and set **Python** to the environment from step 3, for example `~/gpu-bench-env/bin/python`. **Test connection** should list the GPU and show `torch: ... CUDA`. The same from a terminal:

```
python -m gpu_bench hosts add gpu-box you@your-server --python '~/gpu-bench-env/bin/python'
python -m gpu_bench hosts test gpu-box
```

The quotes keep your own shell from expanding `~`, so it means your home folder on the server.

For a password instead of an SSH key, add `--password` (asked each time) or `--password --save-password` (kept in your system's credential store). A non-standard port goes in the address, as `you@your-server:2222`. On Windows, SSH key logins use the OpenSSH client that ships with Windows 10 and 11 (Settings → Optional features if it's missing).

If the GPU is on the computer you're using, choose **This computer** instead. The app uses the Python it's running in, so install PyTorch into the `.venv` from step 1. The prebuilt apps don't contain PyTorch: they use the Python on your PATH, or the one you name in the `GPU_BENCH_PYTHON` environment variable.

### 5. Run on the GPU

In the window, choose your server under **Run on**, select **Live on GPU**, and set Repeats to 3.

1. Check the GPU does real work: workload `token-mix`, model `synthetic-gpu`, a few schedulers, **Run**. The **gpu busy %** column should be well above zero.
2. The language-model test: workload `chat-batch`, model `llm`, schedulers `fifo`, `fair_share`, `retake_first` and `shortest_predicted`. Two users submit batch jobs of long generations while four others send short chat requests. Each scheduler takes about 3 minutes on an RTX 3080.
3. The voice-cloning test: workload `narration-small`, model `xtts`, schedulers `fifo`, `fair_share` and `retake_first`. The first time, the app asks you to accept the [Coqui Public Model License](https://coqui.ai/cpml), which allows non-commercial use only. Each scheduler takes a few minutes on a mid-range GPU.

From a terminal:

```
python -m gpu_bench token-mix --model synthetic-gpu --live --repeat 3 --host gpu-box
python -m gpu_bench chat-batch fifo fair_share retake_first shortest_predicted --model llm --live --repeat 3 --host gpu-box --save
python -m gpu_bench narration-small fifo fair_share retake_first --model xtts --live --repeat 3 --host gpu-box --save --accept-cpml
```

Leave out `--host gpu-box` to run on this computer.

The sample workloads' arrival times assume each model's built-in timing guess. For timing that matches your GPU, calibrate from a live run, then generate a fresh workload with the calibrated model. Arrival times follow the model's speed, so interactive requests are spread across the whole run:

```
python -m gpu_bench history list
python -m gpu_bench calibrate 1 --save                       # saves llm-calibrated; prints how well it fits
python -m gpu_bench generate chat-mygpu --preset chat --model llm-calibrated
python -m gpu_bench chat-mygpu fifo fair_share retake_first shortest_predicted --model llm --live --repeat 3 --host gpu-box --save
```

Models listed as formula-only (`example-tts`, `example-llm`) or marked "template, no GPU work" (`example-worker`) only wait out each request's predicted time in a live run. The app labels those runs, because the GPU does nothing in them.

### If something goes wrong

The connection test and the run log say what's missing. The common cases:

| Message | Fix |
| --- | --- |
| `no NVIDIA GPU found` | The driver isn't installed or `nvidia-smi` isn't on the PATH. Runs still work, but GPU use isn't recorded. |
| `torch: not installed in ...` | The host's Python setting points at a Python without PyTorch. Set it to the environment from step 3. |
| `torch: ... CPU only` | Either the PyTorch package is a CPU-only build, or the driver is older than the CUDA version that PyTorch build needs. A live run prints which. |
| `XTTS needs ...` or `the LLM backend needs ...` | Install the named package into the Python shown in the message. The message includes the full command. |
| `XTTS doesn't work with transformers 5.x` | `pip install "transformers>=4.57,<5"` in that environment. |
| `Permission denied` / `Host key verification failed` | Log in once with plain `ssh you@your-server`, then try again. |
| `... sizes each request by input.max_tokens ...` | The workload and model don't match (text vs tokens). The message lists the models that fit. |

## Using it

**Desktop window.** Choose where to run, Simulate or Live on GPU, a workload, a model and the schedulers to compare, then press **Run**.

- **Results**: the comparison table, broken down by request kind when the workload has kinds (retake, script sentence), the best scheduler for each metric, and a timeline of every request (hover a bar for details). **Calibrate model...** fits the simulator to a live run.
- **Charts**: latency per scheduler and the latency distribution. **Save as PNG...** exports them.
- **Jobs**, **Log** and **History**: every request, live progress, and every past run, saved automatically. Results and history export to CSV or JSON.
- **New workload...** generates traffic. **Add file...** brings in your own workloads, models or schedulers.

**Command line.** `python -m gpu_bench` with no arguments opens a menu in the terminal. With arguments:

```
python -m gpu_bench list                          workloads, models, schedulers
python -m gpu_bench <workload> [scheduler ...]    compare schedulers on a workload
    -m NAME       model (default: the workload's own)
    -s A,B        only these schedulers
    --live        run on the GPU (default: simulate)
    --repeat N    live: average over N runs
    --host NAME   saved host, or user@host[:port]
    --save        keep in history
    --out FILE    write .json, or .csv summary
    --json        print the full result as JSON
python -m gpu_bench gpus [--host NAME]            GPUs, driver, PyTorch and CUDA
python -m gpu_bench hosts [list | add | remove | test]
python -m gpu_bench history [list | show N | export N FILE]
python -m gpu_bench generate NAME [--preset narration|chat|traffic] ...
python -m gpu_bench calibrate N [--save]          fit the simulator to live run N
```

A file path works anywhere a name does. Add `-h` to any command for all of its options.

## What's included

| | |
| --- | --- |
| Workloads | `chat-batch` (2 batch jobs of long generations and 20 chat requests from other users), `narration-small` (2 scripts and 8 retakes from other users), `mixed-lengths`, `priority-mix`, `token-mix` |
| Models | `llm` (real language model, Qwen2.5-1.5B-Instruct), `xtts` (real voice cloning, XTTS-v2), `synthetic-gpu` (PyTorch matrix multiplies sized to each request), `example-tts` and `example-llm` (timing formulas only), `example-worker` (template for your own model server) |
| Schedulers | `fifo`, `shortest_predicted`, `priority`, `aging` (priority grows while a request waits), `fair_share` (the user with the fewest waiting requests goes next), `retake_first` (earliest deadline first: interactive requests and retakes should start within 2 s, batch requests and script sentences within 10 min) |

Each run reports, per scheduler: mean and p95 latency (arrival to finish), mean wait, and requests per second, overall and for each kind of request. Live runs add GPU utilization, peak GPU memory, and the spread across repeats.

## Adding your own

Files in `~/.gpu_bench/workloads`, `models` or `schedulers` show up by name next to the built-in ones. That folder also holds saved hosts, run history, trusted server keys and settings (set `GPU_BENCH_HOME` to move it). Passwords are never stored there.

**A scheduler** is one function. It gets the waiting requests and the current time, and returns the one to run next. It shouldn't modify `ready`.

```python
def select(ready, now_ms):
    return min(ready, key=lambda job: job["arrival_ms"])
```

**A workload** is a list of requests with arrival times:

```json
{ "name": "my-load", "model": "example-tts",
  "jobs": [ { "id": "a", "arrival_ms": 0, "user": "alice", "kind": "retake", "priority": 2,
              "predicted_duration_ms": 400, "input": { "text": "One line to fix." } } ] }
```

`input` is what the model reads. `predicted_duration_ms` is the estimate a scheduler sees before the request runs. `priority` (higher runs first), `user` and `kind` are optional; schedulers can use them, and reports break latency down by `kind`. `generate` writes workloads for you.

**A model** has a timing formula for simulation and, optionally, a backend that runs requests for real:

```json
{ "name": "my-model",
  "runtime": { "base_ms": 30, "per_token_ms": 25, "token_field": "max_tokens" },
  "backend": { "type": "python", "module": "my_backend.py", "config": { "device": "cuda" } } }
```

The formula uses `per_token_ms` with `token_field`, or `per_character_ms` with `text_field`. There are two kinds of backend:

- `python`: a file defining `load(config)` and `infer(state, job)`, plus optional `warmup(state)` and `close(state)`. `infer` must wait for the GPU to finish, for example with `torch.cuda.synchronize()`. Start from `defaults/backends/torch_matmul.py`.
- `worker`: a long-running process in any language, such as `{"type": "worker", "command": ["python", "serve.py"], "cwd": "/srv/model"}`. It prints `{"ready": true}` once loaded, then answers each `{"job": {...}}` line with `{"ok": true}` or `{"error": "..."}`. Start from `defaults/backends/worker_example.py`.

Paths are relative to the model file. For SSH runs, relative backend files are copied to the server automatically; use an absolute `cwd` for code that already lives there.

## Development

```
python -m unittest discover tests
pip install pyinstaller -r requirements-gui.txt && python build.py    # builds the app for this OS into dist/
python docs/make_images.py [result.json]                             # regenerates the simulated-result images
```

PyInstaller can't cross-compile, so build each app on its own OS. The `release` workflow builds both on GitHub: run it from the Actions tab, or push a version tag (`git tag v1.2.0 && git push origin v1.2.0`) to publish a release with both apps attached. CI runs the tests on Windows and Linux, from Python 3.8 to 3.13, plus a job that drives live runs over SSH against a stand-in GPU.

Next on the list: batching and multiple concurrent requests per GPU, and preemptive policies.

## License

MIT. The models it can download have their own licenses: Qwen2.5-1.5B-Instruct is Apache 2.0, and XTTS-v2 is under the non-commercial [Coqui Public Model License](https://coqui.ai/cpml).
