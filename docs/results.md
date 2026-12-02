# Results: interactive vs. batch requests on a shared GPU

Two live runs on one NVIDIA RTX 3080, with the same question: when a big batch job and people waiting on single requests share a GPU, which scheduling policy is fair to the people waiting, and what does it cost?

- [Language model on an RTX 3080](#language-model-on-an-rtx-3080): Qwen2.5-1.5B-Instruct, chat requests vs. batch generation jobs.
- [Voice cloning live on an RTX 3080](#voice-cloning-live-on-an-rtx-3080): Coqui XTTS-v2, one-line retakes vs. full scripts.
- The simulated sections show how the voice-cloning comparison looks before any hardware is involved.

## Language model on an RTX 3080

Qwen2.5-1.5B-Instruct (fp16, Hugging Face transformers) on an RTX 3080 (10 GB) in an Ubuntu server, driven from a Windows laptop over SSH. Each request generates exactly its `max_tokens`, greedy, so runs are repeatable. Two users each submit a batch job at once (59 requests in total, median 99 tokens); four other users send 20 chat requests (median 40 tokens) spread over the run. Each scheduler ran the workload 3 times; the numbers are averages.

The workload's arrival times come from the calibrated model, so the chat requests land across the whole run rather than all at the start:

```
python -m gpu_bench chat-batch fifo --model llm --live --host gpu-box --save     # short run to measure the GPU
python -m gpu_bench calibrate 1 --save                                           # fit: -6.3 ms + 18.292 ms per token, R² 0.999
python -m gpu_bench generate chat-3080 --preset chat --model llm-calibrated
python -m gpu_bench chat-3080 fifo fair_share retake_first shortest_predicted --model llm --live --repeat 3 --host gpu-box --save
```

| scheduler | interactive mean | interactive p95 | batch mean | batch p95 | all requests | req/s | GPU busy | peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fifo | 71.9 s | 109.8 s | 62.1 s | 113.5 s | 64.6 s | 0.552 | 41% | 3.7 GB |
| **fair_share** | **2.41 s** | **4.7 s** | 70.6 s | 127.1 s | 53.3 s | 0.562 | 42% | 3.7 GB |
| **retake_first** | **2.18 s** | **3.7 s** | 68.3 s | 123.6 s | 51.5 s | 0.576 | 43% | 3.7 GB |
| shortest_predicted | 2.15 s | 3.2 s | 50.7 s | 129.0 s | 38.4 s | 0.573 | 43% | 3.7 GB |

![Latency by scheduler for the language model](images/llm-charts.png)

Same run with FIFO left out, to compare the other three up close. Every chat request finished within 5 s under all three. Shortest-job-first has the fastest typical chat request (median 1.9 s vs 2.2–2.5 s) but the slowest single one (4.9 s), because a chat request that asks for more tokens can be passed over by shorter work. Fair share and earliest-deadline-first keep every request under about 4 s. (Curves show the last of the 3 repeats.)

![The same chart without FIFO](images/llm-charts-no-fifo.png)

- **Chat requests: 71.9 s with FIFO, 2.4 s with fair share (30×).** Under fair share a chat request waits about 1.6 s on average, roughly the remainder of the generation already running, then takes under a second of its own.
- **Batch work pays 10–14%** (62.1 s to 68–71 s on average), and throughput stays at 0.55–0.58 requests per second.
- **Shortest-job-first does well here** because chat requests really are shorter than batch requests. It has the best overall average (38.4 s) and still the worst batch p95 (129 s): the longest generations keep getting pushed back. Compare the voice-cloning run below, where interactive requests aren't shorter and it fails them.
- **Repeatable:** the mean latency varied by 0.2 to 1.4 s across the 3 repeats.

**Simulation vs. reality.** The simulator was calibrated on the short `chat-batch` run only, then asked to predict this different workload:

| scheduler | interactive: live | simulated | all requests: live | simulated | error |
| --- | ---: | ---: | ---: | ---: | ---: |
| fifo | 71.9 s | 67.7 s | 64.6 s | 62.0 s | -4.0% |
| fair_share | 2.41 s | 2.22 s | 53.3 s | 52.2 s | -2.2% |
| retake_first | 2.18 s | 2.33 s | 51.5 s | 52.2 s | +1.3% |
| shortest_predicted | 2.15 s | 1.89 s | 38.4 s | 38.8 s | +1.0% |

It got the overall mean within 1–4% for every scheduler and predicted a 30.5× improvement for chat requests (measured: 29.8×). That's what the simulator is for: try a policy in milliseconds, then confirm it on hardware.


## Voice cloning: the problem

A voice-cloning narration app splits each script into one TTS request per sentence. When a creator pastes a long script, hundreds of requests reach the GPU at once. When another creator retakes a single line, they sit waiting for one short request. With first come, first served, that retake waits behind every sentence of every script ahead of it.

## Voice cloning: simulation (no GPU)

`narration-small`: 2 users submit scripts (70 sentences total), and a third user makes 8 single-line retakes while the scripts are being voiced. The model is `example-tts` (40 ms + 3 ms per character).

```
python -m gpu_bench narration-small fifo shortest_predicted fair_share retake_first
```

| scheduler | retake mean | retake p95 | script segment mean | all requests mean |
| --- | ---: | ---: | ---: | ---: |
| fifo | 13.8 s | 17.9 s | 10.7 s | 11.0 s |
| shortest_predicted | 4.4 s | 16.8 s | 9.2 s | 8.7 s |
| **fair_share** | **0.65 s** | **1.2 s** | 12.3 s | 11.1 s |
| **retake_first** | **0.61 s** | **0.9 s** | 12.3 s | 11.1 s |

- With `fair_share`, retakes finish **21× sooner** than with `fifo` (13.8 s → 0.65 s). Script segments finish 15% later on average, and throughput is unchanged: the GPU does the same work in a different order.
- `shortest_predicted` looks best on the overall average, but a retake's wait still swings from 0.4 s to 17 s, depending on whether a long sentence is ahead of it.
- `retake_first` (earliest deadline first) matches `fair_share` for retakes and still lets segments run once they near their own deadline, so neither side starves.

Throughput is identical by construction: scheduling is non-preemptive and the GPU is never idle while work is waiting, so every policy does the same total work. What changes is who waits.

![charts](images/charts.png)
![timeline: red = retakes](images/timeline.png)

## Voice cloning: larger simulation (`narration-busy`)

The same scenario at a more realistic size: 4 users, 2 of whom submit full scripts (389 sentences in total, about 2.5 minutes of GPU time), and 20 single-line retakes from the other two. The workload is generated with a fixed seed, so these commands reproduce the table exactly:

```
python -m gpu_bench generate narration-busy --users 4 --segments 100 300 --retakes 20
python -m gpu_bench narration-busy fifo shortest_predicted fair_share retake_first
```

| scheduler | retake mean | retake p95 | script segment mean | all requests mean |
| --- | ---: | ---: | ---: | ---: |
| fifo | 102.6 s | 150.0 s | 79.9 s | 81.0 s |
| shortest_predicted | 37.1 s | 127.5 s | 63.6 s | 62.3 s |
| **fair_share** | **0.83 s** | **1.3 s** | 85.9 s | 81.8 s |
| **retake_first** | **0.83 s** | **1.3 s** | 85.9 s | 81.8 s |

- `fair_share` cuts retake latency **123×** (102.6 s → 0.83 s). Script segments finish 7.6% later on average.
- The longer the queue, the bigger the gap: under `fifo` a retake's wait grows with the backlog, under `fair_share` it stays at about one request's service time.
- `shortest_predicted` again wins the overall average while leaving retakes waiting up to two minutes at p95.

These are simulated with the `example-tts` formula (40 ms + 3 ms per character), not measured on a GPU.

## Voice cloning live on an RTX 3080

The same `narration-small` workload, run for real: Coqui XTTS-v2 generating every sentence on an NVIDIA GeForce RTX 3080 (10 GB, driver 595.99) in an Ubuntu server, driven from a Windows 11 laptop over SSH. Each scheduler ran the workload 3 times, and the numbers are the averages.

```
python -m gpu_bench hosts add gpu-box you@your-server --python '~/gpu-bench-env/bin/python'
python -m gpu_bench narration-small fifo shortest_predicted fair_share retake_first priority aging \
    --model xtts --live --repeat 3 --host gpu-box --save --accept-cpml
```

| scheduler | retake mean | retake p95 | script sentence mean | all requests | req/s | GPU busy | peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fifo | 158.0 s | 183.7 s | 89.3 s | 96.4 s | 0.385 | 42% | 4.2 GB |
| **fair_share** | **6.2 s** | **9.5 s** | 106.2 s | 96.0 s | 0.397 | 43% | 3.8 GB |
| **retake_first** | **6.0 s** | **9.3 s** | 107.3 s | 96.9 s | 0.389 | 42% | 4.5 GB |
| priority | 6.1 s | 10.0 s | 108.6 s | 98.1 s | 0.387 | 42% | 4.5 GB |
| shortest_predicted | 79.2 s | 178.5 s | 76.7 s | 77.0 s | 0.386 | 42% | 4.5 GB |
| aging | 153.7 s | 178.4 s | 87.4 s | 94.2 s | 0.395 | 43% | 3.8 GB |

![Latency by scheduler on the RTX 3080](images/live-charts.png)
![The run in the desktop app, with a timeline of every request (red = retakes)](images/live-results.png)

What the numbers say:

- **Retakes: 158 s with FIFO, 6.2 s with fair share (25×).** Under fair share a retake waits for the sentence already on the GPU, plus any retakes that arrived at the same moment, then takes about 2.6 s to generate. Earliest-deadline-first (`retake_first`) and strict priority land in the same place.
- **The cost is 19% on script sentences** (89.3 s to 106.2 s on average). Throughput doesn't change (0.385 to 0.397 requests per second) because the GPU does the same work in a different order.
- **The overall average hides all of this.** FIFO and fair share average 96.4 s and 96.0 s over all requests. A dashboard showing mean latency would call them equal.
- **`shortest_predicted` wins the overall average** (77.0 s) but gives retakes no special treatment, so they still wait 79 s on average and up to 179 s.
- **`aging` behaves like FIFO here.** It adds one priority point per second of waiting, and with sentences taking a few seconds each, script sentences that have been queued since the start outrank a new retake within a few seconds. A slower aging rate would fix it.
- **The runs are repeatable.** The mean latency varied by 0.4 to 1.9 s across the 3 repeats, under 2%.
- **The GPU is only about 42% busy.** XTTS generates audio step by step for one request at a time, so the GPU often waits on Python and small kernel launches. Batching requests is the obvious next step.

**Simulation vs. reality.** The simulator predicted 21× for this workload; the GPU measured 25×. Both point the same way, but the absolute times differ a lot, because `narration-small` was generated for the fast `example-tts` formula (about 30 s of total work). On real XTTS the same 78 requests take about 200 s, so the retakes, which arrive in the first 25 s, land behind almost the entire backlog. To get arrival times that match the real model, calibrate from the live run (**Calibrate model...** in the app, or `python -m gpu_bench calibrate N --save`) and generate a new workload with that model:

```
python -m gpu_bench calibrate 1 --save
python -m gpu_bench generate narration-xtts --users 4 --segments 100 300 --retakes 20 --model xtts-calibrated
```
