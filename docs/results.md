# Results: one-line retakes vs. long scripts

The headline numbers come from a real GPU; see [Live on an RTX 3080](#live-on-an-rtx-3080). The simulated sections show how the same comparison looks before any hardware is involved.

## The problem

A voice-cloning narration app (RecapVox) splits each script into one TTS request per sentence. When a creator pastes a long script, hundreds of requests reach the GPU at once. When another creator retakes a single line, they sit waiting for one short request. With first come, first served, that retake waits behind every sentence of every script ahead of it.

## Simulation (no GPU)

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

## Larger simulation: `narration-busy`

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

## Live on an RTX 3080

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
