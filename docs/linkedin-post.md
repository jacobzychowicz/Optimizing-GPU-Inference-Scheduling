# LinkedIn post draft

Every number is from the live RTX 3080 run in docs/results.md. Attach docs/images/live-charts.png (the clearest single picture) or docs/images/live-results.png (the app with its timeline). A short screen recording of a run in progress also works well.

---

Someone fixing one line of narration shouldn't have to wait behind another user's entire script.

While building RecapVox, a voice-cloning narration app, I ran into a scheduling problem. Each pasted script becomes one text-to-speech request per sentence, so a long script drops dozens of requests on the GPU at once. With first-come-first-served, a single-line retake from another user waits behind all of them.

So I built a tool to measure GPU scheduling policies on realistic traffic. It replays requests in a fast simulation or live on a real GPU, locally or on a server over SSH, and records who waited and how busy the GPU was.

On an RTX 3080 running XTTS-v2 voice cloning, a fair-share scheduler cut retake latency from 158 s to 6.2 s, about 25× faster. Script sentences finished 19% later, and throughput didn't change: the GPU did the same work in a different order.

What surprised me: average latency over all requests was almost identical (96.4 s vs 96.0 s). Judged by the average, the two policies looked the same, while one group of users waited 25× longer. Shortest-job-first had the best average of all and still left retakes waiting over a minute.

The simulator predicted 21× before I touched a GPU, which is what it's for: try a new policy in seconds, then confirm on hardware.

Code, desktop app, and full results are in the first comment.

#GPU #MachineLearning #Python #MLOps #SystemsEngineering

---

First comment:

Code and setup guide: https://github.com/jacobzychowicz/Optimizing-GPU-Inference-Scheduling
Full results and how to reproduce them: https://github.com/jacobzychowicz/Optimizing-GPU-Inference-Scheduling/blob/main/docs/results.md

---

Notes:
- If RecapVox should stay unnamed, use "a voice-cloning app I'm building".
- Links go in the first comment; LinkedIn shows posts without links in the body to more people.
- Only mention downloadable apps once a GitHub Release exists, so the links work.
