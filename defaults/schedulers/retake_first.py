"""Interactive work first, without starving long jobs: earliest deadline first.

Each kind of request gets a target finish time. Interactive work (a retake or an
interactive chat request: someone is waiting on it) should start within
RETAKE_SLO_MS of arriving; background work (a script segment or a batch request)
within SEGMENT_SLO_MS. The job with the earliest deadline (arrival + target) runs
next. A new interactive request beats background work that are not yet close to their own deadline,
but background work that has waited its full target beats new interactive requests, so neither side
can be starved.
"""

RETAKE_SLO_MS = 2000
SEGMENT_SLO_MS = 600000
OTHER_SLO_MS = 60000

# Interactive work (someone is waiting) gets the short target, background work the long one.
_SLO = {
    "retake": RETAKE_SLO_MS,
    "interactive": RETAKE_SLO_MS,
    "script_segment": SEGMENT_SLO_MS,
    "batch": SEGMENT_SLO_MS,
}


def select(ready, now_ms):
    """Return the job with the earliest deadline."""
    return min(
        ready,
        key=lambda job: (job["arrival_ms"] + _SLO.get(job.get("kind"), OTHER_SLO_MS), job["arrival_ms"], job["id"]),
    )
