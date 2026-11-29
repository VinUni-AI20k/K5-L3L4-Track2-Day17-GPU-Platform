"""Section 1 speed-up floors per GPU class.  OWNER DECISION — tune after the reference runs.

Why per class: a T4 has fp16 tensor cores, so AMP + channels_last + batching should give a
large gain; a P100 has no tensor cores, so AMP barely helps; a big local RTX may already be
data-bound at baseline. Grading the same floor everywhere punishes the student for the GPU
they were given. These floors apply to INFERENCE img/s vs the student's own baseline.
"""


def infer_speedup_floor(gpu_name: str | None) -> float:
    # TODO(owner): replace these placeholders with floors measured on the reference runs.
    g = (gpu_name or "").lower()
    if "p100" in g:
        return 1.5
    if "t4" in g:
        return 3.0
    return 2.0


def train_speedup_floor(gpu_name: str | None) -> float:
    return 0.6 * infer_speedup_floor(gpu_name)
