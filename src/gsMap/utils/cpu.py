"""CPU budget shared by spatial search and regression."""

import os


def available_cpu_count() -> int:
    """Bound concurrency by CPU affinity and any explicit Slurm task allocation."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    # Some allocations expose the node's assigned CPU count but not -c.
    # Neither value may expand the affinity mask of the current step.
    for key in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        limit = os.environ.get(key, "")
        if limit.isdigit() and int(limit) > 0:
            count = min(count, int(limit))
    return max(1, count)
