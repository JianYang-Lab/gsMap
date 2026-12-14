"""CPU budget shared by spatial search and regression."""

import os


def available_cpu_count() -> int:
    """Bound concurrency by CPU affinity and any explicit Slurm task allocation."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    task_cpus = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if task_cpus.isdigit() and int(task_cpus) > 0:
        count = min(count, int(task_cpus))
    return max(1, count)
