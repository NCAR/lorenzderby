"""Running the optimizer runs of an experiment in parallel.

An experiment is a list of *jobs*. Each job seeds NumPy's global random state
itself, so the result of a job does not depend on which process runs it or in
what order, and an interrupted experiment can be resumed: jobs whose records
are already stored are skipped.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import time
from collections.abc import Callable, Sequence
from typing import Any

Job = tuple
Produced = list[tuple[str, tuple, dict[str, Any]]]

_WORKER: dict[str, Any] = {}


def _init_worker(func: Callable[[Any, Job], Produced], context: Any) -> None:
    """Remember the job function and its context in a worker process.

    Args:
        func: Function running one job.
        context: First argument passed to ``func`` with every job.
    """
    _WORKER["func"], _WORKER["context"] = func, context


def _work(job: Job) -> Produced:
    """Run one job in a worker process.

    Args:
        job: The job.

    Returns:
        The records the job produced.
    """
    return _WORKER["func"](_WORKER["context"], job)


def run_jobs(
    func: Callable[[Any, Job], Produced],
    context: Any,
    jobs: Sequence[Job],
    store: Callable[[Produced], None],
    *,
    n_proc: int | None = None,
    chunksize: int = 1,
    label: str = "runs",
    save: Callable[[], None] | None = None,
    save_every: float = 300.0,
) -> None:
    """Run jobs on a pool of processes, handing their records to ``store``.

    Jobs are shuffled (reproducibly) so that long and short ones are mixed.

    Args:
        func: Module-level function ``func(context, job)`` returning a list of
            ``(group, key, record)`` tuples.
        context: Picklable object passed to ``func`` with every job, typically
            the experiment's settings.
        jobs: The jobs to run.
        store: Called in the parent process with the records of each finished
            job.
        n_proc: Number of processes; all cores by default. With 1 the jobs run
            in the calling process.
        chunksize: Jobs handed to a process at a time.
        label: What a job is called in progress messages.
        save: Called every ``save_every`` seconds and once at the end, to write
            what has been collected so far.
        save_every: Seconds between calls of ``save``.
    """
    jobs = list(jobs)
    if not jobs:
        return
    n_proc = n_proc or os.cpu_count() or 1
    random.Random(0).shuffle(jobs)
    print(f"Running {len(jobs)} {label} on {n_proc} processes ...", flush=True)
    t0 = last_save = time.time()
    every = max(1, len(jobs) // 20)

    def collect(results) -> None:
        """Store results as they arrive, reporting progress and saving."""
        nonlocal last_save
        for i, produced in enumerate(results, 1):
            store(produced)
            if i % every == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if save is not None and time.time() - last_save > save_every:
                save()
                last_save = time.time()

    if n_proc == 1:
        collect(func(context, job) for job in jobs)
    else:
        with mp.Pool(n_proc, initializer=_init_worker, initargs=(func, context)) as pool:
            collect(pool.imap_unordered(_work, jobs, chunksize))
    if save is not None:
        save()
