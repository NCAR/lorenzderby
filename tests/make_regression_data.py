"""Write the fixtures of ``test_regression.py`` from the stored results.

Run from the repository root after the experiments have been run::

    python tests/make_regression_data.py

For each experiment a few cheap runs are copied from its results archive to
``tests/data/regression_<experiment>.npz``, and the jobs that produce them are
listed in ``tests/data/regression_jobs.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

from lorenzderby import store
from lorenzderby.experiments import get_experiment, load_results

DATA = Path(__file__).resolve().parent / "data"

#: A few quick runs of every experiment.
JOBS = {
    "fig5": [
        ("eki", "TEKI", 1.0, 3),
        ("eki", "UKI", 1.2, 5),
        ("lm", 4),
        ("grad", "SGD", 1.3e-3, 0.5, 2),
        ("grad", "Adam", 0.2, "exact", 9),
        ("grad", "AdamW", 0.4, "noise", 1),
    ],
    "fig6": [("eki", "UKI", 3), ("lm", 5), ("grad", "SGD", 1e-3, "exact", 2)],
    "lm_wide_step": [
        ("const", "relative", None, 3),
        ("const", "forward", 1.0, 5),
        ("const", "central", 4.0, 9),
        ("grid", "forward", 4.0, 2),
    ],
    "precond_sgd": [
        ("const", "jacobian", 8.0, None, 0.5, 0, 3),
        ("const", "random", 8.0, 0.125, 0.5, 1, 9),
        ("const", "whitened", 8.0, 1.0, 1.0, 1, 1),
        ("grid", "jacobian", 8.0, None, 0.5, 0, 5),
    ],
    "emulators": [
        ("const", "gp", 3, 0, "gn", 3),
        ("const", "linear", 5, 0, "gn", 5),
        ("const", "gp", 3, 0, "adam", 0),
        ("grid", "symmetric", 3, 0, "gn", 2),
    ],
    "lbfgs": [
        ("const", "scipy", "fd", 0.5, None, 0, 3),
        ("const", "fixed", "jacobian", 8.0, 0.5, 0, 5),
        ("const", "fixed", "fd", 0.125, 1.0, 0, 0),
        ("grid", "fixed", "jacobian", 12.0, 1.0, 0, 1),
    ],
    "shadowing": [
        ("const", "SGD", 1e-3, 3),
        ("const", "GN", 0.7, 5),
        ("const", "AdamW", 0.2, 0),
        ("grid", "GN-frozen", 0.5, 1),
    ],
    "eki_speedups": [
        ("TEKI", "pooled-total", 1, 8, 3),
        ("ETKI", "pooled", 3, 8, 1),
        ("ETKI", "local", 20, 4, 2),
        ("IEKF", "pooled", 4, 8, 0),
        ("UKI", "pooled-total", 3, 8, 5),
    ],
}


def records_of(name: str, job: tuple, results: dict) -> dict:
    """Return the stored records one job produces.

    Args:
        name: Name of the experiment.
        job: The job.
        results: The experiment's stored results.

    Returns:
        ``{(group, key): record}``.
    """
    if name in ("fig5", "fig6"):
        kind, *rest = job
        if kind == "eki":  # one record per ensemble size
            seed, head = rest[-1], tuple(rest[:-1])
            return {
                ("eki", k): r
                for k, r in results["eki"].items()
                if k[: len(head)] == head and k[-1] == seed
            }
        return {(kind, tuple(rest)): results[kind][tuple(rest)]}
    if name == "eki_speedups":
        return {("grid", tuple(job)): results["grid"][tuple(job)]}
    return {(job[0], tuple(job[1:])): results[job[0]][tuple(job[1:])]}


def main() -> None:
    """Write the fixtures."""
    DATA.mkdir(exist_ok=True)
    for name, jobs in JOBS.items():
        module = get_experiment(name)
        settings, results = load_results(name, "results")
        subset: store.Results = {group: {} for group in module.KEY_FIELDS}
        for job in jobs:
            for (group, key), record in records_of(name, job, results).items():
                subset[group][key] = record
        subset = {group: records for group, records in subset.items() if records}
        store.save_results(
            DATA / f"regression_{name}.npz",
            name,
            settings.raw,
            subset,
            {g: module.KEY_FIELDS[g] for g in subset},
        )
        (DATA / f"regression_{name}.json").unlink()
        print(name, {g: len(r) for g, r in subset.items()})
    (DATA / "regression_jobs.json").write_text(json.dumps(JOBS, indent=1) + "\n")


if __name__ == "__main__":
    main()
