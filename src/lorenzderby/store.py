"""Results files: one compressed NumPy archive per experiment.

An experiment produces *records*, one per optimizer run. A record is a flat
dictionary whose values are scalars (numbers, booleans, strings) or NumPy
arrays, and it is identified by a *key*, a tuple of the settings and the seed
of that run. Records are collected in *groups*; within a group every record
has the same fields.

In memory the results of an experiment are ``{group: {key: record}}``. On disk
they are a ``.npz`` archive (readable with :func:`numpy.load` without pickle)
holding, for each field of each group, one array with the runs along the first
axis:

``<group>/<field>``
    The field of every run, stacked. Arrays whose length differs between runs,
    such as RMSE histories, are padded at the end.

``<group>/<field>#len``
    Present for padded fields only: the true length of each run's array.

``__meta__``
    A JSON document with the format version, the experiment name, the settings
    the experiment was run with, and for each group the names of the key
    fields, the keys themselves (in the order of the first axis) and the kind
    of every field (``scalar``, ``array`` or ``ragged``).

The same metadata, without the keys, is written next to the archive as a
``.json`` file for reading by eye.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1

Results = dict[str, dict[tuple, dict[str, Any]]]


def _plain(value: Any) -> Any:
    """Convert a key component to a JSON-compatible Python value.

    Args:
        value: A number, string, boolean or ``None``, possibly a NumPy scalar.

    Returns:
        The equivalent built-in Python value.
    """
    if isinstance(value, np.generic):
        return value.item()
    return value


def _pack_field(values: list[Any]) -> tuple[str, np.ndarray, np.ndarray | None]:
    """Stack one field of every record of a group.

    Args:
        values: The field's value in every record, in key order.

    Returns:
        The kind of the field (``"scalar"``, ``"array"`` or ``"ragged"``), the
        stacked array, and for ragged fields the true lengths (else ``None``).
    """
    arrays = [np.asarray(v) for v in values]
    if all(a.ndim == 0 for a in arrays):
        return "scalar", np.array(arrays), None
    shapes = {a.shape for a in arrays}
    if len(shapes) == 1:
        return "array", np.stack(arrays), None
    if len({a.shape[1:] for a in arrays}) != 1:
        raise ValueError("arrays of a field may differ in length along their first axis only")
    lengths = np.array([len(a) for a in arrays])
    dtype = np.result_type(*[a.dtype for a in arrays])
    padded = np.zeros((len(arrays), lengths.max(), *arrays[0].shape[1:]), dtype=dtype)
    if np.issubdtype(dtype, np.floating):
        padded[:] = np.nan
    for i, a in enumerate(arrays):
        padded[i, : len(a)] = a
    return "ragged", padded, lengths


def save_results(
    path: Path | str,
    experiment: str,
    settings: dict,
    results: Results,
    key_fields: dict[str, tuple[str, ...]],
) -> Path:
    """Write the results of an experiment.

    Args:
        path: Archive to write; ``.npz`` is appended if missing. A ``.json``
            file with the readable metadata is written next to it.
        experiment: Name of the experiment.
        settings: The settings the experiment was run with (JSON-compatible).
        results: ``{group: {key: record}}``.
        key_fields: For each group, the names of the components of its keys.

    Returns:
        The path of the archive.
    """
    path = Path(path).with_suffix(".npz")
    arrays: dict[str, np.ndarray] = {}
    groups: dict[str, dict] = {}
    for group, records in results.items():
        if not records:
            continue
        keys = list(records)
        fields: dict[str, str] = {}
        for field in records[keys[0]]:
            kind, stacked, lengths = _pack_field([records[k][field] for k in keys])
            fields[field] = kind
            arrays[f"{group}/{field}"] = stacked
            if lengths is not None:
                arrays[f"{group}/{field}#len"] = lengths
        groups[group] = {
            "key_fields": list(key_fields[group]),
            "keys": [[_plain(c) for c in k] for k in keys],
            "fields": fields,
        }
    meta = {
        "format": FORMAT_VERSION,
        "experiment": experiment,
        "settings": settings,
        "groups": groups,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, __meta__=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)
    readable = {
        **{k: meta[k] for k in ("format", "experiment", "settings")},
        "groups": {
            g: {
                "key_fields": info["key_fields"],
                "runs": len(info["keys"]),
                "fields": info["fields"],
            }
            for g, info in groups.items()
        },
    }
    path.with_suffix(".json").write_text(json.dumps(readable, indent=2) + "\n")
    return path


def load_results(path: Path | str) -> tuple[dict, Results]:
    """Read the results of an experiment.

    Args:
        path: Archive written by :func:`save_results`; ``.npz`` is appended if
            missing.

    Returns:
        The metadata (see the module description) and the results as
        ``{group: {key: record}}``. Scalars come back as built-in Python
        values, arrays with their true lengths.

    Raises:
        ValueError: If the archive was written in a newer format.
    """
    path = Path(path).with_suffix(".npz")
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["__meta__"]))
        if meta["format"] > FORMAT_VERSION:
            raise ValueError(f"{path} uses results format {meta['format']}, newer than supported")
        results: Results = {}
        for group, info in meta["groups"].items():
            keys = [tuple(k) for k in info["keys"]]
            records: list[dict[str, Any]] = [{} for _ in keys]
            for field, kind in info["fields"].items():
                stacked = archive[f"{group}/{field}"]
                if kind == "scalar":
                    for rec, value in zip(records, stacked.tolist(), strict=True):
                        rec[field] = value
                elif kind == "array":
                    for rec, value in zip(records, stacked, strict=True):
                        rec[field] = value
                else:
                    lengths = archive[f"{group}/{field}#len"]
                    for rec, value, n in zip(records, stacked, lengths, strict=True):
                        rec[field] = value[:n]
            results[group] = dict(zip(keys, records, strict=True))
    return meta, results


def results_path(results_dir: Path | str, experiment: str) -> Path:
    """Return where the results archive of an experiment is kept.

    Args:
        results_dir: The results directory.
        experiment: Name of the experiment.

    Returns:
        ``<results_dir>/<experiment>_runs.npz``.
    """
    return Path(results_dir) / f"{experiment}_runs.npz"
