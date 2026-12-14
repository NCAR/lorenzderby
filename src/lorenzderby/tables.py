"""Writing and printing summary tables."""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from pathlib import Path


def write_csv(path: Path | str, rows: Sequence[Sequence]) -> Path:
    """Write rows to a CSV file, creating its directory if needed.

    Args:
        path: File to write.
        rows: The rows, the header first.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)
    return path


def print_rows(rows: Sequence[Sequence], keep: Callable[[Sequence], bool] | None = None) -> None:
    """Print rows as aligned columns.

    Args:
        rows: The rows, the header first.
        keep: If given, only rows for which it returns ``True`` are printed;
            the column widths still fit every row.
    """
    width = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        if keep is None or keep(r):
            print("  ".join(str(c).ljust(w) for c, w in zip(r, width, strict=True)))
