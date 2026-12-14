"""Access to the reference code and data of Gjini et al. (2026).

The Lorenz-96 forward models, the test-problem data and the four ensemble
Kalman inversion algorithms are taken, unmodified, from the authors' Zenodo
archive (https://zenodo.org/records/20187444, ``rgjini/the-eki-race`` v0.1.1,
CC BY 4.0). Nothing from that archive is shipped with this package: the files
that are needed are downloaded the first time they are used, checked against
recorded SHA-256 digests, and imported from where they were saved.

The files are looked for, in order, in

1. the directory named by the environment variable
   ``LORENZDERBY_REFERENCE_DIR``;
2. ``the-eki-race`` in the current working directory, if it exists;
3. ``~/.cache/lorenzderby/the-eki-race``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import sys
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

ENV_VAR = "LORENZDERBY_REFERENCE_DIR"
ZENODO_ZIP = "https://zenodo.org/api/records/20187444/files/rgjini/the-eki-race-v0.1.1.zip/content"

#: SHA-256 digest of every file of the archive that this package uses.
SHA256 = {
    "main/EnsembleKalmanAlgorithms.py": (
        "8b3a05a194626480a685d2e9b51fb4822ff2f86b657f3b8d57c319fd10fb40a3"
    ),
    "main/l96/L96_const_model.py": (
        "5f643ce7aed1161fe1764e907a352a0b5c26d3998daf682748c401bfc9b83565"
    ),
    "main/l96/const/data/B.txt": "8119f033da01c70dd7412322c20af8872ea80ae227ee3abf9574c84b34a24e3b",
    "main/l96/const/data/R.txt": "46ac1f7685e52a4ac0ab545a41f21bacc18ebc5b54a2183a0e20ee575b1e4eec",
    "main/l96/const/data/ic_cov_sqrt.txt": (
        "d8392d56dde19025dc980632f81b6b4a58002fdb9619b0cbdc3d1584c63a583e"
    ),
    "main/l96/const/data/mu.txt": (
        "1172f4d42975e995e2f77f2a45be4ae4dee53abab767da906b8b027e0f28904a"
    ),
    "main/l96/const/data/x0.txt": (
        "82bb318c8f5861b1acf02ea6a3674d1bb3456d4def92a1085a4aecf1b5d97aac"
    ),
    "main/l96/const/data/y.txt": "0fca6e8c362dea88da8e19001c86ae99ff9f607615662ab0d9640609fcaef3d1",
    "main/l96/mL96_model.py": "9a88d68c1b8d0b68d14f63724c1080e9cf2ef6b20d3549b0d30a7f8b82755540",
    "main/l96/mp/data/B.txt": "0c7fb3c15e2cf7970732a72ec220cc5aaeb8d96423277c9a7dbb28608015802f",
    "main/l96/mp/data/R.txt": "5ce71ba096674000b4ef2a987596ab78aca0d035174ce2aa0eb1e0d83dcce7ae",
    "main/l96/mp/data/ic_cov_sqrt.txt": (
        "bc0d7bdc544f0240abac2286b530ac7ebc11a8a12689211bf7710b05df2c0123"
    ),
    "main/l96/mp/data/mu.txt": "bbbc006e0ba6d4fa76133e711e0db224e2a658ed30b95131bd3323e481f19ad5",
    "main/l96/mp/data/x0.txt": "d7a1e3b186d8bc469d418c875099b963a6ca8b5d8a2117be6b8e44d92b512de8",
    "main/l96/mp/data/y.txt": "f11dd63561d85c7ce3397743bc1fe9e0a86d1c1e4f1b946c7205926594f6be60",
}


class ReferenceCodeError(RuntimeError):
    """The reference code is missing, incomplete or does not match its digests."""


def reference_dir() -> Path:
    """Return the directory that holds, or will hold, the reference code.

    Returns:
        The directory chosen by the search order in the module description. It
        need not exist yet.
    """
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser()
    local = Path.cwd() / "the-eki-race"
    if local.exists():
        return local
    return Path.home() / ".cache" / "lorenzderby" / "the-eki-race"


def _digest(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        The hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path | None = None) -> Path:
    """Check that every needed file is present and matches its recorded digest.

    Args:
        root: Directory holding the reference code. Defaults to
            :func:`reference_dir`.

    Returns:
        The directory that was checked.

    Raises:
        ReferenceCodeError: If a file is missing or has been altered.
    """
    root = reference_dir() if root is None else Path(root)
    for rel, expected in SHA256.items():
        path = root / rel
        if not path.is_file():
            raise ReferenceCodeError(f"reference file missing: {path}")
        if _digest(path) != expected:
            raise ReferenceCodeError(
                f"reference file {path} does not match its recorded SHA-256 digest; "
                "delete the directory to download a fresh copy"
            )
    return root


def fetch(root: Path | None = None, *, quiet: bool = False) -> Path:
    """Download the needed files of the Zenodo archive if they are not there yet.

    Files that already exist are left alone. Every file is verified with
    :func:`verify` before the function returns.

    Args:
        root: Directory to hold the reference code. Defaults to
            :func:`reference_dir`.
        quiet: Do not print a message before downloading.

    Returns:
        The directory holding the verified reference code.

    Raises:
        ReferenceCodeError: If the downloaded files do not match their digests.
    """
    root = reference_dir() if root is None else Path(root)
    if not all((root / rel).is_file() for rel in SHA256):
        if not quiet:
            print(f"Downloading the-eki-race v0.1.1 from Zenodo into {root} ...", flush=True)
        blob = urllib.request.urlopen(ZENODO_ZIP, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for name in archive.namelist():
                rel = name.split("/", 1)[1] if "/" in name else ""
                if rel in SHA256 and not (root / rel).exists():
                    out = root / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(archive.read(name))
    return verify(root)


def _import_file(name: str, path: Path) -> ModuleType:
    """Import one file of the reference code as a module.

    Args:
        name: Name to register the module under in :data:`sys.modules`.
        path: The Python file.

    Returns:
        The imported module.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load() -> SimpleNamespace:
    """Fetch, verify and import the reference code.

    The result is cached, so the files are verified and imported once per
    process.

    Returns:
        A namespace with attributes

        * ``root``: the directory holding the code;
        * ``eka``: the module with TEKI, ETKI, UKI, IEKF and the matrix
          square-root helpers;
        * ``const_model``: the Lorenz-96 model with one constant forcing;
        * ``grid_model``: the Lorenz-96 model with a forcing at each grid point.
    """
    root = fetch()
    main = root / "main"
    return SimpleNamespace(
        root=root,
        eka=_import_file("lorenzderby_reference.eka", main / "EnsembleKalmanAlgorithms.py"),
        const_model=_import_file(
            "lorenzderby_reference.const_model", main / "l96" / "L96_const_model.py"
        ),
        grid_model=_import_file("lorenzderby_reference.grid_model", main / "l96" / "mL96_model.py"),
    )
