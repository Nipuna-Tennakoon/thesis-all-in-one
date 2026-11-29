"""Find the repo root, the data files, Google Drive and the output folders (spec DL1-DL4, DL6).

    from common.paths import find_data_file
    data = find_data_file(cfg, cfg.paths.data_files.study_a)   # local data/ first, then Drive
    data.path, data.source, data.sha256                        # also recorded in the manifest (RP3)
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # imported for type hints only, to avoid a circular import
    from common.config import Config

# spec DL4: where Colab clones the repo. This one path cannot come from config.yml,
# because config.yml itself is found through the repo root.
COLAB_REPO_DIR = Path("/content/thesis-all-in-one")
CONFIG_FILE = "config.yml"  # spec CF1: the config file sits at the repo root


class DataIntegrityError(RuntimeError):
    """A data file's SHA-256 differs from the value fixed in the spec (DL3)."""


@dataclass(frozen=True)
class DataFile:
    """A located data file and where it came from (DL2, DL3, RP3)."""
    relative_path: str      # as in cfg.paths.data_files, relative to the data folder
    path: Path
    source: str             # "local" or "drive"
    sha256: str
    expected_sha256: str | None   # None for files without a fixed hash (EDA raw files)


# --- repo root (DL2 step 1, DL4) ------------------------------------------------------------

def find_repo_root(start: str | os.PathLike | None = None) -> Path:
    """Walk up from `start` (default: the working directory) to the repo root.

    spec DL2 step 1 and DL4: the root is the first folder that contains `data/`.
    It must also hold `config.yml` (CF1), so that a stray `data/` folder further
    down can never be taken for the root. Falls back to the Colab clone (DL4).
    """
    here = Path(start if start is not None else os.getcwd()).resolve()
    for folder in (here, *here.parents):
        if _is_repo_root(folder):
            return folder
    if _is_repo_root(COLAB_REPO_DIR):
        return COLAB_REPO_DIR
    raise FileNotFoundError(
        f"Repo root not found: no folder at or above {here} contains both 'data/' and "
        f"'{CONFIG_FILE}', and {COLAB_REPO_DIR} does not exist. Run from inside the repo, "
        "or clone it first in Colab (spec DL4).")


def _is_repo_root(folder: Path) -> bool:
    return (folder / "data").is_dir() and (folder / CONFIG_FILE).is_file()


# --- data files (DL1-DL3) -------------------------------------------------------------------

def find_data_file(cfg: Config, relative_path: str) -> DataFile:
    """spec DL1-DL3: locate a data file, check its SHA-256 and print where it came from.

    1. Local: <repo>/<data_dir>/<relative_path>. If it exists, Drive is never touched (AC8).
    2. Drive, only if step 1 fails: mounted at this point in Colab, else the folder in the
       environment variable named by cfg.paths.drive.root_env_var. First the current folder
       <Drive>/<thesis_folder>/<relative_path>, then a search of the whole Drive for the
       file name; exactly one match is accepted.
    3. DL3: a file listed in cfg.paths.data_sha256 must have that hash, else this stops.
       Other files (the EDA raw files) have their hash printed and logged.
    """
    local = local_data_path(cfg, relative_path)
    if local.is_file():
        path, source = local, "local"
    else:
        path, source = _find_on_drive(cfg, relative_path), "drive"
    digest = sha256_file(path)
    expected = cfg.paths.data_sha256.get(relative_path)
    print(f"data: {relative_path} <- {source}: {path}")
    if expected is None:
        print(f"      SHA-256 {digest} (no fixed hash in the spec; logged, DL3)")
    elif digest != expected:
        raise DataIntegrityError(
            f"{path} has SHA-256 {digest}, but the spec fixes {expected} for {relative_path} "
            "(DL3). The file differs from the repo copy; stopping.")
    else:
        print("      SHA-256 matches the spec (DL3)")
    return DataFile(relative_path, path, source, digest, expected)


def _find_on_drive(cfg: Config, relative_path: str) -> Path:
    root = drive_root(cfg, mount=True)
    if root is None:
        raise FileNotFoundError(
            f"{relative_path} is not in the local data folder "
            f"({local_data_path(cfg, relative_path).parent}) and Google Drive is not available: "
            f"not in Colab, and {cfg.paths.drive.root_env_var} is not set (DL2).")
    current = root / cfg.paths.drive.thesis_folder / relative_path
    if current.is_file():
        return current
    name = Path(relative_path).name
    matches = sorted(p for p in root.rglob(name) if p.is_file())
    if len(matches) == 1:
        return matches[0]
    found = "\n  ".join(str(p) for p in matches) or "(none)"
    raise FileNotFoundError(
        f"{relative_path} is not local and not at {current}. A search of Drive for {name!r} "
        f"found {len(matches)} files; exactly one is accepted (DL2):\n  {found}")


def local_data_path(cfg: Config, relative_path: str) -> Path:
    """spec DL2 step 1: where a data file sits in the local repo (it may not exist)."""
    return cfg.repo_root / cfg.paths.data_dir / relative_path


def sha256_file(path: str | os.PathLike, chunk_bytes: int = 1 << 20) -> str:
    """spec DL3, CL2: SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- Google Drive (DL2 step 2, DL6) ---------------------------------------------------------

def in_colab() -> bool:
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:  # no `google` package at all
        return False


def drive_root(cfg: Config, mount: bool = False) -> Path | None:
    """spec DL2 step 2: the Google Drive root, or None when Drive is not available here.

    In Colab it is the MyDrive folder, mounted now if `mount` is true (DL2: Drive is
    mounted only when it is needed, never at notebook start). Elsewhere it is the folder
    named by the environment variable in `paths.drive.root_env_var` (e.g. Google Drive
    for desktop).
    """
    drive = cfg.paths.drive
    colab = Path(drive.colab_root)
    if colab.is_dir():
        return colab
    if in_colab():
        if not mount:
            return None
        from google.colab import drive as colab_drive  # only exists in Colab
        colab_drive.mount(drive.colab_mount_point)
        return colab if colab.is_dir() else None
    value = os.environ.get(drive.root_env_var)
    if not value:
        return None
    folder = Path(value)
    if not folder.is_dir():
        raise FileNotFoundError(f"{drive.root_env_var} is set to {value!r}, which is not a folder.")
    return folder


# --- output folders -------------------------------------------------------------------------

def results_dir(cfg: Config) -> Path:
    """spec RP1, DL6: the folder for every output of the round."""
    return cfg.repo_root / cfg.paths.results_dir


def forecasts_dir(cfg: Config) -> Path:
    """spec RP1: the Study A forecast files, <model>.csv.gz."""
    return results_dir(cfg) / cfg.paths.forecasts_dir


def figures_dir(cfg: Config) -> Path:
    """spec FG1: every chart, as PNG and PDF."""
    return results_dir(cfg) / cfg.paths.figures_dir


def tables_dir(cfg: Config) -> Path:
    """spec PL1, PL2, RP6: the thesis tables and test results, as CSV."""
    return results_dir(cfg) / cfg.paths.tables_dir


def manifests_dir(cfg: Config) -> Path:
    """spec RP3: one manifest per run."""
    return results_dir(cfg) / cfg.paths.manifests_dir


def models_dir(cfg: Config) -> Path:
    """spec MO1: the folder for the final model files."""
    return cfg.repo_root / cfg.paths.models_dir


def model_dir(cfg: Config, study: str, model: str) -> Path:
    """spec MO1: models/studyA/<model>/ (study "a") or models/studyB/<model>/ (study "b")."""
    subdirs = cfg.paths.model_subdirs
    subdir = {"a": subdirs.study_a, "b": subdirs.study_b}[study.lower()]
    return models_dir(cfg) / subdir / model


def metrics_file(cfg: Config, key: str) -> Path:
    """spec MT1, MT1b, MT3: a shared metric CSV (`test`, `fold`, `sampling_test`, `sampling_fit`)."""
    return results_dir(cfg) / cfg.paths.metrics_files[key]
