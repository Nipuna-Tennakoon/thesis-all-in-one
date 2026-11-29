"""Clean start of the new round (spec CL1-CL3).

Run it once, from a terminal at the repo root, before any new result is written. It never
runs inside a notebook, so one notebook can never wipe another's results (CL2).

    python -m common.clean --dry-run      # list what would be archived and deleted; change nothing
    python -m common.clean                # the clean start (steps 1-4 below)
    python -m common.clean --seed-asrun   # only (re)write the Study B as-run rows (step 4)

1. CL2: copy every file in results/ and models/ to the archive outside the repo (and to
   Drive when Drive is available), then check each copy: same files, sizes and SHA-256.
2. CL2: list the files and ask for confirmation.
3. CL1: delete them.
4. CL3: fill results/sampling_test_metrics.csv and results/sampling_fit_metrics.csv with
   the as-run rows of the Study B notebooks that are not re-executed (SS0c), read from
   their saved outputs in the commit of the executed version (config `asrun_commit`),
   with source = "as-run".
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from common import io
from common.config import Config, load_config
from common.paths import (drive_root, local_data_path, metrics_file, models_dir, results_dir,
                          sha256_file)

ARCHIVE_MANIFEST = "ARCHIVE_MANIFEST.json"
ASRUN_SOURCE = "as-run"  # spec CL3


@dataclass(frozen=True)
class FileEntry:
    """One file to archive and then delete."""
    path: str  # relative to the repo root, with forward slashes
    size: int
    sha256: str
    git_tracked: bool


# --- CL1, CL2: inventory, archive, check, delete ------------------------------------------

def clean_folders(cfg: Config) -> list[Path]:
    """spec CL1: the folders emptied at the start of the round."""
    return [results_dir(cfg), models_dir(cfg)]


def inventory(cfg: Config) -> list[FileEntry]:
    """Every file in the folders of CL1, sorted by path."""
    root = cfg.repo_root
    folders = [f for f in clean_folders(cfg) if f.is_dir()]
    if not folders:
        return []
    listed = _git(root, "ls-files", "-z", "--", *[f.relative_to(root).as_posix() for f in folders])
    tracked = set(listed.split("\0")) - {""}
    entries = []
    for folder in folders:
        for file in sorted(p for p in folder.rglob("*") if p.is_file()):
            rel = file.relative_to(root).as_posix()
            entries.append(FileEntry(rel, file.stat().st_size, sha256_file(file), rel in tracked))
    return sorted(entries, key=lambda e: e.path)


def archive(entries: list[FileEntry], root: Path, dest: Path) -> str:
    """spec CL2: copy `entries` to `dest` and check the copy. Returns "created" or "reused".

    The copy is made in `<dest>.partial` and renamed to `dest` only after it has been
    checked. An existing archive is reused only if it holds exactly these files, so an
    archive is never overwritten (the clean start runs once per round).
    """
    if dest.exists():
        manifest = dest / ARCHIVE_MANIFEST
        if not manifest.is_file():
            raise RuntimeError(f"{dest} exists but has no {ARCHIVE_MANIFEST}. "
                               "Check it and move it away by hand first.")
        if _manifest_entries(manifest) != entries:
            raise RuntimeError(f"{dest} already holds a different archive, so the clean start "
                               "was probably done already (it runs once per round, CL2). "
                               "Nothing was changed.")
        verify_archive(entries, dest)
        return "reused"

    partial = dest.with_name(dest.name + ".partial")
    if partial.exists():
        raise RuntimeError(f"{partial} is left over from an interrupted archive run. "
                           "Check it and remove it by hand, then run again.")
    partial.mkdir(parents=True)
    for entry in entries:
        target = partial / entry.path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / entry.path, target)  # keeps the file dates
    _write_manifest(partial / ARCHIVE_MANIFEST, entries, root)
    verify_archive(entries, partial)
    partial.rename(dest)
    return "created"


def verify_archive(entries: list[FileEntry], dest: Path) -> None:
    """spec CL2: the archive holds the same files, with the same sizes and SHA-256."""
    expected = {e.path for e in entries}
    found = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    found.discard(ARCHIVE_MANIFEST)
    problems = [f"extra file in the archive: {p}" for p in sorted(found - expected)]
    for entry in entries:
        copy = dest / entry.path
        if not copy.is_file():
            problems.append(f"missing from the archive: {entry.path}")
        elif copy.stat().st_size != entry.size:
            problems.append(f"size differs: {entry.path}")
        elif sha256_file(copy) != entry.sha256:
            problems.append(f"SHA-256 differs: {entry.path}")
    if problems:
        raise RuntimeError(f"Archive check failed for {dest} (CL2); nothing was deleted:\n  "
                           + "\n  ".join(problems))


def delete(entries: list[FileEntry], cfg: Config, checked_archive: Path) -> None:
    """spec CL1: delete the archived files and any emptied sub-folders (the top folders stay).

    Checks the archive again first, and deletes nothing if any file changed since it was
    archived. Refuses to run inside a notebook (CL2).
    """
    _refuse_inside_notebook()
    verify_archive(entries, checked_archive)
    root = cfg.repo_root
    changed = [e.path for e in entries
               if not (root / e.path).is_file() or sha256_file(root / e.path) != e.sha256]
    if changed:
        raise RuntimeError("These files changed after they were archived; nothing was deleted:\n  "
                           + "\n  ".join(changed))
    for entry in entries:
        (root / entry.path).unlink()
    for folder in clean_folders(cfg):
        if not folder.is_dir():
            continue
        subfolders = sorted((p for p in folder.rglob("*") if p.is_dir()),
                            key=lambda p: len(p.parts), reverse=True)
        for sub in subfolders:
            if not any(sub.iterdir()):
                sub.rmdir()
    left = inventory(cfg)
    if left:
        raise RuntimeError("These files appeared during the clean start. They were not archived "
                           "and were kept:\n  " + "\n  ".join(e.path for e in left))


def _write_manifest(path: Path, entries: list[FileEntry], root: Path) -> None:
    manifest = {
        "purpose": "Copy of results/ and models/ before the clean start (spec CL1-CL2)",
        "created_utc": _utc_now(),
        "repo_branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "repo_commit": _git(root, "rev-parse", "HEAD"),
        "files": [asdict(e) for e in entries],
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _manifest_entries(path: Path) -> list[FileEntry]:
    files = json.loads(path.read_text(encoding="utf-8"))["files"]
    return sorted((FileEntry(**f) for f in files), key=lambda e: e.path)


def _refuse_inside_notebook() -> None:
    """spec CL2: never inside a notebook, so one notebook can never wipe another's results."""
    if "ipykernel" in sys.modules:
        raise RuntimeError("common.clean runs only from a terminal at the start of the round, "
                           "never inside a notebook (spec CL2).")


# --- CL3: as-run rows of the Study B notebooks that are not re-executed ----------------------

_FIT_HEADER = re.compile(r"^\s*split\s+rows\s+windows\s+mse\s+rmse\s+mae\s+r2\s*$")
_TEST_HEADER = re.compile(r"^\s*model\s+interval\s+file\s+rows\s+windows\s+mse\s+rmse\s+mae\s+r2\s*$")
_FIT_LABEL = re.compile(r"^(train|val) \(2min\)$")
_INTERVAL = re.compile(r"^(\d+)min$")


def parse_asrun_tables(notebook: dict, where: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """spec CL3: the two metric tables printed in a sampling notebook's saved outputs.

    `notebook` is the parsed .ipynb JSON. Values are taken exactly as printed (4 decimals).
    Returns (fit, test):
      fit:  split (train | val), rows, windows, mse, rmse, mae, r2
      test: interval_min, file, rows, windows, mse, rmse, mae, r2
    `rows` is the number of rows in the split file; `windows` is the number of rows scored.
    """
    outputs = [_stdout(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    fit_blocks = [b for text in outputs for b in _blocks_after(text, _FIT_HEADER)]
    test_blocks = [b for text in outputs for b in _blocks_after(text, _TEST_HEADER)]
    if len(fit_blocks) != 1 or len(test_blocks) != 1:
        raise ValueError(f"{where}: expected one train/validation table and one test table in "
                         f"the saved outputs, found {len(fit_blocks)} and {len(test_blocks)}.")
    fit = pd.DataFrame([_parse_fit_line(where, line) for line in fit_blocks[0]])
    test = pd.DataFrame([_parse_test_line(where, line) for line in test_blocks[0]])
    if sorted(fit["split"]) != ["train", "val"]:
        raise ValueError(f"{where}: the train/validation table has rows {list(fit['split'])}.")
    if test["interval_min"].duplicated().any():
        raise ValueError(f"{where}: the test table repeats an interval.")
    return fit, test


def asrun_rows(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """spec CL3: the Study B test rows (MT2) and train/validation rows (MT1b) of every
    sampling notebook that is not re-executed (SS0c), from its saved outputs.

    Each notebook is read as it is in its `asrun_commit`, the commit of its executed
    version, so a later refactor of the notebook (SS0b) cannot change these rows.
    `n_rows` is the number of rows each metric was computed on (the notebook's `windows`).
    `run_id` names the notebook and that commit, and `timestamp_utc` is the commit's time,
    so every row traces to an executed notebook (G5).
    """
    row_counts = _split_row_counts(cfg)
    test_rows, fit_rows = [], []
    for key, model in cfg.study_b.models.items():
        if model.rerun:
            continue  # SS5: the re-executed Transformer writes its own rows
        commit, committed_utc = commit_provenance(cfg.repo_root, model.asrun_commit, model.notebook)
        where = f"{model.notebook}@{commit[:7]}"
        notebook = json.loads(_git(cfg.repo_root, "show", f"{commit}:{model.notebook}"))
        fit, test = parse_asrun_tables(notebook, where)
        _check_against_data(cfg, where, fit, test, row_counts)
        run_id = f"asrun_{Path(model.notebook).stem}_{commit[:7]}"
        for r in test.sort_values("interval_min").itertuples(index=False):
            test_rows.append({
                "model": key, "family": model.family, "interval_min": r.interval_min,
                "n_rows": r.windows, "mse": r.mse, "rmse": r.rmse, "mae": r.mae, "r2": r.r2,
                "source": ASRUN_SOURCE, "run_id": run_id, "timestamp_utc": committed_utc})
        for r in fit.itertuples(index=False):
            fit_rows.append({
                "model": key, "family": model.family, "split": r.split, "n_rows": r.windows,
                "mse": r.mse, "rmse": r.rmse, "mae": r.mae,
                "source": ASRUN_SOURCE, "run_id": run_id})
    if not test_rows:
        raise ValueError("No Study B model has rerun: false, so there are no as-run rows (CL3).")
    return (pd.DataFrame(test_rows, columns=list(io.STUDY_B_TEST.columns)),
            pd.DataFrame(fit_rows, columns=list(io.STUDY_B_FIT.columns)))


def seed_asrun_rows(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """spec CL3, MT2, MT1b: write the as-run rows into the Study B metric files.

    An update, not an overwrite: only rows with the same (model, interval_min) or
    (model, split) key are replaced, so running it again is safe.
    """
    test, fit = asrun_rows(cfg)
    io.upsert_rows(metrics_file(cfg, "sampling_test"), test, io.STUDY_B_TEST)
    io.upsert_rows(metrics_file(cfg, "sampling_fit"), fit, io.STUDY_B_FIT)
    return test, fit


def commit_provenance(root: Path, commit: str, notebook: str) -> tuple[str, str]:
    """spec G5: the full hash and the UTC time of the commit holding the executed notebook.

    The commit must be in the history of the checked-out branch and must contain the notebook.
    """
    full, committed = _git(root, "show", "-s", "--format=%H %cI", f"{commit}^{{commit}}").split()
    try:
        _git(root, "merge-base", "--is-ancestor", full, "HEAD")
    except RuntimeError:
        raise RuntimeError(f"Commit {commit} is not in the history of the checked-out branch.") from None
    try:
        _git(root, "cat-file", "-e", f"{full}:{notebook}")
    except RuntimeError:
        raise RuntimeError(f"Commit {commit} does not contain {notebook}.") from None
    when = datetime.fromisoformat(committed).astimezone(timezone.utc)
    return full, when.strftime("%Y-%m-%dT%H:%M:%SZ")


def _split_row_counts(cfg: Config) -> dict[str | int, tuple[str, int]]:
    """(file, row count) of each local Study B split file: "train", "val" and each interval."""
    files = cfg.paths.data_files.study_b
    named = {"train": files.train, "val": files.val, **dict(files.test.items())}
    return {split: (rel, len(pd.read_csv(local_data_path(cfg, rel)))) for split, rel in named.items()}


def _check_against_data(cfg: Config, notebook: str, fit: pd.DataFrame, test: pd.DataFrame,
                        row_counts: dict[str | int, tuple[str, int]]) -> None:
    """The printed tables must describe the configured split files: the same intervals,
    file names and row counts as the local data (DA2, SP5)."""
    intervals = sorted(cfg.paths.data_files.study_b.test)
    problems = []
    if sorted(test["interval_min"]) != intervals:
        problems.append(f"intervals {sorted(test['interval_min'])} != configured {intervals}")
    for r in test.itertuples(index=False):
        if r.interval_min not in intervals:
            continue
        rel, n = row_counts[r.interval_min]
        if r.file != Path(rel).name:
            problems.append(f"{r.interval_min} min: file {r.file} != configured {Path(rel).name}")
        if r.rows != n:
            problems.append(f"{r.interval_min} min: {r.rows} rows printed, {n} in {rel}")
        if not 0 < r.windows <= r.rows:
            problems.append(f"{r.interval_min} min: {r.windows} scored rows out of {r.rows}")
    for r in fit.itertuples(index=False):
        rel, n = row_counts[r.split]
        if r.rows != n:
            problems.append(f"{r.split}: {r.rows} rows printed, {n} in {rel}")
        if not 0 < r.windows <= r.rows:
            problems.append(f"{r.split}: {r.windows} scored rows out of {r.rows}")
    if problems:
        raise ValueError(f"{notebook}: the saved outputs do not match the data files:\n  "
                         + "\n  ".join(problems))


def _stdout(cell: dict) -> str:
    return "".join("".join(out.get("text", "")) for out in cell.get("outputs", [])
                   if out.get("output_type") == "stream" and out.get("name") == "stdout")


def _blocks_after(text: str, header: re.Pattern) -> list[list[str]]:
    """The lines under each header line, up to the next blank line."""
    lines = text.splitlines()
    blocks = []
    for i, line in enumerate(lines):
        if header.match(line):
            block = []
            for row in lines[i + 1:]:
                if not row.strip():
                    break
                block.append(row)
            blocks.append(block)
    return blocks


def _parse_fit_line(where: str, line: str) -> dict:
    tokens = line.split()
    match = _FIT_LABEL.match(" ".join(tokens[:-6])) if len(tokens) >= 7 else None
    if not match:
        raise ValueError(f"{where}: cannot read the train/validation row {line!r}")
    rows, windows = (int(t) for t in tokens[-6:-4])
    mse, rmse, mae, r2 = (float(t) for t in tokens[-4:])
    return {"split": match.group(1), "rows": rows, "windows": windows,
            "mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def _parse_test_line(where: str, line: str) -> dict:
    tokens = line.split()
    match = _INTERVAL.match(tokens[-8]) if len(tokens) >= 9 else None
    if not match:
        raise ValueError(f"{where}: cannot read the test row {line!r}")
    rows, windows = (int(t) for t in tokens[-6:-4])
    mse, rmse, mae, r2 = (float(t) for t in tokens[-4:])
    return {"interval_min": int(match.group(1)), "file": tokens[-7], "rows": rows,
            "windows": windows, "mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


# --- helpers and command line -----------------------------------------------------------------

def _git(root: Path, *args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True,
                              encoding="utf-8")  # notebooks are UTF-8, whatever the console uses
    except (OSError, subprocess.CalledProcessError) as err:
        detail = (getattr(err, "stderr", "") or str(err)).strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}") from None
    return done.stdout.strip()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _confirmed(count: int) -> bool:
    phrase = f"delete {count} files"
    try:
        answer = input(f'\nType "{phrase}" to delete them from the repo (anything else cancels): ')
    except EOFError:
        return False
    return answer.strip() == phrase


def _print_inventory(cfg: Config, entries: list[FileEntry]) -> None:
    names = " and ".join(f"{f.relative_to(cfg.repo_root).as_posix()}/" for f in clean_folders(cfg))
    if not entries:
        print(f"Clean start (spec CL1-CL2): {names} hold no files.")
        return
    total = sum(e.size for e in entries)
    print(f"Clean start (spec CL1-CL2): {len(entries)} files in {names} ({total / 1e6:.1f} MB)")
    for e in entries:
        where = "in git    " if e.git_tracked else "local only"
        print(f"  {where} {e.size:>12,d}  {e.path}")
    tracked = sum(e.git_tracked for e in entries)
    print(f"{tracked} are tracked in git (also recoverable from git history); "
          f"{len(entries) - tracked} are not, so the archive is their only other copy.")


def _report_seed(cfg: Config, test: pd.DataFrame, fit: pd.DataFrame) -> None:
    models = ", ".join(dict.fromkeys(test["model"]))
    print(f"\nStudy B as-run rows (spec CL3) for {test['model'].nunique()} models: {models}")
    print(f"  {len(test)} rows -> {metrics_file(cfg, 'sampling_test').relative_to(cfg.repo_root).as_posix()}")
    print(f"  {len(fit)} rows -> {metrics_file(cfg, 'sampling_fit').relative_to(cfg.repo_root).as_posix()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m common.clean",
                                     description="Clean start of the new round (spec CL1-CL3).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="list what would be archived and deleted; change nothing")
    mode.add_argument("--seed-asrun", action="store_true",
                      help="only (re)write the Study B as-run rows (CL3)")
    args = parser.parse_args(argv)
    _refuse_inside_notebook()
    cfg = load_config()

    if args.seed_asrun:
        _report_seed(cfg, *seed_asrun_rows(cfg))
        return 0

    entries = inventory(cfg)
    _print_inventory(cfg, entries)
    if args.dry_run:
        print("\nDry run: nothing was copied or deleted.")
        return 0

    if entries:
        local = (cfg.repo_root / cfg.paths.archive.local_dir).resolve()
        state = archive(entries, cfg.repo_root, local)
        print(f"\nArchive {state} and checked (same {len(entries)} files, sizes and SHA-256): {local}")
        drive = drive_root(cfg)
        if drive is None:
            print(f"Drive is not available here ({cfg.paths.drive.root_env_var} is not set), so "
                  f"there is no Drive copy. Copy the archive folder to "
                  f"'{cfg.paths.drive.thesis_folder}/{cfg.paths.archive.drive_dir}' on Drive later.")
        else:
            drive_dest = drive / cfg.paths.drive.thesis_folder / cfg.paths.archive.drive_dir
            state = archive(entries, cfg.repo_root, drive_dest)
            print(f"Drive archive {state} and checked: {drive_dest}")
        if not _confirmed(len(entries)):
            print("Not confirmed: nothing was deleted.")
            return 1
        delete(entries, cfg, local)
        print(f"Deleted {len(entries)} files; {', '.join(f.name + '/' for f in clean_folders(cfg))} "
              "are now empty.")

    _report_seed(cfg, *seed_asrun_rows(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
