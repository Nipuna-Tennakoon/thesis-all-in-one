"""Tests for common/clean.py: archive before delete (spec CL1-CL2) and as-run rows (CL3)."""
from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

from common import clean, io
from common.config import load_config
from conftest import git


def _archive_dir(cfg):
    return (cfg.repo_root / cfg.paths.archive.local_dir).resolve()


# --- CL1, CL2 ------------------------------------------------------------------------------

def test_inventory_lists_every_file_and_its_git_status(fake_repo):
    entries = clean.inventory(load_config(root=fake_repo))
    assert [(e.path, e.git_tracked) for e in entries] == [
        ("models/lstm.keras", True), ("models/sub/scaler.npz", False),
        ("results/chart.png", False), ("results/old_metrics.csv", True)]


def test_archive_then_delete_empties_the_folders(fake_repo):
    cfg = load_config(root=fake_repo)
    entries = clean.inventory(cfg)
    dest = _archive_dir(cfg)
    assert clean.archive(entries, fake_repo, dest) == "created"
    assert fake_repo not in dest.parents  # outside the repo (CL2)
    for e in entries:
        assert (dest / e.path).read_bytes() == (fake_repo / e.path).read_bytes()
    manifest = json.loads((dest / clean.ARCHIVE_MANIFEST).read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 4 and manifest["repo_commit"] == git(fake_repo, "rev-parse", "HEAD")

    clean.delete(entries, cfg, dest)
    assert clean.inventory(cfg) == []
    assert (fake_repo / "results").is_dir() and (fake_repo / "models").is_dir()  # folders stay
    assert not (fake_repo / "models" / "sub").exists()  # emptied sub-folders go
    clean.verify_archive(entries, dest)  # the archive is untouched by the delete


def test_archive_check_catches_a_changed_or_missing_copy(fake_repo):
    cfg = load_config(root=fake_repo)
    entries = clean.inventory(cfg)
    dest = _archive_dir(cfg)
    clean.archive(entries, fake_repo, dest)
    copy = dest / "models" / "lstm.keras"
    copy.write_bytes(bytes(reversed(copy.read_bytes())))  # same size, other bytes
    with pytest.raises(RuntimeError, match="SHA-256 differs: models/lstm.keras"):
        clean.verify_archive(entries, dest)
    (dest / "results" / "chart.png").unlink()
    with pytest.raises(RuntimeError, match="missing from the archive: results/chart.png"):
        clean.verify_archive(entries, dest)


def test_delete_refuses_when_the_archive_check_fails(fake_repo):
    cfg = load_config(root=fake_repo)
    entries = clean.inventory(cfg)
    dest = _archive_dir(cfg)
    clean.archive(entries, fake_repo, dest)
    (dest / "results" / "chart.png").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="nothing was deleted"):
        clean.delete(entries, cfg, dest)
    assert clean.inventory(cfg) == entries


def test_delete_refuses_when_a_file_changed_after_archiving(fake_repo):
    cfg = load_config(root=fake_repo)
    entries = clean.inventory(cfg)
    dest = _archive_dir(cfg)
    clean.archive(entries, fake_repo, dest)
    (fake_repo / "results" / "old_metrics.csv").write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after they were archived"):
        clean.delete(entries, cfg, dest)
    assert (fake_repo / "models" / "lstm.keras").exists()


def test_delete_refuses_inside_a_notebook(fake_repo, monkeypatch):
    cfg = load_config(root=fake_repo)
    entries = clean.inventory(cfg)
    dest = _archive_dir(cfg)
    clean.archive(entries, fake_repo, dest)
    monkeypatch.setitem(sys.modules, "ipykernel", object())
    with pytest.raises(RuntimeError, match="never inside a notebook"):
        clean.delete(entries, cfg, dest)
    assert clean.inventory(cfg) == entries


def test_an_existing_different_archive_is_never_overwritten(fake_repo):
    cfg = load_config(root=fake_repo)
    dest = _archive_dir(cfg)
    clean.archive(clean.inventory(cfg), fake_repo, dest)
    assert clean.archive(clean.inventory(cfg), fake_repo, dest) == "reused"  # same files: fine
    (fake_repo / "results" / "test_metrics.csv").write_text("new round\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already holds a different archive"):
        clean.archive(clean.inventory(cfg), fake_repo, dest)


def test_main_without_confirmation_deletes_nothing(fake_repo, monkeypatch, capsys):
    monkeypatch.chdir(fake_repo)
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")  # not the exact phrase
    assert clean.main([]) == 1
    assert "Not confirmed: nothing was deleted." in capsys.readouterr().out
    assert len(clean.inventory(load_config(root=fake_repo))) == 4
    assert (_archive_dir(load_config(root=fake_repo)) / clean.ARCHIVE_MANIFEST).is_file()


def test_main_dry_run_changes_nothing(fake_repo, monkeypatch, capsys):
    monkeypatch.chdir(fake_repo)
    assert clean.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "4 files in results/ and models/" in out and "Dry run" in out
    assert not _archive_dir(load_config(root=fake_repo)).exists()


def test_main_full_run_with_confirmation(fake_repo, monkeypatch, tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setenv("THESIS_DRIVE_ROOT", str(drive))
    monkeypatch.chdir(fake_repo)
    monkeypatch.setattr("builtins.input", lambda prompt: "delete 4 files")
    stub = (pd.DataFrame([{"model": "lstm", "family": "deep_learning", "interval_min": 2,
                           "n_rows": 9, "mse": 1.0, "rmse": 1.0, "mae": 1.0, "r2": 0.5,
                           "source": "as-run", "run_id": "r", "timestamp_utc": "t"}]),
            pd.DataFrame([{"model": "lstm", "family": "deep_learning", "split": "train",
                           "n_rows": 9, "mse": 1.0, "rmse": 1.0, "mae": 1.0,
                           "source": "as-run", "run_id": "r"}]))
    monkeypatch.setattr(clean, "asrun_rows", lambda cfg: stub)
    assert clean.main([]) == 0
    cfg = load_config(root=fake_repo)
    assert [e.path for e in clean.inventory(cfg)] == [
        "results/sampling_fit_metrics.csv", "results/sampling_test_metrics.csv"]
    drive_copy = drive / "MSC Research Thesis" / "archive" / "2026-11-29_before_rerun"
    assert (drive_copy / "models" / "lstm.keras").is_file()  # Drive copy when available (CL2)


# --- CL3 -----------------------------------------------------------------------------------

def test_asrun_rows_from_the_real_notebooks(real_cfg):
    """Read-only: parses the eight committed sampling notebooks; writes nothing."""
    test, fit = clean.asrun_rows(real_cfg)
    assert list(test.columns) == list(io.STUDY_B_TEST.columns)
    assert list(fit.columns) == list(io.STUDY_B_FIT.columns)
    expected_models = {"lstm", "gru", "hybrid", "nbeats", "dlinear", "patchtst", "timemixer", "aunet"}
    assert set(test["model"]) == expected_models == set(fit["model"])  # no Transformer (SS5)
    assert len(test) == 8 * 5 and len(fit) == 8 * 2
    assert set(test["source"]) == {"as-run"} == set(fit["source"])
    assert set(test["run_id"]) >= {"asrun_lstm_sampling_d99c056"}
    assert set(test["timestamp_utc"]) == {"2026-08-22T15:25:38Z"}

    lstm = test[test["model"] == "lstm"].set_index("interval_min")
    assert lstm.loc[2, ["n_rows", "mse", "rmse", "mae", "r2"]].tolist() == [2516, 0.3546, 0.5954, 0.4760, 0.9613]
    assert lstm.loc[10, ["n_rows", "mse"]].tolist() == [503, 2.1016]
    dlinear_train = fit[(fit["model"] == "dlinear") & (fit["split"] == "train")].iloc[0]
    assert dlinear_train[["n_rows", "mse", "rmse", "mae"]].tolist() == [4936, 0.2234, 0.4726, 0.3577]


def test_parser_rejects_a_notebook_without_the_tables():
    with pytest.raises(ValueError, match="expected one train/validation table and one test table"):
        clean.parse_asrun_tables({"cells": []}, "empty.ipynb")
