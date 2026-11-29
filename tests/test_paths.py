"""Tests for the data loader in common/paths.py (spec DL1-DL3, AC8)."""
from __future__ import annotations

import shutil

import pytest

from common import paths
from common.config import load_config
from conftest import REPO_ROOT


@pytest.fixture
def repo_without_data(tmp_path, monkeypatch):
    """A fake repo (real config.yml, real notebooks referenced by it) whose data/ is empty."""
    monkeypatch.delenv("THESIS_DRIVE_ROOT", raising=False)
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "config.yml", repo / "config.yml")
    for model in load_config(root=REPO_ROOT).study_b.models.values():
        (repo / model.notebook).parent.mkdir(parents=True, exist_ok=True)
        (repo / model.notebook).write_text("{}", encoding="utf-8")
    return repo


def test_local_file_is_used_and_drive_is_never_touched(real_cfg, monkeypatch):
    """AC8: the local file wins, Drive is never mounted, and the hash matches DL3."""
    def no_drive(*args, **kwargs):
        raise AssertionError("Drive was touched although the file is local (AC8)")
    monkeypatch.setattr(paths, "drive_root", no_drive)
    found = paths.find_data_file(real_cfg, "final_df_002.csv")
    assert found.source == "local"
    assert found.path == REPO_ROOT / "data" / "final_df_002.csv"
    assert found.sha256 == found.expected_sha256 == real_cfg.paths.data_sha256["final_df_002.csv"]


def test_changed_file_stops_the_run(repo_without_data):
    cfg = load_config(root=repo_without_data)
    (repo_without_data / "data" / "final_df_002.csv").write_text("Date Time,x\n", encoding="utf-8")
    with pytest.raises(paths.DataIntegrityError, match="DL3"):
        paths.find_data_file(cfg, "final_df_002.csv")


def test_missing_everywhere_is_a_clear_error(repo_without_data):
    cfg = load_config(root=repo_without_data)
    with pytest.raises(FileNotFoundError, match="Google Drive is not available"):
        paths.find_data_file(cfg, "final_df_002.csv")


def test_drive_current_folder_then_search(repo_without_data, tmp_path, monkeypatch):
    """DL2 step 2: the current Drive folder first, then exactly one match anywhere on Drive."""
    cfg = load_config(root=repo_without_data)
    drive = tmp_path / "drive"
    monkeypatch.setenv("THESIS_DRIVE_ROOT", str(drive))
    source = REPO_ROOT / "data" / "sampling" / "2min_val.csv"

    elsewhere = drive / "old stuff" / "2min_val.csv"
    elsewhere.parent.mkdir(parents=True)
    shutil.copy(source, elsewhere)
    found = paths.find_data_file(cfg, "sampling/2min_val.csv")
    assert (found.source, found.path) == ("drive", elsewhere)  # found by the search

    current = drive / "MSC Research Thesis" / "sampling" / "2min_val.csv"
    current.parent.mkdir(parents=True)
    shutil.copy(source, current)
    assert paths.find_data_file(cfg, "sampling/2min_val.csv").path == current  # current folder first

    current.unlink()
    second = drive / "another" / "2min_val.csv"
    second.parent.mkdir(parents=True)
    shutil.copy(source, second)
    with pytest.raises(FileNotFoundError, match=r"found 2 files; exactly one is accepted"):
        paths.find_data_file(cfg, "sampling/2min_val.csv")


def test_drive_env_var_must_be_a_folder(repo_without_data, tmp_path, monkeypatch):
    cfg = load_config(root=repo_without_data)
    monkeypatch.setenv("THESIS_DRIVE_ROOT", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="is not a folder"):
        paths.drive_root(cfg)
