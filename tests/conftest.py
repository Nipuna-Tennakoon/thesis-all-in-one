"""Shared test fixtures. Run the tests from the repo root with:  python -m pytest tests -q"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.config import load_config  # noqa: E402  (needs the sys.path entry above)


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=test",
                           "-c", "user.email=test@example.invalid", *args],
                          capture_output=True, encoding="utf-8", check=True)
    return done.stdout.strip()


@pytest.fixture(scope="session")
def real_cfg():
    """The repo's own config.yml (read-only use only)."""
    return load_config(root=REPO_ROOT)


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A throw-away git repo with the real config.yml and old files in results/ and models/.

    Its archive folder (../archive/...) lands in tmp_path, outside the fake repo.
    """
    monkeypatch.delenv("THESIS_DRIVE_ROOT", raising=False)
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "config.yml", repo / "config.yml")
    for model in load_config(root=REPO_ROOT).study_b.models.values():
        notebook = repo / model.notebook
        notebook.parent.mkdir(parents=True, exist_ok=True)
        notebook.write_text("{}", encoding="utf-8")
    files = {
        "results/old_metrics.csv": b"model,mse\nLSTM,2.3283\n",
        "results/chart.png": b"\x89PNG fake chart",
        "models/lstm.keras": bytes(range(256)) * 4,
        "models/sub/scaler.npz": b"scaler",
    }
    for rel, content in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(content)
    git(repo, "init", "-q")
    git(repo, "add", "config.yml", "results/old_metrics.csv", "models/lstm.keras")
    git(repo, "commit", "-q", "-m", "fake history")
    return repo
