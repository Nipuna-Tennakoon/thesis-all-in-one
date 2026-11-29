"""Tests for common/smoke.py (spec SS0c, CF4) on a tiny synthetic notebook."""
from __future__ import annotations

import json

import pytest

from common import smoke


def _notebook(tmp_path, *sources):
    cells = [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
             for s in sources]
    path = tmp_path / "demo.ipynb"
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
                    encoding="utf-8")
    return path


def test_the_trial_config_replaces_config_yml(tmp_path, capsys):
    from conftest import REPO_ROOT
    path = _notebook(tmp_path, f"REPO_ROOT = {str(REPO_ROOT)!r}\n!pip install nothing",
                     "from common.config import load_config\ncfg = load_config(root=REPO_ROOT)\n"
                     "assert cfg.file_path.name == 'config_trial.yml' and cfg.training.epochs == 2")
    before = path.read_bytes()
    assert smoke.smoke(path, "config_trial.yml")
    assert "SMOKE OK" in capsys.readouterr().out and path.read_bytes() == before


def test_a_failing_cell_is_reported(tmp_path, capsys):
    assert not smoke.smoke(_notebook(tmp_path, "x = 1", "raise ValueError('boom')"), "config_trial.yml")
    assert "code cell 1" in capsys.readouterr().out


def test_config_yml_is_refused():
    with pytest.raises(SystemExit):
        smoke.main(["demo.ipynb", "--config", "config.yml"])
