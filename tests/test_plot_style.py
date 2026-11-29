"""Tests for common/plot_style.py (spec FG1, FG2).

FG1 says the module holds exactly the current definitions of plot_test_metrics.ipynb and
statistical_test.ipynb. Those notebooks will be rewritten in step 7, so the definitions are
read from the commit the round started from (512daf2, also in the archive manifest).
"""
from __future__ import annotations

import ast
import json
import re
import subprocess

import matplotlib
import numpy as np
import pandas as pd
import pytest

from common import plot_style as ps
from conftest import REPO_ROOT

matplotlib.use("Agg")
ROUND_START = "512daf2eb59b1997118dfd6247a5f0b0cc4ee0af"


def _cell_sources(notebook: str) -> str:
    raw = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{ROUND_START}:{notebook}"],
                         capture_output=True, check=True, encoding="utf-8").stdout
    return "\n".join("".join(c["source"]) for c in json.loads(raw)["cells"] if c["cell_type"] == "code")


def _literal(source: str, pattern: str):
    """The Python literal assigned (or passed) where `pattern` matches, e.g. 'IEEE_RC = '."""
    start = re.search(pattern, source).end()
    opening = source[start]
    closing = {"{": "}", "[": "]", "(": ")"}[opening]
    depth = 0
    for i, ch in enumerate(source[start:], start):
        depth += (ch == opening) - (ch == closing)
        if depth == 0:
            return ast.literal_eval(source[start: i + 1])
    raise ValueError(pattern)


def test_definitions_equal_the_notebooks():
    bars = _cell_sources("plot_test_metrics.ipynb")
    lines = _cell_sources("statistical_test.ipynb")
    assert ps.IEEE_RC == _literal(bars, r"IEEE_RC = ")
    assert ps.BAR_H == float(re.search(r"BAR_H = ([\d.]+)", bars).group(1))
    assert ps.PALETTE == _literal(lines, r"PALETTE = ")
    assert ps.MARKERS == _literal(lines, r"MARKERS = ")
    assert ps.LINESTYLES == _literal(lines, r"LINESTYLES = ")
    line_rc = _literal(lines, r"ieee_rc = ")
    assert {k: line_rc[k] for k in ps.LINE_RC} == ps.LINE_RC
    assert ps.HEATMAP_RC == _literal(lines, r"plt\.rcParams\.update\(")
    assert "figsize=(3.5, 2.9)" in lines and "linewidths=0.3" in lines and '"size": 3' in lines
    assert "markeredgewidth': 0.7" in lines and "facecolor=\"0.30\"" in bars and 'hatch="////"' in bars


def test_apply_sets_the_ieee_format():
    ps.apply()
    assert matplotlib.rcParams["font.size"] == 8 and matplotlib.rcParams["savefig.dpi"] == 600
    assert matplotlib.rcParams["mathtext.fontset"] == "stix"


def test_no_model_line_looks_like_the_persistence_line():
    names = [f"m{i}" for i in range(15)]
    styles = ps.line_styles(names, with_reference=True)
    assert not any(s["color"] == "#000000" and s["linestyle"] == "--" for s in styles.values())
    assert ps.line_styles(names, with_reference=False)["m8"] == ps.style_for(8)  # unchanged otherwise
    assert len({(s["color"], s["marker"], str(s["linestyle"])) for s in styles.values()}) == 15


def test_figures_are_saved_as_png_and_pdf(tmp_path, monkeypatch, real_cfg):
    import common.paths
    monkeypatch.setattr(common.paths, "figures_dir", lambda cfg: tmp_path / "figures")
    ps.apply()
    bar = ps.bar_figure(["Persistence", "LSTM"], [2.5, 2.3], [0.97, 0.98], xlabel="Test metrics")
    line = ps.line_figure([10, 20, 30], {"LSTM": [1, 2, 3], "GRU": [1.1, 2.1, 3.1]}, "Lead time (min)",
                          "RMSE", reference=("Persistence", [1.5, 2.3, 2.8]))
    matrix = pd.DataFrame(np.eye(3), index=list("abc"), columns=list("abc"))
    heat = ps.heatmap_figure(matrix, "Pairwise p-values")
    for fig, name in ((bar, "bars"), (line, "lines"), (heat, "heat")):
        png, pdf = ps.save(fig, real_cfg, name)
        assert png.stat().st_size > 0 and pdf.stat().st_size > 0 and png.stem == pdf.stem == name
    assert bar.get_size_inches()[0] == pytest.approx(ps.SINGLE_COLUMN_IN)
    assert tuple(heat.get_size_inches()) == pytest.approx(ps.HEATMAP_SIZE_IN)
