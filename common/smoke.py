"""Smoke run of a notebook on a temporary copy with the trial config (spec SS0c, CF4).

    python -m common.smoke lstm-gru-models/notebooks/lstm_sampling.ipynb [more notebooks ...]
    python -m common.smoke --config config_trial.yml <notebook>

The notebook's code cells run in order in one Python process, with every
`load_config(root=REPO_ROOT)` replaced by `load_config("<trial config>", root=REPO_ROOT)`,
so all outputs go to the trial folders (results_trial/, models_trial/). The notebook file
and its saved outputs are never written, and nothing reaches the thesis results.
Shell (`!`) and magic (`%`) lines are skipped. Run it from the repo root, in the
environment the notebook will run in.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

TRIAL_CONFIG = "config_trial.yml"


def smoke(notebook: Path, config: str) -> bool:
    """Run the notebook's code cells against `config`; True when every cell ran."""
    notebook = notebook.resolve()
    cells = [c for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    namespace = {"__name__": "__main__"}
    here = os.getcwd()
    os.chdir(notebook.parent)
    start = time.time()
    try:
        for i, cell in enumerate(cells):
            source = "\n".join(line for line in "".join(cell["source"]).splitlines()
                               if not line.lstrip().startswith(("!", "%")))
            source = source.replace("load_config(root=REPO_ROOT)", f"load_config({config!r}, root=REPO_ROOT)")
            if "load_config(" in source and config not in source:
                raise RuntimeError(f"code cell {i} loads a config other than the trial config; not run (CF4)")
            exec(compile(source, f"{notebook.name}[code cell {i}]", "exec"), namespace)
    except Exception:
        traceback.print_exc()
        print(f"SMOKE FAILED: {notebook.name}, code cell {i} ({time.time() - start:.0f} s)")
        return False
    finally:
        os.chdir(here)
    print(f"SMOKE OK: {notebook.name} ({len(cells)} code cells, {time.time() - start:.0f} s)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebooks", nargs="+", type=Path)
    parser.add_argument("--config", default=TRIAL_CONFIG, help="trial config at the repo root (CF4)")
    args = parser.parse_args(argv)
    if Path(args.config).name == "config.yml":
        parser.error("smoke runs never use config.yml (CF4)")
    results = [smoke(nb, args.config) for nb in args.notebooks]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
