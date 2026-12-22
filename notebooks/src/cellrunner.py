"""Run a committed notebook's code cells outside Colab, top to bottom, as they are.

`scripts/modal_dosing.py` starts this inside a GPU container when Colab has no GPU to give. The
cells are not rewritten: only Config's `SMOKE` is switched on for a smoke run, and the cells that
start one training run each (`dose(...)`) can be narrowed to some of them, so several containers
share the work. The first cell that fails ends the process with an error.

    python cellrunner.py notebook.ipynb [--smoke] [--only 'dose("cross")' ...]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

#: How a cell that starts one training run begins.
RUN = "dose("


def code_cells(notebook: str, *, smoke: bool = False, only: Sequence[str] = ()) -> list[str]:
    """The code cells to run, in order.

    With `only`, the run cells not named are left out, and so is everything after the last run
    cell: the report reads every run, so it waits for a pass that names none."""
    cells = [
        "".join(c["source"]) for c in json.loads(notebook)["cells"] if c["cell_type"] == "code"
    ]
    if smoke:
        if cells[0].count("SMOKE = False") != 1:
            raise ValueError("the first code cell does not hold one `SMOKE = False`")
        cells[0] = cells[0].replace("SMOKE = False", "SMOKE = True")
    if not only:
        return cells
    runs = [i for i, c in enumerate(cells) if c.startswith(RUN)]
    unknown = set(only) - {cells[i] for i in runs}
    if unknown:
        raise ValueError(f"no such run cell: {', '.join(sorted(unknown))}")
    return [c for i, c in enumerate(cells[: runs[-1] + 1]) if i not in runs or c in only]


def run(cells: Sequence[str]) -> None:
    from IPython.core.history import HistoryManager
    from IPython.core.interactiveshell import InteractiveShell

    HistoryManager.enabled = False
    shell = InteractiveShell.instance()
    for i, source in enumerate(cells):
        head = source.lstrip().splitlines()[0][:80]
        print(f"--- cell {i + 1}/{len(cells)}: {head}", flush=True)
        t0 = time.perf_counter()
        result = shell.run_cell(source)
        if not result.success:
            raise SystemExit(f"cell {i + 1} failed: {head}")
        print(f"--- ok, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()
    run(code_cells(args.notebook.read_text("utf-8"), smoke=args.smoke, only=args.only))
