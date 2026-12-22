"""Running a committed notebook outside Colab (D127): notebooks/src/cellrunner.py."""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "notebooks" / "src"))
cellrunner = importlib.import_module("cellrunner")


def _notebook(*sources: str) -> str:
    cells = [{"cell_type": "markdown", "source": "# title"}]
    cells += [{"cell_type": "code", "source": s} for s in sources]
    return json.dumps({"cells": cells})


NB = _notebook("SMOKE = False", "load()", 'dose("a")', 'dose("b")', "report()")


def test_every_code_cell_runs_as_committed() -> None:
    assert cellrunner.code_cells(NB) == [
        "SMOKE = False",
        "load()",
        'dose("a")',
        'dose("b")',
        "report()",
    ]


def test_a_smoke_run_changes_only_the_switch() -> None:
    assert cellrunner.code_cells(NB, smoke=True)[0] == "SMOKE = True"
    assert cellrunner.code_cells(NB, smoke=True)[1:] == cellrunner.code_cells(NB)[1:]
    with pytest.raises(ValueError, match="SMOKE"):
        cellrunner.code_cells(_notebook("x = 1"), smoke=True)


def test_one_run_leaves_out_the_others_and_the_report() -> None:
    assert cellrunner.code_cells(NB, only=['dose("b")']) == [
        "SMOKE = False",
        "load()",
        'dose("b")',
    ]
    with pytest.raises(ValueError, match="no such run"):
        cellrunner.code_cells(NB, only=['dose("c")'])


def test_modal_starts_every_run_the_notebook_has() -> None:
    script = (_ROOT / "scripts" / "modal_dosing.py").read_text("utf-8")
    listed = re.findall(r"^    '(dose\(.*\))',$", script, flags=re.M)
    cells = cellrunner.code_cells(
        (_ROOT / "notebooks" / "03f_Flex_Dosing.ipynb").read_text("utf-8")
    )
    assert listed == [c for c in cells if c.startswith("dose(")]
