"""Run 03f_Flex_Dosing on Modal's A100s, for when Colab has none (D127).

It runs the notebook committed here, cell by cell (`notebooks/src/cellrunner.py`): the results go to
the Hugging Face folder the notebook names, and a run that is already there is skipped, so the
command can be given again after a failure. Everything a run writes is also kept on the Modal
volume `nepanglish-dosing`, so a failed upload does not lose a trained model. `--detach` keeps
the work going when this machine disconnects.

    modal run --detach scripts/modal_dosing.py --smoke             # every cell, in one container
    modal run --detach scripts/modal_dosing.py --runs all          # one container per run
    modal run --detach scripts/modal_dosing.py --runs report       # once every run is in

The Modal secret `nepanglish-hf-write` holds an `HF_TOKEN` that can read the dataset and write to
the Flex model repo. An A100 with these cores and this memory bills about $2.70 an hour.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "notebooks" / "03f_Flex_Dosing.ipynb"
RUNNER = HERE.parent / "notebooks" / "src" / "cellrunner.py"
RUNS = (
    'dose("cross")',
    'dose("voices100")',
    'dose("hours100")',
    'dose("cross", seed=1)',
    'dose("voices50")',
    'dose("hours50")',
)

app = modal.App("nepanglish-dosing")
volume = modal.Volume.from_name("nepanglish-dosing", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    # The versions Flex was trained and exported with on Colab: the playground's torch and the
    # teacher's config.json.
    .pip_install(
        "torch==2.11.0",
        "torchaudio==2.11.0",
        "transformers==5.17.0",
        "safetensors==0.8.0",
        "sentencepiece==0.2.2",
        "soundfile==0.14.0",
        "numpy==2.1.3",
        "scipy",  # evalkit resamples the public sets with it, and falls back to ffmpeg silently
        "rapidfuzz==3.14.6",
        "duckdb==1.5.6",
        "pyarrow",
        "requests",
        "PyYAML==6.0.3",
        "ipython",
    )
    # Off Colab the notebook works in ./.cache-ft, and its kit cells write to /content/ft
    .run_commands(
        "mkdir -p /content/.cache-ft && ln -s /content/.cache-ft /content/ft",
        # Colab has these ready; a package missing here is found now, not an hour into a GPU run
        "python -c 'import duckdb, huggingface_hub, IPython, numpy, pyarrow.parquet, rapidfuzz,"
        " requests, safetensors, scipy.signal, sentencepiece, soundfile, torchaudio,"
        " transformers, yaml'",
    )
    .workdir("/content")
)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=6,
    memory=32 * 1024,
    timeout=5 * 3600,
    max_containers=len(RUNS),
    secrets=[modal.Secret.from_name("nepanglish-hf-write")],
    volumes={"/content/.cache-ft/out": volume},
)
def run_cells(notebook: str, runner: str, smoke: bool, only: list[str]) -> None:
    # A process of its own: the DataLoader forks its workers, which Modal's client threads do not
    # survive, and the GPU is freed when it ends.
    Path("/tmp/notebook.ipynb").write_text(notebook, "utf-8")
    Path("/tmp/cellrunner.py").write_text(runner, "utf-8")
    command = [sys.executable, "-u", "/tmp/cellrunner.py", "/tmp/notebook.ipynb"]
    command += ["--smoke"] if smoke else []
    command += ["--only", *only] if only else []
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(smoke: bool = False, runs: str = "") -> None:
    if smoke == bool(runs):
        raise SystemExit("give --smoke, or --runs all, report, or a list such as cross,hours50")
    if (
        smoke or runs == "report"
    ):  # every cell: a finished run is skipped, so this reaches the report
        parts: list[list[str]] = [[]]
    elif runs == "all":
        parts = [[r] for r in RUNS]
    else:
        parts = [[r for r in RUNS if r == f'dose("{name}")'] for name in runs.split(",")]
        if not all(parts):
            raise SystemExit(f"unknown run in {runs!r}")
    args = (NOTEBOOK.read_text("utf-8"), RUNNER.read_text("utf-8"), smoke)
    calls = [run_cells.spawn(*args, part) for part in parts]
    failed = 0
    for part, call in zip(parts, calls, strict=True):
        try:
            call.get()
            print("done:", part or "every cell")
        except Exception as exc:  # one run's failure must not hide another's result
            failed += 1
            print("FAILED:", part or "every cell", type(exc).__name__, exc)
    if failed:
        raise SystemExit(f"{failed} of {len(parts)} failed")
