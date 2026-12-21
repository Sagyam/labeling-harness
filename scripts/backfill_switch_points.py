#!/usr/bin/env python
"""Split finished runs' WER at code-switch points (task 2), from the error files on the hub.

  uv run --no-sync --project backend --with huggingface_hub python scripts/backfill_switch_points.py
  ... backfill_switch_points.py --dry-run
  ... backfill_switch_points.py --run Sagyam/nepanglish-asr-flex-ft:flex-2026-09-30/base

For each run, every `harness/errors/<set>.parquet` is read and the run's `<split>_metrics.json`
and `benchmarks/<set>.json` gain `breakdown.switch` (`evalkit.add_switch_points`), split by word
rarity with the dataset's `harness/word_counts.json`: nothing is decoded or scored again. The error
rows hold every aligned pair, matches included, so they are the whole denominator. One commit per
repo.

The default runs are every run 09_Report reads: each folder with a `result.json` under the
teacher's Flex prefix and under the students' prefix.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

# Importing _bootstrap puts backend/ on sys.path, so `app` is importable below.
from _bootstrap import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "notebooks" / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import evalkit
from backfill_rarity import DATASET_REPO, FLEX_REPO, backfill

STUDENTS_REPO = "Sagyam/nepanglish-asr-students"
STUDENTS_PREFIX = "students-2026-09-30"


def every_run(api) -> list[str]:
    """`repo:prefix/run` for every run 09_Report reads."""
    from huggingface_hub import hf_hub_download

    teacher = json.loads(Path(hf_hub_download(FLEX_REPO, "teacher.json")).read_text("utf-8"))
    flex_prefix = teacher["run"].rsplit("/", 1)[0]
    found = []
    for repo, prefix in ((FLEX_REPO, flex_prefix), (STUDENTS_REPO, STUDENTS_PREFIX)):
        runs = sorted(
            {
                f.split("/")[1]
                for f in api.list_repo_files(repo)
                if f.startswith(prefix + "/") and f.endswith("/result.json") and f.count("/") == 2
            }
        )
        found += [f"{repo}:{prefix}/{run}" for run in runs]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", help="repo:folder; default: every report run")
    parser.add_argument("--dry-run", action="store_true", help="compute and print, upload nothing")
    parser.add_argument("--work", type=Path, help="where to keep the files (default: a temp dir)")
    args = parser.parse_args(argv)
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi()
    counts = Path(hf_hub_download(DATASET_REPO, evalkit.WORD_COUNTS_FILE, repo_type="dataset"))
    with tempfile.TemporaryDirectory() as tmp:
        work = args.work or Path(tmp)
        by_repo: dict[str, list[tuple[str, Path]]] = {}
        for spec in args.run or every_run(api):
            repo, files = backfill(
                api, spec, work / "runs", lambda out: evalkit.add_switch_points(out, counts)
            )
            by_repo.setdefault(repo, []).extend(files)
        if args.dry_run:
            return 0
        for repo, files in by_repo.items():
            commit = api.create_commit(
                repo_id=repo,
                operations=[CommitOperationAdd(r, str(p)) for r, p in files],
                commit_message=f"breakdowns split at code-switch points, {len(files)} files",
            )
            print(f"{repo}: {commit.commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
