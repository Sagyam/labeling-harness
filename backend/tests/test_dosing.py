"""Task 1's draws and its reading rule (D127): notebooks/src/dosing.py.

It runs in the Colab notebook, not in the app, but it decides which clips every point trains on
and what the experiment may claim, both fixed before any run, so it is tested here."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "notebooks" / "src"))
dosing = importlib.import_module("dosing")


def _clip(voice: str, i: int, seconds: float = 60.0, episode: str | None = None) -> dict:
    episode = episode or f"ep_{voice}"
    return {
        "segment_id": f"{episode}_{voice}_{i:04d}",
        "episode_id": episode,
        "show_id": f"show_{episode}",
        "start_time": i * seconds,
        "end_time": (i + 1) * seconds,
        "speaker_turns": [{"start": 0.0, "end": seconds, "speaker": "S0", "voice": voice}],
    }


def _corpus() -> list[dict]:
    """Eight voices with 80, 70, ... 10 one-minute clips."""
    return [_clip(f"v{k}", i) for k in range(8) for i in range(80 - 10 * k)]


def _voices(rows: list[dict]) -> set[str]:
    return {dosing.main_voice(r) for r in rows}


# --- whose clip it is ----------------------------------------------------------------------------


def test_a_clip_belongs_to_the_voice_that_speaks_longest_in_it() -> None:
    row = _clip("a", 0, 10.0)
    row["speaker_turns"] = [
        {"start": 0.0, "end": 4.0, "speaker": "S0", "voice": "a"},
        {"start": 4.0, "end": 6.5, "speaker": "S1", "voice": "b"},
        {"start": 6.5, "end": 10.0, "speaker": "S1", "voice": "b"},
    ]
    assert dosing.main_voice(row) == "b"


def test_an_unlinked_speaker_is_its_own_voice_and_turns_stop_at_the_clip() -> None:
    row = _clip("a", 0, 10.0, episode="e1")
    row["speaker_turns"] = [
        {"start": 0.0, "end": 4.0, "speaker": "S0", "voice": "a"},
        {"start": 4.0, "end": 10.0, "speaker": "S1", "voice": None},
        {"start": 9.9, "end": 90.0, "speaker": "S0", "voice": "a"},
    ]
    assert dosing.main_voice(row) == "e1:S1"


def test_a_clip_without_turns_is_refused() -> None:
    row = _clip("a", 0)
    row["speaker_turns"] = []
    with pytest.raises(ValueError, match="no speaker turns"):
        dosing.main_voice(row)


# --- the points ----------------------------------------------------------------------------------


def test_the_hours_curve_holds_its_voices() -> None:
    draws = dosing.draw_points(_corpus())
    held = _voices(draws["hours100"])
    assert held == {"v0", "v1"}  # a quarter of eight, the ones with the most hours
    assert _voices(draws["cross"]) == _voices(draws["hours50"]) == held
    hours = {k: dosing.hours(v) for k, v in draws.items()}
    assert hours["hours100"] == pytest.approx(150 / 60)
    assert hours["hours50"] == pytest.approx(hours["hours100"] / 2, abs=2 / 60)
    assert hours["cross"] == pytest.approx(hours["hours100"] / 4, abs=2 / 60)


def test_the_voices_curve_holds_its_hours() -> None:
    draws = dosing.draw_points(_corpus())
    assert len(_voices(draws["voices50"])) == 4
    assert len(_voices(draws["voices100"])) == 8
    for name in ("voices50", "voices100"):
        assert dosing.hours(draws[name]) == pytest.approx(dosing.hours(draws["cross"]), abs=8 / 60)


def test_more_hours_keep_every_clip_of_fewer_and_more_voices_keep_every_voice() -> None:
    draws = dosing.draw_points(_corpus())
    ids = {k: {r["segment_id"] for r in v} for k, v in draws.items()}
    assert ids["cross"] < ids["hours50"] < ids["hours100"]
    assert _voices(draws["cross"]) < _voices(draws["voices50"]) < _voices(draws["voices100"])


def test_hours_are_spread_evenly_and_a_short_voice_gives_all_it_has() -> None:
    rows = [_clip("long", i) for i in range(100)] + [_clip("short", i) for i in range(5)]
    got = dosing.fill(rows, ["long", "short"], 30 / 60)
    per = [sum(dosing.main_voice(r) == v for r in got) for v in ("long", "short")]
    assert per == [25, 5]


def test_a_voices_share_is_spread_over_its_recordings() -> None:
    """The first minutes of one recording are one topic: a voice with several gives from each."""
    rows = [_clip("a", i, episode=f"e{e}") for e in range(3) for i in range(20)]
    got = dosing.fill(rows, ["a"], 9 / 60)
    assert {r["episode_id"] for r in got} == {"e0", "e1", "e2"}


def test_the_draw_does_not_depend_on_the_order_of_the_rows() -> None:
    rows = _corpus()
    a, b = dosing.draw_points(rows), dosing.draw_points(rows[::-1])
    assert {k: dosing.digest(v) for k, v in a.items()} == {
        k: dosing.digest(v) for k, v in b.items()
    }


def test_a_draw_that_is_not_the_one_fixed_is_refused() -> None:
    draws = dosing.draw_points(_corpus())
    fixed = {k: dosing.digest(v) for k, v in draws.items()}
    dosing.check_draws(draws, fixed)
    with pytest.raises(ValueError, match="hours50"):
        dosing.check_draws({**draws, "hours50": draws["hours50"][1:]}, fixed)


def test_describe_counts_hours_voices_and_shows() -> None:
    d = dosing.describe([_clip("a", 0, 1800.0), _clip("b", 0, 1800.0)])
    assert (d["hours"], d["clips"], d["voices"], d["shows"], d["episodes"]) == (1.0, 2, 2, 2, 2)
    assert d["effective_voices"] == pytest.approx(2.0)


def test_attach_copies_turns_and_show_from_the_analytics_export(tmp_path: Path) -> None:
    path = tmp_path / "analytics.jsonl"
    turns = [{"start": 0.0, "end": 1.0, "speaker": "S0", "voice": "v1"}]
    path.write_text(json.dumps({"segment_id": "x", "show_id": "s", "speaker_turns": turns}) + "\n")
    rows = [{"segment_id": "x"}]
    dosing.attach(path, rows)
    assert rows[0]["speaker_turns"] == turns and rows[0]["show_id"] == "s"
    with pytest.raises(ValueError, match="1 clip"):
        dosing.attach(path, [{"segment_id": "missing"}])


# --- every point takes the full run's steps ------------------------------------------------------


def test_a_small_draw_repeats_until_the_epoch_holds_the_full_runs_audio() -> None:
    rows = [_clip("a", i, 10.0) for i in range(6)]
    seen = []

    def one_pass(k: int) -> list[list[int]]:
        seen.append(k)
        return [[0, 1], [2, 3], [4, 5]]

    batches = dosing.fill_epoch(rows, 150.0, one_pass)
    assert seen == [0, 1, 2]  # 60 s a pass
    assert sum(len(b) for b in batches) * 10.0 == 160.0  # whole micro-batches, first past 150 s
    with pytest.raises(ValueError, match="no audio"):
        dosing.fill_epoch(rows, 150.0, lambda k: [])


# --- reading it ----------------------------------------------------------------------------------


def _counts(errors: int, n: int = 40) -> dict[str, list[int]]:
    return {f"c{i}": [errors + i % 2, 100] for i in range(n)}


def _gold(n: int = 40) -> list[dict]:
    return [{"segment_id": f"c{i}", "episode_id": f"e{i // 2}"} for i in range(n)]


def test_seeds_of_one_point_are_averaged_clip_by_clip() -> None:
    assert dosing.mean_counts([{"c": [2, 10]}, {"c": [5, 10]}]) == {"c": [3.5, 10]}
    with pytest.raises(ValueError, match="same clips"):
        dosing.mean_counts([{"c": [2, 10]}, {"d": [5, 10]}])


def test_the_gain_is_given_per_doubling() -> None:
    got = dosing.read_axis(_gold(), _counts(12), _counts(8), doublings=2.0)
    assert got["per_doubling"] == pytest.approx([2.0, 2.0, 2.0])
    assert got["verdict"] == "pays"


@pytest.mark.parametrize(
    ("interval", "verdict"),
    [
        ((0.30, 0.05, 0.60), "pays"),
        ((0.15, 0.01, 0.30), "pays"),
        ((0.05, -0.04, 0.14), "saturated"),
        ((-0.20, -0.50, 0.10), "saturated"),
        ((0.30, -0.05, 0.65), "undecided"),
        ((0.10, 0.02, 0.18), "undecided"),
    ],
)
def test_the_verdict_separates_no_gain_from_not_measured(interval, verdict) -> None:
    """D109's floor per doubling, clear of zero: pays. An interval wholly under the floor:
    saturated. Anything else is undecided: gold could not resolve it, which is not saturation."""
    assert dosing.verdict(*interval) == verdict
