"""Task 1 of the final scope (D125, D127): what Flex gains from more hours, and from more voices.

Two curves over the train split that cross at one point:

  * `cross`, `hours50`, `hours100`: the quarter of the voices with the most hours, at 25, 50 and
    100% of those voices' hours;
  * `cross`, `voices50`, `voices100`: the hours of `cross`, spread over 25, 50 and 100% of voices.

A clip belongs to its main voice, the linked voice (D87) that speaks longest in it. The unit drawn
is a clip and not an episode: 5 voices in 6 are in one recording only, so whole episodes cannot
give the same people more hours. Hours are spread evenly: every voice gives up to one cap, and a
voice with less gives all it has. A larger draw of the same voices holds every clip of a smaller.

Every point then trains for the full run's audio per epoch (`fill_epoch`), so a point differs from
another in its data and not in its optimizer steps. The rule that reads the curves (`verdict`)
was written before any run. Standard library and sweep.py only, so it is tested from backend/tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import sweep

#: name: (share of voices, share of the held voices' hours).
POINTS: dict[str, tuple[float, float]] = {
    "cross": (0.25, 0.25),
    "hours50": (0.25, 0.5),
    "hours100": (0.25, 1.0),
    "voices50": (0.5, 0.25),
    "voices100": (1.0, 0.25),
}
#: The voices the hours curve holds.
HELD = 0.25


def seconds(row: Mapping[str, Any]) -> float:
    return row["end_time"] - row["start_time"]


def hours(rows: Sequence[Mapping[str, Any]]) -> float:
    return sum(map(seconds, rows)) / 3600


def attach(analytics: Path, rows: Sequence[dict]) -> None:
    """Copy each row's speaker turns and show from the analytics export: the training export
    carries neither. Raises when a row is not there."""
    want = {r["segment_id"]: r for r in rows}
    with Path(analytics).open(encoding="utf-8") as fh:
        for line in fh:
            a = json.loads(line)
            row = want.pop(a["segment_id"], None)
            if row is not None:
                row["speaker_turns"], row["show_id"] = a.get("speaker_turns"), a.get("show_id")
    if want:
        raise ValueError(f"{len(want)} clip(s) of the draw are not in the analytics export")


# --- the draw ------------------------------------------------------------------------------------


def voice_seconds(row: Mapping[str, Any]) -> Counter:
    """Seconds each voice speaks in a clip. A speaker the linker left out is a voice of its own."""
    end, spoken = seconds(row), Counter()
    for t in row.get("speaker_turns") or []:
        voice = t["voice"] or f"{row['episode_id']}:{t['speaker']}"
        spoken[voice] += max(0.0, min(t["end"], end) - max(t["start"], 0.0))
    return spoken


def main_voice(row: Mapping[str, Any]) -> str:
    """The voice that speaks longest in the clip, the first by name on a tie."""
    spoken = voice_seconds(row)
    if not spoken:
        raise ValueError(f"{row['segment_id']} has no speaker turns")
    return min(spoken, key=lambda v: (-spoken[v], v))


def _by_voice(rows: Sequence[dict]) -> dict[str, list[dict]]:
    """Each voice's clips in the order they are given out: the recordings of a voice in turn, each
    from its beginning, so a small share of a voice is not one recording's first topic."""
    recordings: dict[str, dict[str, list[dict]]] = {}
    for r in sorted(rows, key=lambda r: (r["episode_id"], r["start_time"], r["segment_id"])):
        recordings.setdefault(main_voice(r), {}).setdefault(r["episode_id"], []).append(r)
    out = {}
    for voice, episodes in recordings.items():
        turn = [(i, e, r) for e, clips in episodes.items() for i, r in enumerate(clips)]
        out[voice] = [r for _, _, r in sorted(turn, key=lambda t: t[:2])]
    return out


def ranked_voices(rows: Sequence[dict]) -> list[str]:
    """Every main voice, the one with the most hours first."""
    total: Counter = Counter()
    for r in rows:
        total[main_voice(r)] += seconds(r)
    return sorted(total, key=lambda v: (-total[v], v))


def fill(rows: Sequence[dict], voices: Sequence[str], target_h: float) -> list[dict]:
    """`target_h` hours of these voices' clips, spread evenly: the clips each voice starts within
    one cap, the cap being the largest that keeps the total within the target. Every voice gives
    at least its first clip."""
    by_voice = _by_voice(rows)
    starts = []  # (seconds of its voice given out before this clip, voice, clip)
    for voice in voices:
        given = 0.0
        for r in by_voice[voice]:
            starts.append((given, voice, r))
            given += seconds(r)
    out, total = [], 0.0
    for before, _, r in sorted(starts, key=lambda s: s[:2]):
        if before > 0 and total + seconds(r) > target_h * 3600 + 1e-6:
            break
        out.append(r)
        total += seconds(r)
    return out


def draw_points(
    rows: Sequence[dict], points: Mapping[str, tuple[float, float]] = POINTS
) -> dict[str, list[dict]]:
    """Each point's clips. Voices are taken in the order of their hours, so a point with more
    voices holds every voice of one with fewer."""
    ranked = ranked_voices(rows)

    def first(share: float) -> list[str]:
        return ranked[: max(1, math.floor(share * len(ranked) + 0.5))]

    held = set(first(HELD))
    held_h = hours([r for r in rows if main_voice(r) in held])
    return {name: fill(rows, first(v), h * held_h) for name, (v, h) in points.items()}


def digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """The first 16 hex digits of the sha256 of a draw's clip ids, in id order."""
    ids = "\n".join(sorted(r["segment_id"] for r in rows))
    return hashlib.sha256(ids.encode()).hexdigest()[:16]


def check_draws(draws: Mapping[str, Sequence[dict]], fixed: Mapping[str, str]) -> None:
    """Refuse draws that are not the ones written down before any run."""
    wrong = [n for n in {*draws, *fixed} if n not in draws or digest(draws[n]) != fixed.get(n)]
    if wrong:
        raise ValueError(f"not the draws that were fixed: {', '.join(sorted(wrong))}")


def describe(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A draw's size: hours, clips, main voices, the voices heard at all for 30 s or more, the
    effective number of voices (the exponential of the entropy of their seconds), recordings and
    shows, and its digest."""
    spoken: Counter = Counter()
    for r in rows:
        spoken.update(voice_seconds(r))
    total = sum(spoken.values())
    entropy = -sum(s / total * math.log(s / total) for s in spoken.values() if s > 0)
    return {
        "hours": round(hours(rows), 2),
        "clips": len(rows),
        "voices": len({main_voice(r) for r in rows}),
        "voices_heard": sum(s >= 30 for s in spoken.values()),
        "effective_voices": round(math.exp(entropy), 1),
        "episodes": len({r["episode_id"] for r in rows}),
        "shows": len({r["show_id"] for r in rows}),
        "digest": digest(rows),
    }


# --- training ------------------------------------------------------------------------------------


def fill_epoch(
    rows: Sequence[Mapping[str, Any]], target_s: float, one_pass: Callable[[int], list[list[int]]]
) -> list[list[int]]:
    """One epoch's micro-batches over a draw: whole passes, `one_pass(k)` batching the k-th anew,
    until they hold `target_s` seconds of audio, the full train split's. The last is cut short."""
    out: list[list[int]] = []
    total, k = 0.0, 0
    while total < target_s:
        batches = one_pass(k)
        if not batches:
            raise ValueError("a pass over the draw holds no audio")
        for b in batches:
            if total >= target_s:
                break
            out.append(b)
            total += sum(seconds(rows[i]) for i in b)
        k += 1
    return out


# --- reading the curves --------------------------------------------------------------------------


def mean_counts(runs: Sequence[Mapping[str, Sequence[float]]]) -> dict[str, list[float]]:
    """Per-clip `[errors, words]` averaged over a point's seeds."""
    if any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError("the seeds did not score the same clips")
    n = len(runs)
    return {c: [sum(run[c][0] for run in runs) / n, words] for c, (_, words) in runs[0].items()}


def verdict(point: float, low: float, high: float, floor: float = sweep.MIN_NOISE) -> str:
    """What an axis did, from its gain per doubling and the 95% interval (D127, before any run).

    `pays`: at least `floor` points (D109) and clear of zero. `saturated`: the whole interval is
    under the floor, so a gain worth having is ruled out. Otherwise `undecided`: gold could not
    resolve it, which is not the same as no gain."""
    if point >= floor and low > 0:
        return "pays"
    return "saturated" if high < floor else "undecided"


def gain(
    rows: Sequence[Mapping[str, Any]],
    worse: Mapping[str, Sequence[float]],
    better: Mapping[str, Sequence[float]],
) -> tuple[float, float, float]:
    """WER(worse) - WER(better) on these clips with its 95% interval, episodes resampled: above
    zero, `better` is better."""

    def clips(run: Mapping[str, Sequence[float]]) -> list[dict]:
        return [dict(zip(("errors", "words"), run[r["segment_id"]], strict=True)) for r in rows]

    return sweep.paired_bootstrap(clips(better), clips(worse), [r["episode_id"] for r in rows])


def read_axis(
    rows: Sequence[Mapping[str, Any]],
    small: Mapping[str, Sequence[float]],
    large: Mapping[str, Sequence[float]],
    doublings: float,
) -> dict[str, Any]:
    """One curve from its smallest point to its largest: the gain, the gain per doubling of what
    the axis counts, each with its interval, and the verdict."""
    total = gain(rows, small, large)
    per = [x / doublings for x in total]
    return {
        "gain": list(total),
        "doublings": doublings,
        "per_doubling": per,
        "verdict": verdict(*per),
    }
