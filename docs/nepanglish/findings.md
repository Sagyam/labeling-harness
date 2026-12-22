# ASR findings

What the ASR work on the Nepanglish corpus has measured so far. What is still to do lives in
[roadmap.md](roadmap.md). Each current model's scores at every stage, and the notes of its own runs,
are in its score card, [score-cards/](score-cards/); this file keeps what is learned across models.

Experiment code is discarded after each run, so these notes are the record. The raw artefacts
behind them were on Google Drive under `MyDrive/nepanglish-asr/`:
- the weights of every fine-tune;
- per-clip outputs of the decoder search and the learning curve;
- the diarization run.

That folder was **deleted on 2026-09-15** at the owner's request, so the numbers below can no
longer be re-derived from those files.

What survives:
- **The current models.** The 2026-09-30 runs (base, vanilla-s0, vanilla-s1) in
  `Sagyam/nepanglish-asr-flex-ft` under `flex-2026-09-30/`: bf16 weights for both vanilla seeds
  and for the teacher, blend-075 (with its int8 CPU export), and every run's transcripts, metrics
  and error rows (the 03c stages and the other 03d blends without weights). Base and vanilla-s1
  are also imported into the harness, and blend-075's files are staged in
  `data/models/asr/` for import. Every model before them was deleted on 2026-10-03, from the harness and the hub
  (the 2026-09-22 sweep, the 2026-09-17 model, the 2026-09-27 public-set runs, the 2026-09-24
  step-0 students), with the hubs' history squashed: they were scored on exports that no longer exist, so the numbers below are
  their only record.
- **The students.** `Sagyam/nepanglish-asr-students` under `students-2026-09-30/`: 06a's two
  Whisper stages and 06c's two IndicConformer stages from 2026-10-04, 06d's two Parakeet
  stages from 2026-10-05, 06f's two Conformer stages from 2026-10-05/06, 07a's two Gemma 4
  E2B stages from 2026-10-07/08, 06e's two Omnilingual CTC stages from 2026-10-09, and 07b's
  two Omnilingual LLM-ASR stages from 2026-10-20 (weights, transcripts, metrics, error rows;
  06f and 07a also `fit_check.json`).
- **The dosing runs.** `Sagyam/nepanglish-asr-flex-ft` under `flex-2026-09-30-dosing/`: 03f's six
  fine-tunes from 2026-12-22 (transcripts, metrics, error rows; no weights) and `dosing.json`.
- **The diarization run.** `exports/flex-eval/diarization.json` is the only copy of the file, and
  `exports/` is gitignored. Its turns are also imported into the database (D78).

Folded WER is computed by `app/services/fold.py`. Every number names its fold version: `fold-v1`
until 2026-09-15, `fold-v2` (D84) until 2026-09-17, `fold-v3` (D89) until 2026-10-02, `fold-v4`
(D112) since.

---

## More hours still pay; more voices at the same hours are undecided (2026-12-22)

Task 1 (D125, D127): does Flex gain more from more hours of the same people, or from more people in
the same hours? Six fine-tunes on nested draws of the 2026-09-30 train split (`03f_Flex_Dosing`,
Modal A100-40GB), 03a's recipe, the same optimizer steps at every point, best epoch by val, fold-v4.
The rule and the draws were fixed before the runs.

| Point | Hours | Voices | Shows | Gold (S / D / I) | Gold raw | Clean gold (S / D / I) | Val (S / D / I) |
|---|---|---|---|---|---|---|---|
| `cross`, seed 0 | 8.71 | 43 | 30 | 11.87 (7.67 / 2.61 / 1.59) | 16.87 | 7.18 (5.16 / 1.11 / 0.91) | 7.64 (5.06 / 1.41 / 1.17) |
| `cross`, seed 1 | 8.71 | 43 | 30 | 11.86 (7.75 / 2.55 / 1.56) | 16.73 | 7.18 (5.16 / 1.15 / 0.87) | 7.64 (5.07 / 1.40 / 1.17) |
| `hours50` | 17.41 | 43 | 30 | 11.42 (7.35 / 2.51 / 1.56) | 16.15 | 6.76 (4.89 / 1.07 / 0.80) | 7.29 (4.82 / 1.36 / 1.11) |
| `hours100` | 34.83 | 43 | 30 | 11.29 (7.25 / 2.57 / 1.47) | 16.16 | 6.66 (4.84 / 1.05 / 0.78) | 7.34 (4.84 / 1.42 / 1.08) |
| `voices50` | 8.71 | 87 | 50 | 11.82 (7.63 / 2.60 / 1.59) | 16.71 | 7.03 (5.07 / 1.06 / 0.91) | 7.65 (5.05 / 1.42 / 1.19) |
| `voices100` | 8.71 | 173 | 73 | 11.63 (7.51 / 2.42 / 1.71) | 16.47 | 6.97 (5.06 / 1.00 / 0.90) | 7.64 (5.07 / 1.36 / 1.21) |

Clean gold is the clips with no overlapped speech.

**WER points gained per doubling**, paired by clip, 95% interval over episodes. The verdict is gold's; the other
two columns are shown beside it and decide nothing (val shares voices with train).

| Axis | Doublings | Gold | Clean gold | Val | Verdict |
|---|---|---|---|---|---|
| Hours, 43 voices held | 2.0 | +0.29 [+0.17, +0.43] | +0.26 [+0.15, +0.37] | +0.15 [+0.08, +0.23] | **pays** |
| Voices, 8.7 h held | 2.0 | +0.12 [−0.04, +0.27] | +0.10 [−0.03, +0.23] | +0.00 [−0.08, +0.08] | **undecided** |
| Hours, every voice (`voices100` to 03a's vanilla) | 2.6 | +0.21 [+0.08, +0.36] | +0.20 [+0.10, +0.31] | +0.18 [+0.07, +0.29] | **pays** |

- **Hours pay, on both hour axes.** The first doubling did most of it: 8.7 to 17.4 h gained +0.44
  [+0.26, +0.62], 17.4 to 34.8 h +0.13 [−0.14, +0.44]. That may be a curve flattening or one seed's
  noise; the runs cannot tell.
- **The gains are small because Flex starts close.** With none of our data it scores 13.79 on gold,
  with all of it 11.12, so 2.7 points is the whole range. A doubling of hours removes about 2.5% of
  the errors `cross` makes. Gold resolves this: its interval rules out a gain of a point or more per
  doubling between 8.7 and 34.8 h.
- **Undecided does not mean voices do nothing.** The interval holds both zero and gains above the
  0.15 floor.
- **Four times the hours against four times the voices**, from the same start: hours ahead by 0.34
  [−0.07, +0.76] on gold, which includes zero, by 0.30 [+0.01, +0.62] on clean gold and by 0.30
  [+0.10, +0.48] on val.
- **Most of fine-tuning's gain comes from the first 8.7 hours.** Base Flex is 13.79 on gold,
  `cross` 11.87 and vanilla-s1 on all 51.27 h 11.12: about 70% of the gain from 17% of the hours.
- **The seeds agree**: 0.01 apart on gold [−0.16, +0.18], clean gold and val alike.

**By word rarity, on gold** (errors per 100 of the bucket's own reference words, D123):

| Point | never | 1-9 | 10-49 | 50-99 | 100+ |
|---|---|---|---|---|---|
| `cross`, seed 0 | 31.74 | 18.94 | 12.39 | 10.46 | 9.45 |
| `cross`, seed 1 | 31.36 | 19.63 | 12.09 | 10.32 | 9.44 |
| `hours50` | 30.55 | 18.10 | 11.86 | 10.32 | 9.09 |
| `hours100` | 29.16 | 18.04 | 11.35 | 9.59 | 9.18 |
| `voices50` | 30.17 | 19.05 | 11.99 | 11.05 | 9.50 |
| `voices100` | 30.02 | 18.73 | 11.92 | 10.21 | 9.36 |

The buckets are D123's (full train labels plus the teacher's), not each draw's own counts. Before
the runs, the share of clean-gold words missing from a draw's labels was counted: 18.0% at `cross`,
10.6% at `hours100`, 17.6% at `voices100`. Hours paying fits the prediction that gain follows
vocabulary, but hours bring more of everything, so this does not show vocabulary to be the cause.
`hours100` is lower than `cross` in every bucket, common words included.

**Public sets** (folded WER with S / D / I; the change is from `cross` seed 0, lower is better):

| Set | Point | WER (S / D / I) | Raw | Change [95%] |
|---|---|---|---|---|
| FLEURS | `cross`, seed 0 | 12.13 (8.90 / 1.40 / 1.82) | 26.11 |  |
| FLEURS | `cross`, seed 1 | 12.13 (8.90 / 1.40 / 1.83) | 26.22 | +0.01 [−0.20, +0.20] |
| FLEURS | `hours50` | 11.79 (8.64 / 1.40 / 1.75) | 26.45 | −0.34 [−0.62, −0.07] |
| FLEURS | `hours100` | 11.97 (8.71 / 1.43 / 1.82) | 26.48 | −0.16 [−0.46, +0.14] |
| FLEURS | `voices50` | 11.72 (8.53 / 1.40 / 1.80) | 27.02 | −0.40 [−0.72, −0.11] |
| FLEURS | `voices100` | 11.61 (8.50 / 1.34 / 1.78) | 26.39 | −0.52 [−0.86, −0.16] |
| SLR54 | `cross`, seed 0 | 9.08 (7.44 / 0.56 / 1.08) | 20.64 |  |
| SLR54 | `cross`, seed 1 | 8.79 (7.15 / 0.52 / 1.13) | 20.26 | −0.28 [−0.45, −0.12] |
| SLR54 | `hours50` | 8.28 (6.72 / 0.52 / 1.04) | 19.92 | −0.80 [−0.98, −0.61] |
| SLR54 | `hours100` | 8.67 (6.86 / 0.55 / 1.26) | 20.18 | −0.41 [−0.92, +0.43] |
| SLR54 | `voices50` | 8.50 (6.97 / 0.53 / 1.00) | 20.16 | −0.58 [−0.79, −0.39] |
| SLR54 | `voices100` | 8.10 (6.64 / 0.48 / 0.98) | 19.32 | −0.97 [−1.19, −0.76] |
| Common Voice | `cross`, seed 0 | 9.77 (8.26 / 1.05 / 0.47) | 25.31 |  |
| Common Voice | `cross`, seed 1 | 9.54 (8.38 / 0.81 / 0.35) | 25.07 | −0.23 [−0.69, +0.19] |
| Common Voice | `hours50` | 9.13 (7.91 / 0.87 / 0.35) | 25.60 | −0.64 [−1.52, +0.00] |
| Common Voice | `hours100` | 8.78 (7.56 / 0.93 / 0.29) | 25.54 | −0.99 [−1.55, −0.41] |
| Common Voice | `voices50` | 9.19 (7.80 / 1.05 / 0.35) | 25.31 | −0.58 [−1.30, +0.08] |
| Common Voice | `voices100` | 8.55 (7.45 / 0.87 / 0.23) | 24.37 | −1.22 [−2.30, −0.28] |
| IndicVoices | `cross`, seed 0 | 13.32 (8.93 / 2.22 / 2.17) | 31.47 |  |
| IndicVoices | `cross`, seed 1 | 13.12 (8.80 / 2.21 / 2.12) | 31.32 | −0.20 [−0.37, −0.02] |
| IndicVoices | `hours50` | 13.37 (8.57 / 2.13 / 2.66) | 31.72 | +0.05 [−0.73, +1.14] |
| IndicVoices | `hours100` | 12.97 (8.52 / 2.13 / 2.33) | 30.96 | −0.35 [−0.98, +0.63] |
| IndicVoices | `voices50` | 12.87 (8.61 / 2.17 / 2.09) | 31.04 | −0.45 [−0.74, −0.15] |
| IndicVoices | `voices100` | 12.59 (8.53 / 2.02 / 2.04) | 30.92 | −0.73 [−1.02, −0.45] |
| nepali_cs | `cross`, seed 0 | 12.76 (7.10 / 1.48 / 4.18) | 24.53 |  |
| nepali_cs | `cross`, seed 1 | 12.76 (6.99 / 1.51 / 4.26) | 24.30 | +0.00 [−0.28, +0.35] |
| nepali_cs | `hours50` | 12.20 (6.70 / 1.40 / 4.10) | 23.86 | −0.57 [−1.14, −0.22] |
| nepali_cs | `hours100` | 12.08 (6.62 / 1.56 / 3.90) | 24.07 | −0.69 [−1.29, −0.32] |
| nepali_cs | `voices50` | 12.53 (6.73 / 1.49 / 4.31) | 23.65 | −0.24 [−0.73, +0.20] |
| nepali_cs | `voices100` | 12.81 (7.07 / 1.30 / 4.44) | 24.14 | +0.04 [−0.84, +0.68] |

- **Off our own corpus the order partly turns round.** `voices100` is lowest on FLEURS, SLR54,
  Common Voice and IndicVoices; `hours100` is lowest on the code-switched `nepali_cs`. These sets
  were not in the rule, and `voices100` was not tested directly against `hours100` on them: a lead
  to follow, not a result. `cross`'s two seeds differ by up to 0.28 there, so small gaps are noise.

**What it means for the corpus.** Label more hours; there is no evidence here for passing over
hours to hunt voices. If the gain per doubling held, going from 51 to 102 h would be worth
about 0.2 points on gold, which is an extrapolation past the largest point measured.

**Caveats.**
- The voices curve is not only voices: shows go from 30 to 73 and podcasts from 48% of the hours to
  29%.
- One draw, and one seed at every point but `cross`. The intervals cover the choice of gold episodes,
  not the choice of draw or of seed.
- The 43 held voices are the ones with the most hours. Voices are the linker's, which undercount
  people (*No gold voice speaks in train*, below).
- Small draws repeat within the epoch: `cross` hears each clip about six times an epoch where
  vanilla hears it once.

**Runs.** `Sagyam/nepanglish-asr-flex-ft/flex-2026-09-30-dosing/dose-<point>-s<seed>/`, with the
draws, clip ids and this reading in `dosing.json`. Before training, val was base Flex's 9.53 (S 5.68,
D 2.63, I 1.21) in all six, as on Colab. $21.67 of Modal credit in all: $19.63 for the
six runs (about $3.27 each), the rest smoke runs and the report. The weights were deleted from the hub
on 2026-12-22 at the owner's request; scores, transcripts and error rows stay.

---

## Where the errors are by word rarity: common words on our speech, rare words on read speech (2026-12-21)

Task 2's second half (D125): each model's WER within each word-rarity bucket (D123), read across
models and sets. A bucket is how often the word occurs in what the students trained on, the
export's human train labels plus the teacher's 21,368 kept pseudo-labels (1,212,922 words,
66,903 spelling keys, fold-v4). Each cell is that bucket's errors per 100 of its own reference
words, against the set's labels, split S / D / I; a substitution and a deletion are the
reference word's, an insertion the inserted word's. The models are base Flex, the teacher and
each student's stage 2 (all 27 runs' tables are in their score cards). Read from the `rarity`
blocks on the hub; no code.

**What the sets are made of.** The share of each set's reference words in each bucket:

| Set | never | 1-9 | 10-49 | 50-99 | 100+ | Reference words |
|---|---|---|---|---|---|---|
| val | 4.1% | 6.9% | 10.6% | 6.5% | 71.8% | 57,963 |
| gold | 5.3% | 8.7% | 11.9% | 6.9% | 67.2% | 39,792 |
| nepali_cs | 5.0% | 8.7% | 10.9% | 7.2% | 68.1% | 37,010 |
| common_voice | 10.8% | 11.3% | 13.4% | 6.2% | 58.3% | 1,719 |
| indicvoices | 13.2% | 9.3% | 8.5% | 5.1% | 63.9% | 35,177 |
| fleurs | 18.3% | 15.2% | 14.5% | 7.4% | 44.5% | 13,392 |
| slr54 | 17.8% | 17.2% | 15.4% | 7.8% | 41.9% | 38,608 |

Our three sets are alike: 4–5% of their words were never trained on and two thirds were seen 100
times or more. The read-speech public sets are not: FLEURS and SLR54 have 18% never-seen words and
under half common ones.

**WER by bucket, gold** (WER (S / D / I)):

| Model | WER | never | 1-9 | 10-49 | 50-99 | 100+ |
|---|---|---|---|---|---|---|
| Flex, base | 13.79 | 28.6 (22.6 / 4.2 / 1.8) | 19.2 (13.8 / 4.5 / 0.9) | 14.6 (8.6 / 4.6 / 1.3) | 12.7 (6.2 / 5.3 / 1.1) | 11.9 (5.3 / 5.0 / 1.6) |
| Flex, teacher (blend-075) | 10.85 | 28.6 (24.9 / 2.1 / 1.6) | 17.0 (13.5 / 2.6 / 0.9) | 11.0 (7.5 / 2.5 / 1.1) | 9.5 (6.1 / 2.1 / 1.3) | 8.8 (4.8 / 2.4 / 1.6) |
| Whisper-turbo | 15.02 | 41.2 (31.8 / 3.1 / 6.3) | 27.0 (22.5 / 3.2 / 1.4) | 18.0 (14.2 / 2.6 / 1.2) | 14.5 (11.1 / 2.3 / 1.1) | 10.9 (6.6 / 2.6 / 1.7) |
| IndicConformer | 15.64 | 45.1 (37.6 / 4.9 / 2.6) | 32.5 (26.4 / 5.5 / 0.6) | 18.0 (13.0 / 4.3 / 0.7) | 13.4 (8.6 / 3.9 / 1.0) | 11.0 (5.4 / 4.5 / 1.0) |
| Parakeet | 21.53 | 56.8 (46.5 / 6.4 / 3.8) | 40.1 (33.1 / 6.3 / 0.7) | 27.0 (21.3 / 4.7 / 1.0) | 20.4 (14.1 / 5.1 / 1.3) | 15.5 (9.6 / 4.2 / 1.7) |
| Omnilingual CTC 1B | 17.52 | 49.1 (36.7 / 3.4 / 9.0) | 32.4 (28.0 / 3.5 / 0.9) | 23.8 (19.5 / 3.4 / 0.9) | 19.2 (14.6 / 3.6 / 1.0) | 11.8 (8.3 / 2.6 / 0.9) |
| Conformer (from scratch) | 27.08 | 69.0 (54.8 / 10.2 / 4.0) | 50.4 (40.4 / 8.9 / 1.0) | 35.5 (27.0 / 7.3 / 1.2) | 27.9 (18.9 / 7.3 / 1.7) | 19.2 (11.3 / 6.3 / 1.6) |
| Gemma 4 E2B | 15.41 | 41.7 (34.8 / 3.4 / 3.5) | 25.2 (19.7 / 3.6 / 1.8) | 16.2 (11.8 / 2.7 / 1.7) | 14.1 (9.7 / 2.4 / 2.0) | 12.1 (7.1 / 2.7 / 2.3) |
| Omnilingual LLM-ASR 1B | 14.62 | 39.1 (32.6 / 2.5 / 4.1) | 24.7 (20.4 / 2.4 / 1.8) | 17.0 (12.9 / 2.0 / 2.1) | 14.1 (9.5 / 2.6 / 2.0) | 11.0 (6.4 / 2.0 / 2.6) |

**Val:**

| Model | WER | never | 1-9 | 10-49 | 50-99 | 100+ |
|---|---|---|---|---|---|---|
| Flex, base | 9.53 | 31.0 (25.5 / 3.5 / 2.0) | 16.7 (12.7 / 2.4 / 1.6) | 11.1 (7.8 / 2.3 / 1.1) | 9.0 (5.3 / 2.6 / 1.1) | 7.4 (3.6 / 2.7 / 1.2) |
| Flex, teacher (blend-075) | 7.08 | 31.9 (26.9 / 2.9 / 2.1) | 14.0 (11.4 / 1.6 / 1.0) | 8.0 (6.0 / 1.1 / 0.9) | 5.8 (3.7 / 1.2 / 0.9) | 5.0 (2.6 / 1.3 / 1.1) |
| Whisper-turbo | 9.43 | 41.8 (34.4 / 3.0 / 4.3) | 21.5 (18.2 / 2.2 / 1.1) | 10.9 (8.4 / 1.6 / 0.9) | 8.5 (5.9 / 1.5 / 1.2) | 6.3 (3.8 / 1.3 / 1.2) |
| IndicConformer | 10.88 | 46.4 (40.0 / 4.3 / 2.2) | 28.6 (24.6 / 3.1 / 0.8) | 13.8 (10.8 / 2.4 / 0.6) | 9.9 (6.7 / 2.2 / 1.0) | 6.8 (3.5 / 2.5 / 0.9) |
| Parakeet | 13.79 | 55.0 (46.8 / 4.0 / 4.1) | 33.0 (27.5 / 4.1 / 1.3) | 17.3 (13.4 / 2.8 / 1.1) | 13.2 (9.3 / 2.5 / 1.4) | 9.1 (5.3 / 2.5 / 1.3) |
| Omnilingual CTC 1B | 11.55 | 48.9 (37.1 / 3.2 / 8.6) | 28.3 (24.6 / 2.2 / 1.5) | 15.9 (13.0 / 1.9 / 0.9) | 11.8 (9.5 / 1.6 / 0.7) | 7.2 (4.9 / 1.4 / 0.8) |
| Conformer (from scratch) | 18.83 | 67.9 (56.1 / 7.7 / 4.1) | 41.0 (33.6 / 6.6 / 0.8) | 26.1 (19.7 / 5.2 / 1.2) | 20.9 (14.2 / 5.5 / 1.3) | 12.6 (7.3 / 4.0 / 1.3) |
| Gemma 4 E2B | 10.88 | 44.8 (35.2 / 3.1 / 6.5) | 22.5 (18.2 / 2.1 / 2.2) | 11.9 (8.8 / 1.7 / 1.4) | 10.1 (7.4 / 1.3 / 1.3) | 7.8 (4.5 / 1.6 / 1.6) |
| Omnilingual LLM-ASR 1B | 9.04 | 38.7 (32.3 / 3.1 / 3.3) | 19.9 (17.2 / 1.8 / 0.9) | 10.9 (8.4 / 1.2 / 1.3) | 8.4 (5.6 / 1.3 / 1.6) | 6.1 (3.4 / 1.2 / 1.5) |

**Share of each model's own errors that fall on words seen fewer than 10 times** (never and
1-9), per set:

| Model | val | gold | nepali_cs | common_voice | indicvoices | fleurs | slr54 |
|---|---|---|---|---|---|---|---|
| Flex, base | 25% | 23% | 30% | 56% | 36% | 57% | 59% |
| Flex, teacher (blend-075) | 32% | 28% | 28% | 61% | 39% | 59% | 66% |
| Whisper-turbo | 34% | 30% | 26% | 52% | 41% | 59% | 64% |
| IndicConformer | 36% | 33% | 36% | 60% | 41% | 62% | 79% |
| Parakeet | 33% | 30% | 28% | 50% | 37% | 59% | 63% |
| Omnilingual CTC 1B | 34% | 31% | 33% | 54% | 39% | 59% | 65% |
| Conformer (from scratch) | 30% | 30% | 27% | 47% | 36% | 55% | 58% |
| Gemma 4 E2B | 31% | 29% | 25% | 56% | 36% | 58% | 63% |
| Omnilingual LLM-ASR 1B | 33% | 29% | 28% | 61% | 38% | 63% | 65% |

- **Every model, every set: the rarer the word, the higher its WER.** For the teacher, never-seen
  words run 2.8 (IndicVoices) to 10 (Common Voice) times the rate of words seen 100+ times: gold
  28.6 against 8.8, val 31.9 against 5.0. Of 119 run-set pairs (17 runs, 7 sets), 10 have a
  commoner bucket worse than the one below it by more than a point: 6 on IndicVoices, 3 on Common
  Voice (1,719 words) and base Flex on FLEURS; none on our sets.
- **Rare-word errors are substitutions.** On never-seen gold words, substitutions are 75–87% of
  every model's errors. Deletions hardly depend on rarity: the teacher deletes 2.1–2.6 per 100 in
  every bucket.
- **On our speech most errors are on common words; on read speech, on rare ones.** Words seen
  fewer than 10 times are 11–14% of gold, val and nepali_cs, and hold 23–36% of every model's
  errors there; on FLEURS, SLR54 and Common Voice they hold 47–79%. The rest of a model's errors
  on our sets are on words it has seen hundreds of times.
- **Two kinds of insertion stand out.** Omnilingual CTC inserts words that occur nowhere in
  training (9.0 per 100 never-seen words on gold, 22.3 on nepali_cs): an unseen word spelt in two
  pieces (`NotebookLM` → `NotBo alum`, `ElevenLabs` → `11 laps`, `रिङ्देपानी` → `रिङ्ले पानी`) or a
  stray vowel sign, so one unseen word costs it two errors. The speech-LLMs insert the most common
  words (2.3–2.6 per 100 on gold's 100+ words): discourse particles the labels leave out (`त`,
  `हो`, `त्यो`, `चाहिँ`, `नि`; t, ho, tyo, cahin, ni) and, for Omnilingual LLM-ASR, English `the`,
  `of`, `end`. The teacher inserts the same particles, less (1.6).
- **Flex's fine-tune lowered the common words, not the unseen ones.** Base against the teacher:
  words seen 100+ times 11.9 → 8.8 on gold and 7.4 → 5.0 on val; never-seen words 28.6 → 28.6 on
  gold, 31.0 → 31.9 on val, and on FLEURS 22.6 → 25.4. Base was trained on none of this corpus,
  so for base a bucket only says how often our data has the word. Point values, no intervals;
  whether the FLEURS rise is forgetting is task 3's question.

**What it does not show.** No intervals: these are the blocks' point values. The counts are one
file for every model, so for a stage-1 student a word in the pseudo-labels counts as seen although
it never trained on it; the never-seen bucket is the same for both stages. A bucket is a word's
spelling key, so two spellings of one word are counted apart unless the fold joins them.

---

## Code-switch points are not where recognisers fail (2026-12-21)

Task 2 (D125): do recognisers err more at a language switch than away from one? Measured on
every run 09_Report reads (27: the Flex runs, the seven students at both stages and the 03c
stages), on gold, val and nepali_cs, fold-v4, from the stored error rows (D126: a word is at a
switch when the word just before or after it is in the other script). Folded WER against the
labels, with S/D/I.

**How much of the speech is at a switch.** A third of the words on every set: gold 34%, val 34%,
nepali_cs 32%. Nepali at a switch is 19% of gold's words, English at a switch 15%.

**The headline, within clips.** The plain switch-minus-away gap mixes clips: on val it is −6.6
points for the teacher's Nepali words, but most of that is that all-Nepali stretches come from
other speakers and episodes than mixed ones. The reading is therefore made within clips: only
clips that hold the language both at a switch and away from one, episode-resampled (D126,
`within` in the block). Clean is the same on clips without crosstalk; nepali_cs's crosstalk is
measured for 5 of its 19 runs only.

| Set | Language | Clips | Runs where switch words are easier | Interval below 0 | Interval above 0 | Gap, median (range) |
|---|---|---|---|---|---|---|
| gold | Nepali | all | 27 of 27 | 14 | 0 | −2.05 (−7.37 to −1.00) |
| gold | Nepali | clean | 15 of 27 | 6 | 0 | −0.41 (−5.82 to +0.51) |
| gold | English | all | 20 of 27 | 3 | 0 | −0.53 (−7.75 to +1.61) |
| gold | English | clean | 24 of 27 | 5 | 0 | −1.50 (−8.95 to +0.80) |
| val | Nepali | all | 27 of 27 | 27 | 0 | −1.66 (−5.72 to −1.29) |
| val | Nepali | clean | 27 of 27 | 21 | 0 | −1.22 (−4.76 to −0.84) |
| val | English | all | 25 of 27 | 8 | 0 | −1.53 (−11.16 to +1.63) |
| val | English | clean | 25 of 27 | 5 | 0 | −1.00 (−11.52 to +2.32) |
| nepali_cs | Nepali | all | 1 of 19 | 0 | 2 | +1.22 (−1.20 to +3.36) |
| nepali_cs | Nepali | clean | 0 of 5 | 0 | 3 | +1.74 (+1.10 to +2.80) |
| nepali_cs | English | all | 17 of 19 | 3 | 0 | −1.73 (−10.00 to +1.61) |
| nepali_cs | English | clean | 5 of 5 | 0 | 0 | −1.85 (−1.95 to −0.96) |

The teacher (blend-075), Nepali within clips: gold 9.67 at a switch vs 11.09 away, −1.41
[−3.20, +0.37], clean +0.22 [−1.01, +1.31]; val 4.42 vs 5.85, −1.43 [−2.40, −0.49], clean −0.94
[−1.67, +0.03]; nepali_cs 8.68 vs 7.54, +1.14 [−1.27, +2.76], clean +1.22 [−0.20, +2.46].

- **On this corpus's own speech, a switch costs nothing.** Not one interval on gold or val, of
  216 (27 runs, two sets, two languages, all and clean clips), says words at a switch are harder.
- **Where it goes further, it says they are easier.** On val, Nepali words beside English are
  easier in every run, clean clips included (21 of 27 intervals below zero). On gold the Nepali
  advantage is mostly a crosstalk effect: on clean gold it shrinks to a median −0.41 and the
  teacher's is +0.22. English at a switch is easier than English inside an English run on both
  splits, clean or not, in most runs.
- **Not rarity.** Within each word-rarity bucket (D123), the teacher's English at a switch beats
  English inside an English run in all five buckets, on gold and on val. Nepali at a switch is
  better in four of five buckets on val; on gold its advantage is in the 100+ bucket, which holds
  82% of its words (8.17 vs 9.02), while the three rarest buckets are about a point worse on a
  few hundred words each.
- **nepali_cs is the exception, and mostly convention.** There Nepali words beside an English
  word score 1–2 points worse: 18 of 19 runs, but only 2 intervals clear zero on all clips; on
  clean clips 3 of the 5 measured runs clear it (base +2.80 [+1.39, +3.99]). The teacher's errors
  there are writing conventions more than mishearing: genitive agreement after an English verb
  (`गर्नका` written `गर्नको`, gar-na-ka/ko, ×18 among 390 substitutions), the numeral classifier
  (`वटा` → `दुईटा` or `दुइटा`, ×18), and insertions of spoken notation in a set read from maths and
  science text (`plus` ×41, `to`, `dot`, `equal`, `into`, `माइनस`; 499 insertions in switch
  gaps). The labels of nepali_cs write symbols the models spell out (G2, the maths-symbol fold,
  was retired by D125). nepali_cs's English words show no penalty.

**What it means for the paper.** Code-switching itself is not an error source for these models
on conversational Nepanglish: the error budget is elsewhere (rare words, crosstalk; findings
2026-09-27, 2026-10-02). The one set where Nepali words beside English score worse is read from
maths and science text, and its extra errors are mostly how the set writes things. Why Nepali
words next to English are easier on val is not measured; the likely reason, untested, is that
they are mostly postpositions and light verbs (`मा`, `गर्ने`, `को`) whose form the English word
before them predicts.

Reproduce: `breakdown.switch.within` (and `.clean.within`) in every run's metrics on the hub
(`scripts/backfill_switch_points.py`, 2026-12-21), tabled by 09_Report.

---

## Teacher labels help a CTC head more than an LLM decoder (2026-10-26)

Does the recipe's second stage (the teacher's 79.5 h of pseudo-labels, mixed half and half with
the human labels) help every kind of student equally (roadmap B step 5)? 07b closes the
controlled pair: Omnilingual LLM-ASR 1B (07b) and Omnilingual CTC 1B (06e) are the same Meta
family, trained on the same clips, stages, mixture and teacher, and differ in the decoder. Stage
2 minus stage 1, paired clip by clip with episodes resampled; folded WER, fold-v4. Each run's
own numbers are in its score card.

| student | decoder | gold, stage 1 → 2 | gold gain [95% CI] | val gain [95% CI] |
|---|---|---|---|---|
| Omnilingual LLM-ASR 1B (07b) | LLM | 15.31 → **14.62** | −0.69 [−1.02, −0.38] | −0.77 [−1.14, −0.41] |
| Gemma 4 E2B (07a) | LLM | 16.09 → 15.41 | −0.68 [−1.08, −0.26] | −0.55 [−1.13, −0.18] |
| Whisper (06a) | attention | 17.32 → 15.02 | −2.30 [−2.87, −1.75] | −1.26 [−1.70, −0.90] |
| IndicConformer (06c) | CTC | 18.42 → 15.64 | −2.77 [−3.11, −2.43] | −2.77 [−3.50, −2.14] |
| Omnilingual CTC 1B (06e) | CTC | 19.65 → 17.52 | −2.13 [−2.63, −1.62] | −1.38 [−1.86, −1.03] |

- **In the controlled pair, the LLM decoder gained 1.44 [+0.83, +2.04] points less on gold**
  (0.61 [+0.34, +1.05] less on val). Its stage 1 started 4.34 [3.76, 4.85] ahead of the CTC head
  on gold and ended 2.90 [2.40, 3.43] ahead.
- **Both speech-LLM students gained about 0.7 on gold, and the three ASR students that started
  near them gained 2.1–2.8.** Two LLM families from different makers behave alike. (Parakeet and
  the Conformer from scratch gained more, 7.1 and 16.6, from 28.6 and 43.7.)
- **The LLM students still end on top or level**: 07b is the best student on gold and val, tied
  with Whisper (gold −0.40 [−0.97, +0.19]), and Gemma ties Whisper and IndicConformer. The teacher
  labels narrow the gap between families. They do not reverse it.
- **Not tested: why.** Three causes fit and none was isolated: the decoder's language model
  already knows what the labels teach; the replayed human clips crowd the pseudo-labels out
  (Gemma memorised them; 07b has no fit check); the learning-rate restart, which every student
  shares. One seed each.

---

## No gold voice speaks in train: every linker match was a look-alike (2026-10-10)

The voice linker (D87, one 0.6 cut-off) put 18 voices in both gold clips and train/val clips, so
gold looked as if it shared speakers with train. The owner checked every one by ear, not blind:
each gold–train pair was up to four 4 s stretches of the voice alone, with show and title shown.
Pages and verdicts are in `data/pilots/gold-train-voices-2026-10-10/` (gitignored).

- **All 35 pairs are different people**: 18 voices, 23 gold episodes against 23 train/val ones,
  no can't-tell. Gold is speaker-held-out from train and val as far as the linker can see.
- **Cosine did not save the high pairs.** The pairs ran from 0.51 to 0.85 (median 0.61). Five were at
  0.72 or above, where the 2026-09-28 pilot found the same person 91% of the time. All were heard
  as different, among them a chat-show clip against the creator's own channel at 0.81 and 0.85.
  The owner's comment: many of these voices sound very similar. Across episodes, a link is a
  candidate, not a speaker match. A voice count built on links undercounts distinct people, and an
  overlap built on them overcounts shared ones.
- **Not covered.** v002 has gold clips in 14 episodes and only the 3 with the most solo speech
  were played. Gold voices the linker did *not* match to train were not checked, so a missed link
  (3 of 44 in the 09-28 pilot) is still possible.

---

## Speech-LLMs as students: the bake-off, zero-shot (2026-10-07)

Can an open-weight LLM that hears audio be a student (roadmap B), and which ones are worth
training? Seven candidates were swept zero-shot on 300 val clips, the shortlist had a training
step timed on 600 train clips, and each candidate's kept prompt then decoded all of val and gold
(`09_SpeechLLM_Bakeoff`, D121, removed in D122). One RTX PRO 6000 (96 GB), bf16,
greedy decoding with a token cap; folded WER, fold-v4. Omnilingual LLM 3B was left out: its
checkpoint download from Meta's server stalled twice. Outputs are on the hub under
`speech-llm-bakeoff-2026-10-08/` in the students repo.

| candidate | params | val WER (S / D / I) | gold WER (S / D / I) | gold, no crosstalk | gold, >15% | decode | train | stage 1 + 2 |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 E4B | 7.94B | **20.02** (15.28 / 2.77 / 1.97) | **24.11** (18.10 / 3.84 / 2.16) | 18.63 | 42.67 | 105× | 126× | 3.7 + 6.6 h |
| Gemma 4 E2B | 5.10B | 23.20 (17.52 / 3.26 / 2.42) | 27.24 (20.70 / 3.90 / 2.65) | 21.69 | 45.82 | 145× | 203× | 2.4 + 4.2 h |
| Omnilingual LLM 7B | ~7B | 25.65 (19.23 / 4.72 / 1.70) | 30.13 (21.99 / 6.34 / 1.81) | 23.98 | 51.37 | 61× | not timed | — |
| Omnilingual LLM 1B | 2.28B | 28.38 (20.93 / 4.68 / 2.77) | 31.50 (22.94 / 6.18 / 2.38) | 24.31 | 55.08 | 69× | 128× | 3.9 + 6.7 h |
| Qwen3-ASR 1.7B | 2.04B | 59.07 (47.40 / 6.35 / 5.32) | 66.94 (53.21 / 8.65 / 5.07) | 63.29 | 79.08 | 89× | 376× | 1.6 + 2.5 h |
| Voxtral Mini 3B | 4.68B | 104.64 (54.22 / 17.38 / 33.04) | 105.41 (53.61 / 14.25 / 37.55) | 90.62 | 144.78 | 76× | 108× | 4.5 + 7.8 h |
| Gemma 4 12B | 11.96B | fails the gate | — | — | — | 21× | not timed | — |

Speeds are multiples of real time on the G4: decode is a batched greedy pass over gold, train a
forward and backward pass at the largest micro-batch that fits (every peak near 90 GiB, by
design). Stage 1 is 8 epochs of the 51.3 h of human labels, stage 2 is 6 epochs of 131 h (human
plus 79.5 h of teacher labels), each with a val pass per epoch: upper bounds, which early
stopping only shortens. For scale, the teacher reads 10.85 on gold and the Whisper student 15.02
after its two stages, from 123% zero-shot: zero-shot WER is a gate, not a ranking.

- **Gemma E4B and E2B start best**, 24.1 and 27.2 on gold with no Nepali training, and both pass
  the script gate on every prompt but one (≥ 90% of the Nepali clips answered in Devanagari).
- **The prompt steers Gemma; a language code steers Omnilingual; nothing else is steerable.**
  Asked to write English words in Latin script, E4B's Latin share went from 13% to 40% (the
  references hold 36%), and E2B's from 13% to 21%, at the same WER, because folding forgives the
  script. Omnilingual takes only a language code: `nep_Deva` writes English in Devanagari (1% Latin
  for the 1B, 9% for the 7B) and no code lets 14% through, 2 points worse. Qwen3-ASR takes only a
  language prefix: "Nepali" reads 55 on the sweep, "Hindi" and its own guess about 79.
- **Every candidate is worst on pure Nepali.** On gold, Gemma E4B reads 26.9 on clips with no
  English (CMI 0) and 21.3 above CMI 30; Omnilingual 1B 34.1 and 28.8. The gap the ASR students
  showed in distillation step 0 (theirs was Nepali, not code-switching) is the LLMs' gap too.
- **Crosstalk costs them what it costs everyone**: Gemma E4B doubles from 18.6 to 42.7 between
  clean and >15% overlapped gold clips.
- **A bigger sibling buys little.** Omnilingual 7B is 1.4 points under the 1B on gold at 0.9× its
  decoding speed; Gemma E4B is 3.1 under E2B and trains 1.6× slower.
- **Out on language:** Gemma 12B fails the gate on every prompt: it drifts into Hindi, repeats its
  whole answer after "Nepali:", and runs away on 34–64 of 300 clips. Voxtral asked for Nepali
  writes Hindi and paraphrases (216 loops on val); its mixed-script prompt reads 75 on the sweep
  but answers only 81% of the Nepali clips in Devanagari. Qwen3-ASR-1.7B passes the gate but
  substitutes half its words.
- **The probe's out-of-memory runs leaked.** A binary search for the largest micro-batch that ran
  out of memory several times in a row, with gradients and optimizer state allocated, left about
  46 GiB allocated that nothing in Python referenced; one out-of-memory step did not. The
  bake-off then sized batches from the peaks of one and two clips instead (`fit_items`), and every
  candidate loaded at its own size. Voxtral, whose 131k-word vocabulary makes the logits large,
  still needed a safety fraction of 0.7 rather than 0.9.

---

## An LLM judge is a dead end: G1 closed (2026-10-06)

Can a local LLM that picks one of the teacher's 8 beam candidates beat the panel vote (the
teacher's greedy decode and four students voting among the beams, *The panel vote* below)? Two
judges, zero-shot, no thinking: **Qwen3.8-27B** reads the distinct candidates, shuffled per clip;
**Gemma 4 12B-it** also hears the clip. Each answers with a number and never rewrites. The pilot
(D118) ran on 300 random val clips; after its rule said stop, both judges ran on every set for the
record (D119). The owner's verdict: a dead end, not worth the compute or a section of the paper,
and G1 is closed (D120). Folded WER, fold-v4. Picks and reports are on the hub under
`flex-2026-09-30/judge-pilot/` (the notebook is gone).

**Every set, folded WER**, then each judge minus the panel vote with a 95% interval (groups
resampled):

| set | clips | top@1 | **panel** | n-gram | Qwen, text | Gemma, audio | oracle@8 | Qwen − panel | Gemma − panel |
|---|---|---|---|---|---|---|---|---|---|
| val (all) | 1,792 | 6.83 | **6.50** | 6.82 | 6.82 | 6.72 | 5.47 | +0.32 [+0.22, +0.48] | +0.22 [+0.14, +0.34] |
| gold | 965 | 10.41 | **10.16** | 10.41 | 10.38 | 10.29 | 9.10 | +0.22 [+0.09, +0.36] | +0.13 [+0.00, +0.28] |
| FLEURS | 726 | 10.78 | 10.83 | 10.71 | **10.26** | 10.70 | 8.56 | −0.57 [−0.82, −0.32] | −0.13 [−0.38, +0.13] |
| Common Voice | 287 | **7.62** | 8.09 | 7.68 | 9.19 | 9.60 | 4.42 | +1.11 [+0.29, +2.06] | +1.51 [+0.71, +2.49] |
| nepali_cs | 1,762 | 11.51 | **11.33** | 11.65 | 11.59 | 11.82 | 9.23 | +0.27 [−0.09, +1.00] | +0.50 [+0.04, +1.29] |

IndicVoices and OpenSLR 54 were not finished: the run hit the hub's limit of 128 commits an hour
on IndicVoices' second shard, and after the verdict it was not resumed.

- **On val and gold both judges lose to the panel**, on raw WER (+0.57 to +0.75) and CER (+0.24
  to +0.44) as well as folded WER, every interval above zero but one (Gemma's folded gold,
  +0.13 [+0.00, +0.28]). Against the beam's own first choice
  they tie (val −0.01 and −0.11, gold −0.03 and −0.12). On val the panel beats Qwen in 18 of 23
  episodes and Gemma in 19.
- **The one win is suspect.** Qwen beats the panel on FLEURS by 0.57 folded, but not on raw WER
  (−0.35 [−0.83, +0.10]) or CER (−0.12 [−0.41, +0.16]); FLEURS's sentences come from Wikipedia,
  which a 27B model has read. Gemma, hearing the clip, gains nothing there.
- **On the 300-clip pilot** (D118's rule, 97.5% interval for two rows): Qwen +0.13 [−0.15, +0.44],
  Gemma +0.03 [−0.22, +0.38] over the panel: stop. Gemma never won by the wide margin that would
  have made it suspect of preferring the references' (Gemini-built) conventions.
- **They pick differently, not better.** They agree with the panel on 21–27% of val and gold
  clips and with the top candidate on 31–41%. The oracle keeps the top candidate on 210 of the
  pilot's 300 clips; Qwen keeps it on 120 and Gemma on 103, spreading the rest over every rank.
- **Hearing helps a little, not enough:** Gemma is about 0.1 under Qwen on val and gold, at half
  its time, and still loses to the panel.
- **The n-gram picker is the top candidate.** An interpolated Kneser-Ney trigram on the folded
  train labels, weighted against the beam score: the weight chosen on the val clips outside the
  pilot's sample was the grid's smallest (0.05), and it kept the top candidate on 228 of 300.
- **Cost.** Without thinking, batched 16 in bf16 on the G4 (transformers): Qwen 0.08–0.32 s a clip,
  Gemma 0.05–0.16 s; parse failures 0 (Qwen) and at most 6 of 1,792 (Gemma). With thinking, a
  batch of 16 took about 3.5 minutes at a 2,048-token budget, and the smoke run found every judge
  still thinking at 256 tokens; the thinking rows were dropped before any score was read. The
  panel needs a CPU minute for all of val once the transcripts exist.
- **Not ruled out:** a reasoning judge (with a faster decoder), a fine-tuned judge, a larger
  model.
- **nepali_cs repeats an id** whose two copies carry different references; 08 matched decodes back
  by id, so that clip's candidates are of unknown audio. It is left out here (1,762 of 08's 1,763),
  which is why the panel reads 11.33 here and 11.42 below.

---

## The panel vote: a cross-model vote recovers a fifth to a quarter of the judge's room (2026-10-06)

Before any LLM judge: can the students' transcripts pick among the teacher's 8 beam candidates
(the candidates of *The judge's ceiling*)? Every pick is the candidate with the least folded word
edit distance to the voters. Variants fixed before any score; the rule: lowest folded val WER,
counted only if it beats the beam's top candidate on val with an interval clear of zero.
- **V1, students vote:** a teacher beam is picked; voters are the teacher's greedy decode and the
  Whisper, IndicConformer and Parakeet students' stage 2, one vote each.
- **V2, everyone can win:** the pool is the 8 beams, greedy and those 3 students; every system
  votes once, the beams sharing one vote.
- **V3, the panel vote** (named on 2026-10-06, D120): V1 with the Conformer from scratch as a
  fourth voter.

Run on a CPU from the stored transcripts (nothing decoded again; experiment code discarded). The
greedy and student rows reproduce their published scores. Folded WER, then the difference from
greedy and from the top candidate, [95% CI]:

| set | greedy | top@1 | MBR (beams) | V1 | V2 | **panel (V3)** | panel − greedy | panel − top@1 | oracle@8 |
|---|---|---|---|---|---|---|---|---|---|
| val | 7.08 | 6.83 | 6.84 | 6.52 | 6.51 | **6.50** | −0.58 [−0.77, −0.43] | −0.33 [−0.44, −0.23] | 5.47 |
| gold | 10.85 | 10.41 | 10.45 | 10.20 | 10.27 | **10.16** | −0.69 [−0.85, −0.53] | −0.25 [−0.37, −0.14] | 9.10 |
| FLEURS | 11.12 | 10.78 | 10.70 | 10.76 | 11.25 | **10.83** | −0.28 [−0.55, −0.01] | +0.05 [−0.17, +0.27] | 8.56 |
| OpenSLR 54 | 7.43 | 6.90 | 7.85 | 6.28 | 6.49 | **6.48** | −0.95 [−1.16, −0.77] | −0.42 [−0.60, −0.25] | 2.22 |
| Common Voice | 7.85 | 7.62 | 7.56 | 7.68 | 8.32 | **8.09** | +0.23 [−0.34, +0.74] | +0.47 [−0.16, +1.09] | 4.42 |
| IndicVoices | 12.29 | 12.01 | 12.21 | 11.40 | 11.83 | **11.47** | −0.82 [−1.15, −0.54] | −0.53 [−0.87, −0.25] | 8.84 |
| nepali_cs | 11.31 | 11.60 | 11.58 | 11.33 | 10.71 | **11.42** | +0.12 [−0.25, +0.62] | −0.18 [−0.92, +0.17] | 9.32 |

- **The rule picks the panel vote** (val 6.50), but V1, V2 and V3 are within 0.02 of each other
  on val: which students vote matters less than that other models vote at all.
- **The vote recovers about a fifth to a quarter of the room above the beam:** 0.33 of val's 1.36
  points between the top candidate and oracle@8 (24%), 0.25 of gold's 1.31 (19%). Against greedy,
  gold falls from 10.85 to 10.16, 39% of the way to oracle@8.
- **It is a hearing gain as much as a convention gain:** gold CER falls 9.04 → 8.49 (−0.55),
  nearly as much as WER.
- **The beams cannot vote for themselves; other models can.** On OpenSLR 54 the beams' own MBR is
  +0.95 over the top candidate, while the students' vote is −0.42 under it.
- **No gain where the students are weakest:** FLEURS, Common Voice and nepali_cs, the code-switched
  lectures every student does worst on, tie greedy.
- **Cost.** At inference this needs the teacher's beam and four students per clip; on audio already
  transcribed by all of them (the corpus, any rescoring) it costs a CPU minute.

**What it means for the judge.** An LLM judge now has to beat the panel vote, not the top
candidate: val 6.50, gold 10.16. What is left above it is about 1.0 point on val and 1.1 on gold.
No LLM did (*An LLM judge is a dead end*, above).

---

## The judge's ceiling: 1.6-1.8 points on our sets, more on the public ones, and no free lunch (2026-10-06)

`08_Judge_Headroom` (D117) on the 2026-09-30 export. The teacher (blend-075, bf16 as shipped)
decoded val (Colab L4), gold and the five public sets (Colab G4) with beam 8 under the standard
length cap, keeping all 8 candidates; on the public sets it also decoded greedily. Every row is
scored with fold-v4 and paired against the standard greedy decode of the same model, the best
model we have, with 95% intervals resampling episodes (speakers, sentences or videos on the public
sets). The oracle picks, per clip, the candidate with the fewest folded errors against the
reference: a ceiling no judge reaches. MBR picks the candidate closest to the other seven and
reads no reference. Candidates and each set's `report.json` are in `Sagyam/nepanglish-asr-flex-ft`
under `flex-2026-09-30/judge-headroom/<set>/`. A smoke run caught the public sets' greedy rows
paired with the wrong clips (beam batches are sorted by length) before the full run; fixed, and
the smoke outputs deleted.

**The greedy rows reproduce the teacher's own numbers** (gold 10.85, val 7.08; the public sets
within 0.06 of 03d's fp32 scores), so the comparison is with the model as shipped.

Folded WER, S / D / I per 100 reference words:

| set | clips | greedy | beam top@1 | random | MBR | oracle@2 | oracle@4 | oracle@8 |
|---|---|---|---|---|---|---|---|---|
| val | 1,792 | 7.08 (4.6/1.4/1.1) | 6.83 | 7.03 | 6.84 | 6.39 | 5.88 | **5.47** (3.5/1.1/0.8) |
| gold | 965 | 10.85 (7.0/2.4/1.4) | 10.41 | 10.62 | 10.45 | 9.97 | 9.48 | **9.10** (5.7/2.2/1.2) |
| FLEURS | 726 | 11.12 (8.1/1.4/1.6) | 10.78 | 11.05 | 10.70 | 10.07 | 9.28 | **8.56** (6.3/1.2/1.0) |
| OpenSLR 54 | 13,609 | 7.43 (6.1/0.5/0.8) | 6.90 | 16.96 | 7.85 | 4.91 | 3.26 | **2.22** (1.9/0.1/0.2) |
| Common Voice | 287 | 7.85 (6.6/0.9/0.3) | 7.62 | 11.81 | 7.56 | 6.92 | 5.53 | **4.42** (3.9/0.4/0.1) |
| IndicVoices | 2,829 | 12.29 (8.1/2.4/1.9) | 12.01 | 13.29 | 12.21 | 10.85 | 9.71 | **8.84** (6.0/1.5/1.3) |
| nepali_cs | 1,763 | 11.31 (6.2/1.3/3.8) | 11.60 | 11.93 | 11.58 | 10.84 | 10.01 | **9.32** (4.7/1.0/3.6) |

Minus greedy, folded WER, raw WER and CER, [95% CI]:

| set | top@1, WER | MBR, WER | oracle@8, WER | oracle@8, raw WER | oracle@8, CER |
|---|---|---|---|---|---|
| val | −0.25 [−0.40, −0.15] | −0.24 [−0.36, −0.14] | −1.61 [−2.01, −1.27] | −1.44 [−1.78, −1.14] | −0.63 [−0.86, −0.42] |
| gold | −0.44 [−0.60, −0.28] | −0.40 [−0.57, −0.22] | −1.75 [−1.98, −1.50] | −1.52 [−1.81, −1.22] | −0.70 [−0.85, −0.52] |
| FLEURS | −0.34 [−0.55, −0.11] | −0.42 [−0.66, −0.18] | −2.55 [−2.94, −2.20] | −2.09 [−2.48, −1.68] | −0.79 [−1.08, −0.50] |
| OpenSLR 54 | −0.53 [−0.66, −0.40] | +0.42 [+0.20, +0.64] | −5.21 [−5.48, −4.95] | −3.42 [−3.69, −3.17] | −0.41 [−0.58, −0.24] |
| Common Voice | −0.23 [−0.65, +0.16] | −0.29 [−0.93, +0.36] | −3.43 [−4.20, −2.73] | −3.08 [−4.00, −2.28] | −0.78 [−1.19, −0.41] |
| IndicVoices | −0.29 [−0.44, −0.12] | −0.08 [−0.27, +0.12] | −3.46 [−3.90, −3.09] | −2.52 [−2.99, −2.13] | −1.15 [−1.43, −0.90] |
| nepali_cs | +0.30 [−0.27, +1.39] | +0.28 [−0.29, +1.40] | −1.98 [−2.50, −1.51] | −2.25 [−2.71, −1.63] | −0.84 [−1.28, −0.12] |

- **The ceiling is real on every set and in every metric.** Each oracle@8 interval is clear of
  zero in folded WER, raw WER and CER. It is spread, not carried by a few rooms: oracle@8 beats
  greedy in 120 of 158 gold episodes (worse in 1; the five most improved carry 29% of the net
  gain), 22 of 23 val episodes, 177 of 343 FLEURS sentences, 490 of 525 SLR54 speakers, 196 of
  310 IndicVoices speakers and 21 of 23 nepali_cs videos.
- **Against the best model we have, the ceiling is 1.6–1.8 points on our sets** (16% relative on
  gold, 23% on val) **and 2.0–3.5 on the public sets**, OpenSLR 54 apart (5.21, see below).
- **No picker without outside knowledge gets near it.** Beam alone is worth 0.25–0.5 points on
  most sets; MBR, the candidates' own consensus, adds nothing over the beam's first choice and is
  worse on OpenSLR 54. A random candidate is about as good as greedy on val and gold but much
  worse on the read-speech sets (+9.5 on OpenSLR 54). Whatever a judge recovers has to come from
  the audio or from knowing the language, not from the list.
- **OpenSLR 54's ceiling is short clips and small spellings.** Its clips have a median of 3
  reference words (gold: 44), so one fixed word moves a clip by a third, and eight tries at a
  three-word phrase often hit it. Of the 4.68 points oracle@8 removes over the top candidate, 59%
  are candidates one or two characters from it (vowel length, nasal, aspiration: `सहित`/`सहिद`,
  `भुट्टा`/`बुट्टा`, `गरेँ`/`गरी`), part spelling convention and part real near-misses; 38% a
  different word, often a name the fold lets match across scripts (`Chinamukh`/`छिनामखु`); 3%
  spacing. On gold, 62% of the 1.30 points is a different word and 36% one or two characters. This
  is why OpenSLR 54's CER gain is 8% of its WER gain, against about 40% on val and gold. The
  ceiling is also largest on short clips elsewhere: under 5 s it is 4.0 (val) and 4.1 (gold)
  against 1.2–1.9 for longer clips, and 9.6 on IndicVoices' read scenario. Compare OpenSLR 54 with
  nothing else.
- **On our sets the ceiling is highest where the teacher is weakest**: gold above 15% crosstalk
  2.41, two speakers 2.23, CMI 0 2.03 (val CMI 0 3.03), SNR under 15 dB 2.09, against 1.53 on
  single-speaker clips.
- **Beam 8 hurts nepali_cs's pure-Nepali clips** (greedy 10.52, top@1 12.32, ceiling 0.33) and
  adds insertions there overall (3.8 → 4.3).
- **The better candidate is rarely second.** Off rank 1, the oracle's picks spread over ranks 2–8
  on every set; a judge has to read all eight.
- **Cost.** Beam 8 on a G4 (RTX PRO 6000, 96 GB, batches of 600 s / 48 clips) ran at RTF
  0.002–0.009, about 25 minutes for all 31 hours; on an L4, 0.043.

**What this does not show.** How much of the ceiling any judge recovers; that is the judge matrix.
One teacher, one beam width. The oracle reads the reference, so wherever the reference is wrong
it picks a candidate that agrees with the mistake.

---

## What gold still charges after fold-v4, and how far its labels can be trusted (2026-10-02)

**Fast accepts.** Of the 966 current gold labels, 130 (13%) were submitted faster than the clip
plays at the editor's top speed of 1.25x, 12 of them in under 3 s; 414 (43%) faster than the clip
plays at 1x. All 130 are `accepted_unchanged`, and most were decided on two days (2026-09-16 and
2026-09-29). The 22% of 2026-09-12 was on the old gold, emptied on 2026-09-16. vanilla-s1 makes
304 errors on these clips, 130 of them on the clips without crosstalk: if every one were the
label's fault, clean gold would fall from 6.41 to about 5.9, so that is the most an audit of them
can move.

**What the owner heard** (15 of the 130, played against the label and the model's text): a few
label errors, some only audible on a second or third slow replay, where the speaker slipped and
the model wrote the slip. The owner was unsure of their own "wrong" verdicts, so no label was
changed. Also heard: English said so differently that it sounds like another word, which a
listener, and the fuser, resolve from context and an acoustic model cannot. Which of the two the
label should write, the word meant or the word said, is not yet a written rule.

**What is still charged that might not be the model's fault** (vanilla-s1, points per 100
reference words on gold, 11.12; clean gold is the 674 clips without crosstalk, 6.41):

| pattern | gold | clean gold | outcome |
|---|---|---|---|
| a discourse particle dropped or added | 0.57 | 0.20 | tagged `particle` (D113) |
| a repeated word one side kept | 0.22 | | already tagged `repetition` |
| an English ending swallowed (parent/parents, start/started) | ~0.07 | | charged, no tag (owner) |
| Hindi क्या against Nepali के | 0.06 | 0.005 | charged: they sound different, and it is crosstalk |
| sound rules missing a loanword (cake, laughing) | ~0.02 | | not worth a rule |
| English plural before -हरू (parents-/parent-हरू) | 1 error | | 16 on val |
| British against American spelling | 1 error | | |

Everything else charged is the model's: English substitutions are mishearings of rare words and
brands (firm/form, Anthropic/entropy), and same-skeleton Nepali pairs are mostly grammar
(-का/-को, -ले/-लाई). The tagged spelling variants (ba-va, sibilant, inner-virama, nasal) are 0.29
points of clean gold, the most any further rule could still forgive cleanly there. The rulebook
is done for this corpus: what remains of the 6.41 is mostly real errors, the largest share rare
words (a different Nepali word 2.02, a different English word 1.09).

**Every stored score moved to fold-v4** (D113), from the stored transcripts, nothing decoded
again. Gold / val, fold-v3 (fold-v2 for 09-16) -> fold-v4:

| run | gold | val |
|---|---|---|
| flex-2026-09-30 vanilla-s1 | 10.76 -> 11.12 | 6.93 -> 7.16 |
| flex-2026-09-30 vanilla-s0 (hub only) | 10.68 -> 11.04 | 6.95 -> 7.19 |
| flex-2026-09-30 base | 13.40 -> 13.79 | 9.24 -> 9.53 |
| indic-transcribe-flex-ft-2026-09-17 (harness; removed 2026-10-03) | 6.94 -> 7.19 | 5.75 -> 6.11 |
| indic-transcribe-flex-ft-2026-09-16 (harness; removed 2026-10-03) | 6.58 -> 6.49 | 12.59 -> 12.92 |

The public sets, base / vanilla-s1: FLEURS 10.67 / 11.89, OpenSLR 54 7.98 / 7.78, Common Voice
8.38 / 8.55, IndicVoices 12.59 / 12.31, nepali_cs 11.26 / 11.92. The seeds' val gap is now 0.03
(D109's bar stays at its 0.15 floor). The notebooks' gold and val error rows had never measured
crosstalk (the export carries spans, not a share); fixed, and the hub's files now carry it.

## The fold was wrong both ways, and fold-v4 (2026-10-02)

An audit of the mine-v2 error rows (vanilla-s1 and base, all seven sets) for pairs graded
unfairly and pairs forgiven too easily, then re-aligned with each candidate rule.

**Forgiven too easily** (fold-v3), largest first:
- **A two-against-one merge across scripts that swallows a word** (`type को`/`type`,
  `investment`/`investment लागेको`, `भनेको`/`भनेको X`): 0.39 per 100 words on gold, 0.26 val,
  0.57 nepali_cs; base benefits more (0.59 on gold).
- **Nepali function words matched to English by sound**: `अनि`/`and`, `हो`/`No`, `दिन`/`time`,
  `हामीले`/`family`. Under 0.1 points.
- **Colloquial rules rewriting words they were not about**: `-ेसि` -> `-ेपछि` turned `मेसी`, `केसी`,
  `बेसी` (264 occurrences) and `मधेसी` into `-पछि` words, so `मेसी`/`Messi` was charged; the passive
  `-इयो` joined `हरियो` ("green") to `हर्यो` ("lost"); `-नि` rewrote `भाटभटेनी` and `स्पेनी`.
- **A case ending on one side only** inside one cross-script match (`नेपालमा`/`Nepal`): 0.01-0.08.
- By the owner's choice and left for listening: `नि`/`पनि` (114 forgiven pairs), the infinitive
  `-नु`/`-न` (~150), the passive `-इयो` (~60).

**Graded unfairly** (fold-v3): on gold and val only about 0.05 points; on the public sets
0.2-0.6. Letters by name (`B`/`बी` 65, `A`/`ए` 66, `ESIC`/`इएसआइसी`; 0.40 on nepali_cs),
`घन्टा`/`घण्टा` (50+), visarga (`प्राय`/`प्रायः` 14), `OK`/`okay` (30), ordinals (`11th`/`एघारौँ`),
English spellings the skeleton misread (`design`, `light`, `season`). Spelling variants that can
also be two words -- ब/व, श/ष/स, an inner virama -- are about 0.12 on gold and 0.5-0.6 on FLEURS
and OpenSLR 54. On Common Voice and OpenSLR 54 the nasal-only substitutions run about 4:1 toward
the model writing a chandrabindu the reference dropped (`हामी नेपाली हौ`/`हौँ`): 1.40 of Common
Voice's 8.73 points under fold-v3, mostly the reference's error.

**fold-v4 (D112)** fixes the first list, folds what in the second cannot be two words, and tags
the rest. Folded WER, mine-v3, S / D / I per 100 words:

| run | set | fold-v3 | fold-v4 | change | S / D / I |
|---|---|---|---|---|---|
| vanilla-s1 | gold | 10.76 | 11.12 | +0.36 | 7.06 / 2.64 / 1.42 |
| vanilla-s1 | val | 6.93 | 7.16 | +0.23 | 4.71 / 1.36 / 1.09 |
| vanilla-s1 | FLEURS | 12.24 | 11.89 | -0.35 | 8.55 / 1.52 / 1.81 |
| vanilla-s1 | OpenSLR 54 | 7.96 | 7.78 | -0.18 | 6.39 / 0.51 / 0.89 |
| vanilla-s1 | Common Voice | 8.73 | 8.55 | -0.17 | 7.27 / 0.93 / 0.35 |
| vanilla-s1 | IndicVoices | 12.59 | 12.31 | -0.28 | 8.35 / 2.06 / 1.89 |
| vanilla-s1 | nepali_cs | 12.00 | 11.92 | -0.08 | 6.54 / 1.42 / 3.96 |
| base | gold | 13.40 | 13.79 | +0.39 | 7.41 / 4.92 / 1.47 |
| base | val | 9.24 | 9.53 | +0.29 | 5.68 / 2.63 / 1.21 |
| base | FLEURS | 11.10 | 10.67 | -0.43 | 7.80 / 1.34 / 1.53 |
| base | OpenSLR 54 | 8.10 | 7.98 | -0.12 | 6.46 / 0.40 / 1.11 |
| base | Common Voice | 8.73 | 8.38 | -0.35 | 6.81 / 0.81 / 0.76 |
| base | IndicVoices | 12.73 | 12.59 | -0.14 | 7.95 / 2.66 / 1.98 |
| base | nepali_cs | 11.05 | 11.26 | +0.22 | 6.56 / 2.09 / 2.62 |
| flex-ft 09-16 | gold | 6.25 | 6.49 | +0.24 | 4.61 / 1.02 / 0.87 |
| flex-ft 09-17 | gold | 6.94 | 7.19 | +0.26 | 4.74 / 1.07 / 1.39 |
| flex-ft 09-17 | val | 5.75 | 6.11 | +0.36 | 3.59 / 1.54 / 0.97 |

- **On our own sets the fold was net lenient**: tightening adds about 0.3 points, loosening gives
  back under 0.1. On the public sets it was net unfair, by 0.1-0.4.
- **Fine-tune minus base barely moves**: gold -2.64 -> -2.67, val -2.31 -> -2.37, FLEURS +1.14
  -> +1.22, nepali_cs +0.95 -> +0.66. Conventions do not explain the FLEURS loss.
- **No rule changes a ranking**, so the rulebook matters for comparing with other people's
  numbers more than for choosing between our models.

How much each tier forgives, vanilla-s1, pairs per 100 reference words (tags from mine-v4):

| set | tier 1 | tier 2 | tier 3 | tier-4 tags (charged) | largest tags |
|---|---|---|---|---|---|
| gold | 3.36 | 0.70 | 0.93 | 1.03 | particle 0.57, repetition 0.22 |
| val | 2.87 | 0.30 | 1.09 | 0.66 | particle 0.30, repetition 0.18 |
| FLEURS | 6.40 | 3.80 | 0.13 | 0.85 | ba-va 0.26, sibilant 0.16 |
| OpenSLR 54 | 5.33 | 2.54 | 0.05 | 1.31 | nasal-added 0.42, ba-va 0.27 |
| Common Voice | 8.96 | 1.63 | 1.34 | 2.33 | nasal-added 1.28, ba-va 0.29 |
| IndicVoices | 6.19 | 5.20 | 1.56 | 1.36 | particle 0.77, repetition 0.26 |
| nepali_cs | 10.60 | 0.51 | 1.14 | 0.71 | particle 0.32, repetition 0.28 |

Common Voice's `nasal-added` (1.28 of its 8.55) is mostly a reference that dropped a chandrabindu
the model wrote: read against its tag, it is the reference's error.

## What crosstalk and noise cost, within episode and against the clean floor (2026-10-02)

vanilla-s1's WER split by the attribution card (D111; fold-v3, mine-v2), points of each set's
WER with 95% intervals from resampling its unit. SNR was measured on every public-set clip for
this (`benchmarks/acoustics/`, about 18 s of CPU per hour).

The crosstalk detector (D77) was run on every public-set clip first, clips per bucket:

| | none | 0-5% | 5-15% | >15% |
|---|---|---|---|---|
| FLEURS | 724 | 2 | 0 | 0 |
| Common Voice | 283 | 0 | 4 | 0 |
| OpenSLR 54 | 13,339 | 48 | 65 | 157 |
| IndicVoices | 2,634 | 63 | 42 | 90 |
| nepali_cs | 1,446 | 81 | 106 | 132 |

OpenSLR 54 is read speech, and all ten of nepali_cs's highest-overlap clips (77-99%) are from one
video. Every flagged clip the owner heard was a second voice or noise, which is why SNR is
measured beside crosstalk and the card puts each clip in one cell (D111).

| | WER | crosstalk, within | crosstalk, floor | noise, within | noise, floor |
|---|---|---|---|---|---|
| gold | 10.76 | 2.36 [0.94, 3.67] | 4.53 [1.95, 7.11] | −0.24 [−1.11, 0.31] | 0.46 [−0.74, 1.57] |
| val | 6.93 | 0.72 [0.29, 1.04] | 1.11 [0.63, 1.67] | 0.50 [−1.60, 2.26] | 1.41 [0.00, 3.37] |
| OpenSLR 54 | 7.96 | 0.09 [0.01, 0.20] | 0.09 [0.01, 0.20] | −0.11 [−1.57, 0.91] | 1.02 [0.29, 1.69] |
| IndicVoices | 12.59 | 0.07 [−0.07, 0.25] | 0.11 [−0.02, 0.27] | −0.15 [−2.16, 1.30] | −2.08 [−3.26, −0.93] |
| nepali_cs | 12.00 | 1.05 [0.26, 2.71] | 2.38 [0.40, 6.77] | 0.62 [−0.43, 1.79] | 0.63 [0.01, 2.13] |

- **Half of crosstalk's naive cost on gold is the shows it comes in.** Against the clean floor
  it costs 4.53 points; compared only with clean clips of the same episode, 2.36. Over 15%
  overlap is most of it (1.86 within).
- **Noise explains nothing on gold, and cannot be measured there well.** No gold episode has
  both a crosstalk-free clip under 15 dB and one at 45+ dB, so the noisiest bucket is not
  estimable within episode, and the others' intervals straddle zero.
- **The clean-floor noise figures on the public sets are confounded both ways.** OpenSLR 54 is
  noisy throughout (16% of its clips at 45+ dB), and its floor charges noise 1.02 points where
  within a speaker it is −0.11. On IndicVoices the noisy clips do better than the clean ones
  (floor −2.08): the set's scenarios differ in both. Within the set's own unit both vanish.
- **Crosstalk barely matters on the public sets except nepali_cs**: 0.07-0.09 points on
  OpenSLR 54 and IndicVoices, 1.05 on the code-switched lectures.
- **What is left on gold is mostly Nepali words**: of the 8.63 points no condition takes
  (within), 3.13 are a different Nepali word and 1.03 a similar one (mostly a suffix), against
  0.96 English, 0.56 across scripts and 0.39 numbers; deletions 1.66, insertions 0.90.

- **The fine-tune's gold gain is not a crosstalk gain.** vanilla-s1 minus base, within episode:
  −2.64 points of WER, of which crosstalk's share moved −0.64 [−1.73, 0.17] and noise's +0.04;
  the rest moved −2.04 [−3.51, −0.80], almost all fewer deletions (−1.34) and numbers (−0.68).
  It got better about equally on clean and overlapped clips, which is why its WER drop grows
  with the crosstalk bucket (−1.91 none, −4.98 over 15%) while crosstalk's own cost hardly moves.
  On FLEURS the +1.14 loss is a different Nepali word (+0.73 [0.42, 1.07]) and deletions
  (+0.20), not conditions.
---

## Fine-tuning fixed number formats and hid a loss behind them (2026-10-02)

vanilla-s1 (03a) minus base Flex, from error mining's rows (D110; fold-v4, mine-v4, both runs
scored again under D113). "Without numbers" is the WER over every aligned pair that involves no
number, its reference words left out with it; each set's own unit resampled:

| | WER | minus base | number errors, minus base | without numbers, minus base |
|---|---|---|---|---|
| gold | 11.12 | −2.67 [−3.30, −2.07] | −296 | −2.04 [−2.63, −1.47] |
| val | 7.16 | −2.37 [−3.19, −1.47] | −290 | −1.94 [−2.79, −1.01] |
| FLEURS | 11.89 | +1.22 [+0.56, +1.87] | +18 | +1.07 [+0.53, +1.61] |
| OpenSLR 54 | 7.78 | −0.20 [−0.48, +0.08] | −199 | +0.23 [−0.03, +0.51] |
| Common Voice | 8.55 | +0.17 [−0.90, +1.08] | −8 | +0.61 [−0.28, +1.23] |
| IndicVoices | 12.31 | −0.28 [−0.87, +0.24] | −508 | +1.13 [+0.81, +1.46] |
| nepali_cs | 11.92 | +0.66 [−0.49, +2.34] | +39 | +0.64 [−0.48, +2.49] |

- **On OpenSLR 54 and IndicVoices the tie is two effects cancelling.** The fine-tune writes
  numbers the way those references do (199 and 508 fewer number errors) and loses on everything
  else: 1.13 points on IndicVoices, clear of zero, and 0.23 [−0.03, +0.51] on OpenSLR 54, which
  under fold-v3 (+0.34 [+0.07, +0.60]) was clear of zero too. 03b's public mean (10.70 against
  base's 10.34) understates what fine-tuning cost outside our domain.
- **FLEURS's +1.22 is mostly not numbers.** Number rows are about 0.15 point of it. Clips whose
  reference holds a number carry +1.63 [+0.17, +3.36] on a third of the words, about half the
  gap, through their other words. Its top new substitutions are spelling variants
  (`छनौट`/`छनोट`, `सामान्यतया`/`सामान्यतः`) and `802.11` read out as words.
- **On gold the gain grows with crosstalk**: −1.91 on clips with none, −3.07, −4.29, then −4.91
  [−8.56, −2.88] over 15%.
- **Size.** vanilla-s1's rows over gold, val and the five public sets are 224,274 pairs, about
  70 s of CPU to derive, each file under 1 MB; a breakdown with its bootstrap reads in well under
  a second. The public sets' 13,732 errors are 9,567 distinct pairs, 8,137 of them seen once,
  the top 500 covering 27%: errors are read by sampling within a class, not down a list.
- **The number tag's false positives**, read off every word it tagged: `छ`, `एक`, `छौँ` ("we
  are", 445 times) and `तिन` with a case ending (`तिनको`, "their", about 70). `fold.is_number`
  was tightened to leave them out; bare `तिन` (`दुई तिन दिन`) stays three.

## What folding forgave and charged, by subcase (2026-10-01)

The first look at the aligned pairs, which led to error mining (D110) and fold-v4 (D112).
vanilla-s1, fold-v3, per 100 reference words:

| | gold | FLEURS | nepali_cs |
|---|---|---|---|
| forgiven: another script | 0.70 | 3.49 | 0.55 |
| forgiven: spelling | 1.68 | 1.81 | 2.20 |
| forgiven: split or joined words | 2.09 | 4.14 | 3.10 |
| forgiven: number | 0.32 | 0.43 | 3.05 |
| charged: number | 0.61 | 0.78 | 1.17 |
| charged: cross-script, similar (>= 0.5) | 0.10 | 0.23 | 0.23 |
| charged: cross-script, unlike | 0.58 | 0.58 | 0.68 |
| charged: same script, similarity >= 0.75 | 1.39 | 3.85 | 1.20 |

- **Each dataset's convention shows in its forgiven pairs**, so none has to be known in advance:
  FLEURS writes English in Devanagari (`स्पेनिश`/``Spanish``).
- **A similar Nepali word is usually grammar, not sound**: most close same-script substitutions
  differ by a suffix (`भाषाहरूमा`/`भाषाहरू`, `रहेको`/`रहेका`). They are real errors, and a
  near-miss class built on similarity alone would mislabel them as hearing. This is the 0.75 line
  the attribution card's "similar Nepali word" uses.
- The leaks both ways (letters by name charged, two-against-one merges forgiven) are the audit
  above (*The fold was wrong both ways*), fixed by fold-v4.

## Same voice or not: similarity decides most pairs, the ear settles a narrow band (2026-09-28)

Can voiceprints settle *who* a diarizer cluster is (a split speaker inside an episode, one voice
across episodes) with little listening? This test decides whether that is worth building; the
*when* question (turn boundaries, crosstalk) is separate and was not tested. Pilot code discarded;
the answer key and verdicts are in `data/pilots/who-2026-09-28/` (gitignored).

- **Design.** 95 pairs of diarizer clusters from the stored pyannote centroids (WeSpeaker space),
  judged blind by the owner. Each side played up to three stretches of that cluster alone, 4 s
  max each. The pairs were drawn by similarity band from the corpus's 456 candidate pairs (167
  within an episode, 289 best matches across episodes; 20 clusters have no centroid): all 22
  within-episode pairs at 0.7 or more, 12 at 0.5–0.7, 6 below 0.3; across episodes 15 at 0.75 or
  more, 25 at 0.5–0.75, 10 below 0.5; plus 5 repeats. The pass rule was fixed before listening.
- **The ear passed its gate.** 12% can't-tell (limit 20%), 4 of 5 repeats consistent (the fifth:
  can't-tell, then same). 13 s per pair, 27 minutes in all.
- **Verdict: pass.** Decided pairs at 0.72 or more are the same person 91% of the time (31 of
  34); below 0.55 they are different 90% of the time (28 of 31). 52 of the 456 corpus pairs sit
  between the two, about 12 minutes of listening at the pilot's pace. Widening the band down to
  0.49 catches the three same-person pairs at 0.50–0.51 and makes it 132 pairs, about 30 minutes.
  Either way the human input is bounded by the number of voices, not by hours or words.
- **Outside the band, about one call in ten is wrong.** Above 0.72:
  - v167/v169 in `पहिलाका_अन्तर्राष्ट्रिय_अर्गनाइजरहरू` at 0.94 are two people, although the
    2026-09-23 entry read them as a clear split;
  - a 0.91 pair where both sides mix two voices;
  - a 0.75 pair with 7 s of talk on one side.

  Below 0.55, three pairs at 0.50–0.51 are one person. Similar-sounding people exist, so a high
  cosine is evidence, not identity.
- **10 of 128 clusters mix two people** (heard, not inferred). Mostly short clusters (3–20 s of
  talk), three with 1–2 minutes. Merging cannot fix these; they are segmentation errors.
- **The current linker** (a single 0.6 cut-off, D87) is wrong on 7 of the 44 decided cross-episode
  pairs: 4 false links, 3 missed. It never merges within an episode, and the owner heard 24
  within-episode pairs as one person. Those are split speakers counted as separate voices, so
  voice counts built on voice ids (sociolinguistics, gold/train voice overlap) run high.
- **Short videos vs long-form:** not settled. Only 17 pairs came from two long episodes, with one
  wrong-side call, against 5 of 73 for pairs involving a short. Mixed clusters are commoner in
  shorts (13 of 73 pairs against 2 of 17).

---

## Public Nepali benchmarks, the error anatomy, and weight blending (2026-09-27)

The 2026-09-17 model (the deployed one; the 2026-09-22 sweep kept no weights, so p00-s0 could not
be used) against base Indic-Transcribe-Flex on five public Nepali sets, same decoder as gold
(greedy, mixed mode, loop retry), bf16, one A100. Folded (fold-v3), 95% intervals by resampling
speakers (FLEURS: sentences; nepali_cs: videos). Per-clip transcripts, summaries and the blend
results were in `Sagyam/nepanglish-asr-flex-ft` under `public-benchmarks-2026-09-27/` until
2026-10-03; the notebook was not kept.

| Set | Clips | Hours | What it is |
|---|---:|---:|---|
| FLEURS `ne_np` test | 726 | 2.28 | read Wikipedia sentences; reference = `raw_transcription` |
| OpenSLR 54 (`iamTangsang/OpenSLR54-Nepali-ASR` test) | 13,609 | 12.29 | crowd-sourced read speech; SLR54 has no official test split |
| Common Voice 22 `ne-NP` test | 287 | 0.36 | crowd-sourced read speech, 35 speakers |
| IndicVoices `nepali` valid | 2,829 | 4.74 | read, extempore and conversation |
| `saileshbro/nepali-cs-asr` test (v2) | 1,765 | 4.82 | Nepali–English code-switched lectures, 2 channels |

**No leakage.** No 8-gram of any benchmark reference appears in our train/val labels; one
IndicVoices sentence of 2,417 is covered by 5-grams.

| Set | Fine-tuned | Base | FT − base [95% CI] | Plain WER, FT / base |
|---|---|---|---|---|
| FLEURS | 11.99 (8.78 / 1.44 / 1.77) | 11.10 (8.36 / 1.34 / 1.40) | +0.90 [+0.38, +1.49] | 28.77 / 29.83 |
| SLR54 | 9.26 (7.63 / 0.56 / 1.07) | 8.17 (6.75 / 0.40 / 1.02) | +1.09 [+0.83, +1.37] | 23.49 / 27.55 |
| Common Voice | 9.66 (8.26 / 0.87 / 0.52) | 8.78 (7.33 / 0.70 / 0.76) | +0.87 [−0.41, +2.13] | 27.63 / 27.98 |
| IndicVoices | 13.38 (9.05 / 2.50 / 1.83) | 12.70 (8.26 / 2.56 / 1.87) | +0.69 [+0.13, +1.24] | 31.49 / 29.85 |
| nepali_cs | 11.70 (7.22 / 1.30 / 3.18) | 10.98 (6.92 / 1.78 / 2.28) | +0.72 [−0.61, +2.02] | 21.53 / 15.95 |

Plain WER is NFC, punctuation stripped, Latin lowercased and nothing else, the normalisation
published Nepali results use. It is about twice the folded number on every set.

- **Fine-tuning cost about a point on public read speech**, against the −5.7 it bought on our
  gold. Unfolded, it wins on three sets (FLEURS, SLR54, Common Voice): our number convention
  matches theirs.
- **Both models are about twice as good as the published fine-tuned Nepali models.** The six
  checkpoints of `sumanpaudel1997/nepali-asr-benchmark` were rescored with fold.py on the
  sentences they share with ours. Best on FLEURS (619 matched): MMS-1B, folded 24.21, plain 33.07.
  Best on Common Voice (287 matched): Whisper-turbo, folded 23.91, plain 38.57. Those models
  trained on SLR54, so these two sets are out of domain for them as for us.
- **IndicVoices by scenario, FT / base:**
  - read 18.41 / 27.44;
  - extempore 9.93 / 9.54;
  - conversation 17.82 / 15.15.
- **nepali_cs by clip language, FT / base:**
  - code-switched 11.32 / 10.56;
  - English only 14.71 / 15.80;
  - Nepali only 10.65 / 8.02.

### Where the errors are: hearing, not writing convention

Every folded error was labelled from fold.py's alignment steps. **Convention** means the word was
heard and written differently. **Hearing** means a wrong word. Per 100 reference words, fine-tuned
minus base:

| | FLEURS | SLR54 | Common Voice | IndicVoices | nepali_cs |
|---|---|---|---|---|---|
| Convention | −0.01 | −0.21 | −0.64 | −0.94 | +0.42 |
| Hearing | **+0.88** | **+1.30** | **+1.51** | **+1.61** | +0.29 |

**Convention.** Convention nets to zero or favours the fine-tuned model:
- Numbers help it by 0.4–1.0 points.
- Spelling variants fold.py does not fold (ण/न as in `घन्टा`/`घण्टा`, श/स, nasal marks) are
  about even.
- nepali_cs is the exception. Its references mix `+` and `plus`. The model always writes the word,
  and fold.py drops `+` as punctuation, so each `plus` counts as an insertion.

**Hearing.** The hearing gap is about half near-misses or wrong endings and half entirely
different words. Two causes explain it.

**1. The vocabulary narrowed.** The per-word substitution-plus-deletion rate, split by how often
the word occurs in our train labels:

| Set | Never in train labels, FT / base | 100+ times, FT / base | Share of the gap on unseen and 1–9× words |
|---|---|---|---|
| FLEURS | 19.24 / 17.29 | 4.02 / 4.52 | all of it |
| SLR54 | 15.67 / 13.02 | 3.09 / 3.24 | ~100% |
| IndicVoices | 22.99 / 21.02 | 7.01 / 6.93 | ~70% |

On common words the fine-tuned model ties or beats base. It misses names and formal words:
`गाविसको→गाभिसक्यो`, `सर्लाही→सरलाई`, `मेन्डोजाले→जाँदा`. This is the topic gap of the clean-gold
error mining, seen from the other side.

**2. It hallucinates on unclear clips (nepali_cs).**
- **Outputs at least twice as long as the reference (plus 4 words):** 16 clips, against base's 11.
  They cost 0.55 points, against 0.33.
- **One-word loops:** 11, against base's 4. An example is `piece, piece, piece, mic, mic, mic, mic`
  for the reference `hint देको`. `ftkit.is_loop`, which looks for a 3-word phrase repeated five
  times, does not see them.
- On nepali_cs the fine-tuned model makes fewer substitutions and deletions than base. Its whole
  gap is insertions.

**Ranked, all errors.** Each error assigned to one cause; fine-tuned model, mean over the five sets,
points of folded WER (total 11.20; base 10.34):
1. word never in our train labels, misheard: 3.23 (base 2.72);
2. numbers: 1.18 (1.50);
3. rare word, seen 1–9 times: 1.09 (0.99);
4. common word heard as another word: 0.95 (0.77);
5. spelling variant not folded: 0.86 (0.87);
6. extra content word: 0.79 (0.74);
7. common word, wrong ending or near-miss: 0.74 (0.67);
8. content word dropped: 0.68 (0.67);
9. clip edge: 0.53 (0.42);
10. particle swapped (`कि/के`, `त/नि`): 0.48 (0.43);
11. extra particle: 0.23;
12. maths words, filler spelling, reference markup: 0.15;
13. particle dropped: 0.15;
14. hallucinated or looping clip: 0.13 (0.55 on nepali_cs).

Vocabulary (1 + 3) is 39% of all errors and the largest share of the gap to base. Convention
(2 + 5 + 12) is about 20%.

Caveats on the anatomy:
- The buckets come from rules, not from listening.
- Some "hearing" errors on SLR54 are its crowd-sourced references (`सुविधा रहको छ`). They hit
  both models.
- "Unseen in train" uses the 2026-09-26 export's vocabulary, slightly larger than the one this
  model trained on, which would understate the effect.

### Weight blending recovers the loss (WiSE-FT)

Every weight was set to `(1 − a) · base + a · fine-tuned`, the same `a` for all 1,892 tensors that
fine-tuning changed. Non-float buffers were taken from the fine-tuned model. The recipe was checked
at `a = 0`: it reproduced base's Common Voice transcripts, 287 of 287 identical. The grid was fixed
in advance at 0.25 / 0.5 / 0.75. So was the rule: **choose on val, taking the blend closest to base
whose val WER is within 0.3 points of the fine-tuned model's.** Gold and the public sets were
reported, never used to choose.

| Model | Val | Gold (750) | FLEURS | SLR54 | CV | IndicVoices | nepali_cs | Public mean |
|---|---|---|---|---|---|---|---|---|
| base (a = 0) | 9.41 | 13.56 | 11.10 | 8.17 | 8.78 | 12.70 | 10.98 | 10.34 |
| a = 0.25 | 7.89 | 12.01 | 11.14 | 8.33 | 9.02 | 12.63 | 10.63 | 10.35 |
| **a = 0.5 (chosen)** | **7.32** | **11.57** | **11.10** | **8.24** | **8.96** | **12.78** | **10.70** | **10.35** |
| a = 0.75 | 7.04 | 11.26 | 11.48 | 8.22 | 9.71 | 12.92 | 11.19 | 10.70 |
| fine-tuned (a = 1) | 7.28 | 11.89 | 11.99 | 9.26 | 9.66 | 13.38 | 11.70 | 11.20 |

- **a = 0.5 keeps our domain and recovers the public sets.**
  - Against the fine-tuned model: val +0.05 [−0.22, +0.30], gold −0.32 [−1.10, +0.30].
  - Against base: every public interval contains zero. On nepali_cs it is the lowest of the three:
    −1.00 [−1.57, −0.62] against the fine-tuned model, −0.28 [−1.37, +0.58] against base.
- **a = 0.75 beats the fine-tuned model on its own ground:** val −0.23 [−0.41, −0.06], gold
  −0.63 [−1.41, −0.07]. It recovers about half of the public loss. The fine-tune overshot, and
  averaging back smooths it.
- **Nothing was deployed.** A blend is rebuilt in seconds from the two models on HF, so no weights
  were written. Deploying one means writing its weights as a run, building its int8 CPU export and
  importing it. The owner parked this as possible paper material.

**Speed** (A100 40 GB, decode only):
- bf16 weights gave the same WER as fp32 weights under bf16 autocast: 13.44 vs 13.41 on 600
  IndicVoices clips, 589 texts identical. At 2.2× the speed, 217× against 97× realtime.
- Batch size depends on clip length:
  - Short clips (≤ 9 s) run best at 256 per batch: 459× realtime, against 244× at 64.
  - Longer clips run best at 96 per batch with a 1,200 s budget: 217×, against 184× at 256 /
    4,800 s. One clip that runs to the token ceiling holds its whole batch there.
- A per-batch ceiling of 20 tokens/s of the longest clip keeps such a clip from holding the batch
  to 300 steps.
- SLR54's 12.3 h decoded in 47–53 s (840–970× realtime).

---

## The gold-voice screen's threshold, measured (2026-09-25)

D101 screens unlabelled audio for distillation against gold's voices: each source's clips are cut
into 2 s windows, embedded with the voiceprint model (D99) and compared with the centroid of every
voice diarized in an episode that holds a gold clip. Nothing is diarized, so a window may hold two
voices. The threshold was measured on the corpus's own clips before the screen was allowed to run.
The measuring code was discarded.

- **Gold's voices:** 141, from the 109 episodes holding a gold clip, all diarized.
- **Positives:** 3,000 windows from gold voices' solo stretches in gold clips, against their own
  centroid: median 0.747, p10 0.623, p5 0.570.
- **Negatives:** 6,000 windows from 33 voices never heard in gold (train clips), against the
  closest gold voice: median 0.375, p99 0.514, p99.9 0.566, max 0.608.

| Threshold | Own windows passing | Other voices' windows passing | False windows per clean hour |
|---:|---:|---:|---:|
| 0.50 | 98.0% | 1.92% | 34.5 |
| 0.55 | 96.4% | 0.27% | 4.8 |
| **0.60** | **92.9%** | **0.02%** | **0.3** |
| 0.65 | 85.8% | 0.00% | 0.0 |

- **Chosen: 0.60 with 10 s to quarantine** (`distill.screen_threshold`,
  `distill.screen_min_seconds`). A clean hour gives about 0.3 false windows (0.6 s); a gold voice
  heard for 10 s passes about 93% of its windows. It equals D87's linking threshold, but it was
  measured here on 2 s windows, not assumed from whole-speaker centroids.
- **What it misses.** Two small gold voices (v102 and v047, 4–5 windows each) sit below their own
  centroid (median 0.32 and 0.47), so a new recording of them would pass. A gold voice heard for
  under 10 s in a new source is not quarantined.
- **End to end, through both scripts:** a gold reel (episode 171, 63 s) fed in as an anonymous
  file was quarantined as v136 for 40 s (closest windows 0.77–0.80); a 6.6 min tech review whose
  voices are all outside gold was cleared.
- **The screen was deleted the same day** with the local path (D101, amended): the owner's first
  tranche comes from channels known to be new. The numbers above are what to reuse if it returns.

---

## Distillation step 0: four students on the verified labels alone (2026-09-25)

Roadmap §B, step 0: each student fine-tuned on the 30 h of verified train labels, nothing else,
and scored on this export's val and gold against Flex p00-s0 (the 2026-09-22 run on the same
export), folded (fold-v3), paired clip by clip with episodes resampled. Weights, transcripts and
per-class metrics were in the private HF repo `Sagyam/nepanglish-asr-students` under
`distill-step0-2026-09-24/` until 2026-10-03, when the repo was emptied for students trained on
the 2026-09-30 export; `Distill.ipynb` (NeMo) and `DistillHF.ipynb` (transformers) at
ce63dcd.

| Student | Best epoch | Val WER (S / D / I) | Gold WER (S / D / I) | Gold minus Flex [95% CI] | Gold RTF (A100) |
|---|---:|---|---|---|---:|
| Flex p00-s0 | — | 7.19 (4.83 / 1.52 / 0.84) | 11.56 (7.65 / 2.50 / 1.41) | — | — |
| **Whisper-large-v3-turbo** | 6 of 8 | **11.64** (8.68 / 1.78 / 1.17) | **19.77** (14.82 / 3.10 / 1.86) | **+8.21 [+6.46, +9.98]** | 0.0050 |
| Qwen3-ASR-0.6B | 8 of 8 | 12.85 (9.48 / 1.78 / 1.59) | 22.66 (16.78 / 3.41 / 2.47) | +11.10 [+9.41, +13.10] | 0.0323 |
| IndicConformer (encoder only) | 17 of 20 | 17.04 (11.01 / 5.45 / 0.58) | 22.28 (13.57 / 8.03 / 0.68) | +10.72 [+9.99, +11.57] | 0.0019 |
| Parakeet-TDT-0.6B-v2 | 17 of 19 | 22.77 (16.74 / 4.77 / 1.26) | 35.58 (26.11 / 8.05 / 1.41) | +24.01 [+21.66, +26.37] | 0.0009 |

- **No student meets the success bar.** Every gold interval lies well above zero, overall and in
  every clip class. Whisper is closest and is the student to carry forward.
- **The gap is Nepali, not Nepanglish.** Every student's gap to Flex grows as the share of
  English falls. Whisper on gold: CMI 30+ +3.75 [+2.35, +5.05], 15–30 +6.97, under 15 +9.87,
  CMI 0 +15.15 [+9.37, +18.30]; Qwen and Parakeet show the same shape. IndicConformer, whose
  encoder has heard Nepali, is flat at about +10 in every class. More audio for a student has to
  be Nepali speech.
- **Val flatters every student; gold does not.** Val shares shows and voices with train. Val to
  gold: Whisper +8, Qwen +10, IndicConformer +5, Parakeet +13. The pretrained decoders memorise
  the train set within a few epochs (training loss 0.02 for Whisper, 0.002 for Qwen) while val
  keeps improving, so early stopping on val cannot catch overfitting to voices. Only gold can.
- **The pretrained decoders learn in one epoch what the fresh heads need ten for.** After epoch 1:
  Whisper 18.12, Qwen 18.31 val. The transducers with fresh 1,024-token heads spent 2–3 epochs at
  about 100% (blank) before learning to write.
- **Parakeet's English encoder does not generalise on 30 h.** It learns the corpus's voices (22.8
  val) but loses 13 points on held-out ones, and is worst on pure Nepali (+33.41 on CMI 0).
- **Speed.** Whisper keeps the A100 at 96–100% despite 55–60% padding waste (every clip is padded
  to 30 s). Qwen trains at the same ×realtime but leaves the GPU about 57% idle. A `torch.profiler`
  trace of one step: 1.08 s wall, 0.47 s of GPU work, 19,286 kernel launches, 235 `.item()` host
  syncs and about 3,800 autocast weight casts per step. The cause is `qwen-asr`'s audio encoder,
  not the collate: collate is 0.09 s against 0.88 s of GPU per micro-batch, with 6 workers on 12
  cores. Decoding Qwen in bf16 instead of fp32 under autocast is 1.5× faster at the same WER
  (12.11 vs 12.08 on 96 val clips). Qwen decodes about 6× slower than Whisper.
- **The speed check overstates val passes.** It decodes with the untrained model, whose output
  runs to the token cap, and projected 17 min per Whisper val pass. The trained model decoded all
  1,198 val clips in 67 s.
- **Two bugs found on the way, both fixed before the scores above:**
  - *Parakeet trained with the wrong loss* (23c7f2e). NeMo 3.0.0's BPE `change_vocabulary`
    rebuilds the loss as plain RNN-T, whose blank is the joint's last output (1029, the duration-4
    logit on a TDT joint). The TDT decoder's blank is 1024. The first run learned "blank" as "skip
    4 frames" and scored 74% WER with 40 points of deletions, on its own train clips too. The loss
    is now rebuilt from `cfg.loss` and the two blanks are asserted equal.
  - *Qwen ran out of memory* (ce63dcd). The thinker runs its 152k-word head over every position,
    audio and prompt included, and HF's loss upcasts it all to fp32, while a batch budget in
    seconds probed at the longest clip packs far more positions from short clips. The loss now
    computes logits at labelled positions only (bit-identical loss, forward peak 7.81 → 5.04 GiB on
    4 clips), and the probe also measures the clip count on the shortest clips.
- **IndicConformer's 62% plateau of the first run (2026-09-25) did not recur** with the same
  optimizer and schedule: it reached 48% at epoch 4 and 17% at the end. Only the fresh heads'
  random initialisation differed.

---

## Diarization cannot say who said a word (2026-09-24)

Once the owner had used the multitrack editor (D98), they judged that word attribution was wrong
too often to correct by hand. Before accepting that, two possible causes were checked:
- the pilot clips were short videos full of crosstalk;
- speaker counts were guessed.

Each run below was compared with the stored one and then listened to. **None was stored.** Probe
code and the listening page were discarded; D100 is what followed.

- **A ceiling on the count (short videos).** Most duplicate voice ids came from short videos
  declared as 3 speakers, which was passed as an exact `num_speakers` (previous entry). The 23
  short videos that declare 2 or more were re-diarized with `max_speakers` set to the declared
  count. A pair of old speakers counts as merged when at least 70% of each one's talk falls in the
  same new speaker; similarity is the cosine of the old run's pyannote centroids.

  | Outcome | Episodes | What the old run's own centroids say |
  |---|---:|---|
  | Same count, same partition | 4 | nothing to fix |
  | Merged only near-identical voices | 7 | every merged pair 0.77–0.97 |
  | Merged voices the centroids call different | 8 | a merged pair at -0.01–0.38, 5–24 s each |
  | Merged at 0.46–0.62 | 4 | the ambiguous band for one room |

  Given a ceiling, pyannote on 40–70 s of audio forms one large cluster plus a small one
  (2–7 s). By ear (owner): right on clips with one or two speakers. With three or more, the
  dominant speaker is tracked and everyone who backchannels or interrupts is lumped into one.
- **A two-person interview, told 2, at most 2, or nothing** (episode 205: host and guest,
  72.5 min, 86 gold clips, 3,233 words).
  - *At most 2* returned the stored run exactly: all 1,542 turns identical.
  - *Told nothing*, it found 10 speakers. Two are the same main voices (cos 1.00 and 0.99). The
    other 8 are 4–15 s each, about 68 s in total, and resemble neither main voice (cos ≤ 0.26).
    Between the two main voices, 225 words (7%) change speaker, in 36 of the 86 clips (131 one way,
    94 the other). No gold word lands on a small cluster.
- **The per-word join decides crosstalk words by rule, not by audio.** A word goes to the speaker
  whose turns cover most of it (`speaker_lanes.dominant_speaker`). When both speakers' turns cover
  the whole word, the tie goes to the speaker with more talk time in the episode.

  | Episode 205 | Told 2 | Told nothing |
  |---|---:|---:|
  | Words inside crosstalk | 820 (25%) | 836 |
  | Words decided by the tie | 537 | 538 |

  Under "told 2", 536 of the 537 ties went to the same voice, so about 17% of the words in these
  clips took their speaker from the tie rule. No speaker count changes this: the diarizer is right
  that both people are talking, and a format with one speaker per word cannot say so.
- **The owner's verdict, by ear, with every word coloured by its speaker.** Word-level
  attribution is unusable. Turns are hit or miss: changes in pace, excitement and loudness read as
  a change of speaker, and the host's exaggerated delivery may be the worst case. The same clips
  had looked right as colour bars with a playhead. A bar shows only what the diarizer believes, and
  a half-second error is invisible in it, but it becomes a whole word in the wrong colour.

## One person, two voice ids: how often the diarizer splits a speaker (2026-09-23)

The owner heard two lanes of one clip that sounded like the same person. How often does that
happen across the corpus? Probe code discarded; embeddings as in the next section (WeSpeaker ONNX,
up to 20 stretches of each speaker alone per episode, 4 s max each).

- **Reference distributions** (cosine of mean prints):

  | Pair | Median | 5th–95th percentile |
  |---|---:|---:|
  | One speaker, half its stretches against the other half | 0.94 | 0.85–0.97 |
  | One linked voice (D87) in two different episodes | 0.90 | 0.58–0.95 |
  | Two voices never in the same episode | 0.11 | −0.04–0.34 |
  | Two speakers of the same episode | 0.26 | −0.02–0.65 |

  Two speakers of the same episode sit higher than two voices from different episodes: same room,
  same microphone. So 0.5–0.65 inside one episode is ambiguous, not a split.
- **Coverage.** 166 same-episode speaker pairs; 76 have prints for both (4+ stretches alone).
  The rest fall back to pyannote's stored centroids. D87's "different speakers of one episode
  never passed 0.59" held on the 44 episodes of 2026-09-15 and no longer does: 43 pairs pass 0.5.
- **Long episodes (3+ min; 84 episodes, 140 speakers).** 10 pairs at 0.5 or more. One looked like
  a clear split (0.93, `पहिलाका_अन्तर्राष्ट्रिय_अर्गनाइजरहरू`, S1/S3, declared and diarized 4) but
  the owner heard two people (2026-09-28), one is likely (0.69, `dayahang_rai_miruna_magar`, S1/S3). The other 8 are 0.50–0.65, including pairs
  the owner declared as two people who talk over each other for minutes (दुर्गा प्रसाईं interview,
  0.65, 211 s; `ep_447`, v002/v003, both recurring voices linked separately across many
  episodes, 0.53). Those read as two people in one room.
- **Short videos (under 3 min; 88 episodes, 152 speakers).** Almost all high pairs are here:
  22 of the 27 pairs at 0.6 or more, 12 of the 13 at 0.8 or more, with 5–30 s of talk per
  speaker. 21 of them declared 3 speakers, and a declared count is passed to pyannote as an exact
  `num_speakers` (D79): a 60 s skit with one or two real voices is forced into three clusters.
  Some are skits where one creator voices several characters, where "one person" and "one role"
  genuinely differ.
- **Across episodes.** No two separately linked voices reach 0.6 (the linker's threshold); 23
  voice pairs sit at 0.5–0.6, candidates for missed links.
- **How deep.** Of 197 voices, 47 appear in at least one same-episode pair at 0.5 or more (an
  upper bound: the grey zone included). The strict count, 0.7 or more, is 22 pairs in 13
  episodes, 21 of them short videos. Most duplicate ids are therefore short-video voices with
  little talk time; in long-form speech, confirmed splits are one or two episodes. Only the
  owner's ear can settle the 0.5–0.7 pairs.

## Voiceprints on clean speech and in crosstalk (2026-09-23)

Can a voiceprint say who is speaking, well enough to help attribute words in the multitrack
editor (D98)? Probe code discarded; D99 is what was built on it.

- **Model.** WeSpeaker's ResNet34-LM, the ungated ONNX build (`Wespeaker/wespeaker-voxceleb-
  resnet34-LM`, CC-BY-4.0), fed an 80-bin Kaldi fbank computed in numpy. The fbank matches
  `torchaudio.compliance.kaldi.fbank` to within 2e-4. It embeds into the same 256-d space as the
  per-speaker centroids pyannote community-1 stored with every run: nothing else would explain
  the next line.
- **Clean speech: it works.** 190 single-speaker clips (one diarized voice, no detected overlap,
  3 s or more) of 12 multi-speaker episodes, one window from the middle of each, scored against
  the episode's speakers. The label is the diarizer's, so this measures agreement with it.

  | Window | Against the stored centroids | Against prints from the voice's other clips |
  |---|---:|---:|
  | 0.5 s | 95.3% | 93.7% |
  | 1.0 s | 98.9% | 97.9% |
  | 2.0 s | 99.5% | 98.9% |

  At 1 s, 97% of windows clear a margin of 0.1 over the next speaker, and 99.5% of those are
  right. The stored centroids are as good a print as fresh ones, so every diarized speaker has a
  usable print without a GPU.
- **Crosstalk: it follows the louder voice.** The same windows mixed with another voice of the
  same episode, at the level gaps real overlap has (D95: median |gap| 1.6 dB):

  | Target level | 1 s window picks the target | Right when margin ≥ 0.1 |
  |---|---:|---:|
  | −6 dB | 15% | 15% |
  | −3 dB | 27% | 23% |
  | 0 dB | 52% | 52% |
  | +3 dB | 70% | 72% |
  | +6 dB | 81% | 86% |

  The margin does not separate right from wrong: in a mix, the print is confident and follows
  loudness. It cannot say who said a word inside crosstalk.
- **On the 30 speakers-queue clips.** Of 1,174 words, 728 have one diarized voice and no detected
  overlap; the print disagrees with the lane proposal on 11% of them, 53 words with a margin of
  0.1 or more (1.8 per clip). On the 438 overlapped words it disagrees on 55%: a coin toss, as the
  mixes predicted. Whether the 53 are diarizer errors is for the owner's saved lanes to say
  (`scripts/voiceprint_report.py`).
- **A voice alone is rarer than it looks.** Offering only whole clips with one diarized voice
  (and under 2% crosstalk) left 55 of 197 voices with nothing to hear; a voice that talks only
  between or over others never holds a clip. Offering each clip's longest stretch of the voice
  alone, 1.5 s or longer, leaves 10.
- **Cost.** 0.4 s of CPU per clip (median; 0.8 s worst) to embed its clean words, 26 MB model.

---

## Newer separators do not change the verdict: TF-GridNet and TF-Locoformer by ear (2026-09-23)

A follow-up to the MossFormer2 pilot below: do stronger architectures than MossFormer2 help on the
same clips? The clips were the 30 two-voice gold clips with the most measured overlap (28-49%),
essentially round 1's set, with 19 from the same heated interview. Every model ran on the whole
clip in one pass, with raw output: no mask sharpening, post-filter or diarization gate. The owner
listened to the mix and every model's two tracks side by side, as a vibe check with no per-clip
ratings.

| model | checkpoint | notes |
|---|---|---|
| TF-GridNet | ESPnet WSJ0-2mix (Zenodo 7565926), CC-BY-4.0 | 8 kHz, clean anechoic training data |
| TF-Locoformer | MERL WHAMR! (`merlresearch/tf-locoformer`), Apache-2.0 | 8 kHz, noisy reverberant training data |
| MossFormer2_SS_16K | as in the pilot below, raw | reference |

These were the only public blind two-speaker checkpoints for either architecture; both are 8 kHz,
so their tracks were band-limited to 4 kHz. TF-MossFormer (arXiv 2607.21128) could not be tried:
no code or weights have been released. PixIT (`pyannote/speech-separation-ami-1.0`, trained on
real AMI meetings, with each source tied to a diarized speaker) was set up but not run: its gate
was not accepted, and the verdict came first.

**Owner's verdict: every clip unusable, for every model.** The owner heard a trade-off between
separation and intelligibility. When a track's words are audible, the other voice bleeds into it.
When the separation is clean, the words are broken and cannot be transcribed. This is the familiar
trade-off between interference and artifacts: a mask aggressive enough to remove the other voice
also removes parts of the target's own speech. On these clips, none of the three models found a
point where both were acceptable.

A no-listening number agreed with the ranking but not with the verdict. It pairs each track to a
diarized voice and measures, in the stretches where only one voice speaks, how loud the worse
track's other voice is relative to its own (lower is cleaner). On the 24 clips with at least
0.2 s of solo speech per voice, the medians were:

| | median | worse track above -6 dB | both tracks lean to one voice |
|---|---|---|---|
| TF-GridNet | -2.7 dB | 20/24 | 4 |
| TF-Locoformer | -2.0 dB | 17/24 | 4 |
| MossFormer2, raw | **-3.7 dB** | 17/24 | 5 |
| the mix, unseparated | +1.6 dB | 24/24 | 24 |

Every model separates something relative to the mix, and neither newer architecture beats
MossFormer2. The number is only as good as the diarized turns it relies on.

**What this settles.** An architecture that is better on WSJ0-2mix does not buy anything on real
heavy crosstalk in this corpus. Audio separation is closed as the route to per-speaker references:
roadmap A3 (attributing words in the mix, not separating the audio) is what is left. The tracks, the
per-clip numbers and the experiment code were deleted afterwards; this entry is the record.

## Separation does not give per-speaker labels: MossFormer2 by ear (2026-09-22)

Roadmap A1's first measurement, run as a listening pilot on gold clips with measured crosstalk.
ClearerVoice-Studio's `MossFormer2_SS_16K` (`clearvoice` 0.1.2, weights at revision `407cb03`, both
Apache-2.0) splits a clip into two tracks; the owner heard the mix and both tracks together.

**Owner's verdict: no.** Separation is good on light to moderate crosstalk and struggles on heavy
crosstalk, and -- the part that decides it -- **a track sometimes holds two different people**. A
track that mixes voices cannot say who said what, which is the only thing roadmap A wanted from it.
A2 (child clips in the harness) is therefore not built.

Two rounds, 2026-09-22:

| round | clips | decoding | outcome |
|---|---|---|---|
| 1 | 36 (30 two-voice + 6 three-plus, `>15%` bucket, most overlapped first) | whole clip in one pass | 30 two-voice clips rated: 11 clean, 6 bleeding but usable, **13 useless (43%)** |
| 2 | 50 most overlapped with any crosstalk (38 two-voice, 12 three-plus, 24-50% overlap) | 2 s windows, 1 s hop, stitched | verdict above, by ear; no per-clip ratings |

Round 1 missed A1's proposed bar (at most 20% useless) by more than a factor of two. Both rounds
ran the aggressive setting the owner chose after hearing the model as released: the masks sharpened
x4, a p = 4 post-filter, and a gate muting a track where the diarization has only the other voice
talking (applied only where the track-to-voice pairing was unambiguous, 30/36 and 36/50 clips).

**What predicted a failed split, in round 1's ratings:** not how much the clip overlaps (5/10
useless above 35% overlap against 8/20 below), but the episode (11/19 useless in one heated
interview against 2/11 elsewhere) and the **pairing margin** -- how clearly each track's loudness
follows one diarized voice's turns, computed without listening. Margin >= 0.5: 1/15 useless.
Margin < 0.5: 12/15 useless, none clean. The 0.5 cut-off was read off the ratings afterwards, on 30
clips from few rooms, and was never confirmed on fresh clips.

**Two mistakes worth not repeating.**
- **ClearVoice's own windowing silently swaps voices.** Its wrapper cuts anything over 2 s into 2 s
  windows and concatenates them without matching which output is which voice, so a track can change
  speaker every 1.5 s. Round 1 avoided it by separating each clip in one pass; round 2 did it the
  way continuous speech separation does, rescaling each window to the mix and re-ordering it to
  agree with the previous window on the overlap.
- **One pass was itself out of distribution.** ClearerVoice's training recipe crops to 2 s
  (`max_length: 2`), and the released weights' data is undescribed ("large scale ... open-sourced
  and private"), so a 20 s clip is far longer than anything the model is known to have been trained
  on. Round 2 removed that doubt, and the verdict did not change.

**Why the next separator is unlikely to be enough either.** Target speaker extraction, which takes
a sample of one voice and pulls that voice out, is the natural way to bring episode-level identity
into separation, and the corpus already has enrolment audio in the diarized solo turns. But REAL-T
(Interspeech 2025), built from real AMI/AliMeeting/CHiME-6/DipCo conversations, reports systems
trained on simulated mixtures getting 58-66% of words wrong on real conversational overlap;
performance collapses when the target speaks under 20% of the mixture, swings by 86 points across
different enrolment samples of the same speaker, and falls from 43% to 79% word error going from
two speakers to four. The SLT 2026 REAL-TSE challenge exists because this is unsolved.

**What this leaves for per-speaker references in overlap:** a labelling decision (transcribe the
main voice only, and flag the overlap), or models that write every speaker without separating the
audio first (speaker-attributed or serialised output), scored with cpWER/tcpWER/ORC-WER.

## Synthetic crosstalk does not move real crosstalk (2026-09-22)

The D96 sweep on the 2026-09-21 export (8,575 train, 1,198 val, 750 gold clips), fold-v3, one
A100 run per point from the same base weights. WER is folded, with S/D/I per 100 reference words.
The 2026-09-17 model was decoded on the same val and gold as the reference.

| run | best epoch | val | gold | gold none (489) | gold 0–5% (56) | gold 5–15% (87) | gold >15% (118) |
|---|---|---|---|---|---|---|---|
| p = 0 | 5 | 7.19 | 11.56 | 6.58 (4.87/1.02/0.69) | 9.28 (6.61/1.39/1.28) | 17.26 (10.76/4.62/1.88) | 29.25 (17.46/7.67/4.12) |
| p = 0.1 | 5 | 7.22 | 11.41 | 6.51 (4.85/1.00/0.67) | 9.39 (6.76/1.31/1.31) | 16.99 (10.44/4.65/1.90) | 28.68 (17.25/7.59/3.85) |
| p = 0.2 | 3 | 7.25 | 11.73 | 6.65 (4.94/1.03/0.69) | 9.53 (6.87/1.46/1.21) | 17.53 (10.44/5.19/1.90) | 29.68 (17.21/8.48/4.00) |
| p = 0.5 | 5 | 7.21 | 11.40 | 6.45 (4.76/0.99/0.70) | 9.57 (6.32/1.64/1.61) | 17.26 (10.68/4.92/1.66) | 28.57 (16.81/8.40/3.35) |
| 09-17 model | — | 7.28 | 11.87 | 7.07 (5.02/0.97/1.07) | 10.15 (6.43/1.13/2.59) | 17.26 (10.66/4.81/1.79) | 28.74 (17.36/7.77/3.61) |

Paired on gold against p = 0, 95% interval from resampling episodes:

| gold | p = 0.1 | p = 0.2 | p = 0.5 | 09-17 model |
|---|---|---|---|---|
| all | −0.15 [−0.28, 0.00] | +0.17 [0.00, +0.36] | −0.16 [−0.38, +0.08] | +0.31 [−0.19, +1.11] |
| none | −0.06 [−0.22, +0.08] | +0.08 [−0.09, +0.24] | −0.12 [−0.26, +0.03] | +0.49 [−0.15, +1.68] |
| 5–15% | −0.27 [−0.70, +0.38] | +0.27 [−0.26, +1.19] | 0.00 [−0.54, +1.20] | 0.00 [−0.63, +0.82] |
| >15% | −0.57 [−1.12, +0.06] | +0.43 [−0.33, +1.85] | −0.69 [−1.41, +0.80] | −0.51 [−1.15, +0.63] |

**The sweep was cut short, so the D96 rule was not applied.** p = 0.3 was lost mid-run to a power
cut and the owner then stopped the sweep: p = 0.3 and the second p = 0 seed never ran. No winner
was chosen and no weights were kept (`best/` is uploaded only for a winner). The 2026-09-17
model stays the deployed one. Every point's metrics, transcripts and per-clip counts were in
`Sagyam/nepanglish-asr-flex-ft/flex-xtalk-sweep-2026-09-22/` until 2026-10-03.

- **No crosstalk bucket improved, and there is no dose response.** Every interval holds zero. At
  >15% the change runs −0.57, +0.43, −0.69 as p goes 0.1, 0.2, 0.5: putting synthetic crosstalk
  into up to about 36% of each epoch did nothing distinguishable from run-to-run noise. Val agrees
  (p = 0.5: +0.01 [−0.13, +0.13]).
- **No spillover.** Clean clips hold (`none` −0.12 at p = 0.5), and so do their deletions (1.02 →
  0.99), the D95 check that the model had not learnt to drop its own speaker's short words.
- **What the augmentation did change: fewer insertions, more deletions.** At >15%, p = 0 → 0.5 moves
  insertions 4.12 → 3.35 and substitutions 17.46 → 16.81, but deletions 7.67 → 8.40. The model
  writes less of the other voice, as the labels it trained on ask. Gold labels in overlap keep
  what was audible (D95), sometimes the other voice's words too, and leaving those out counts as
  deletions. So in these buckets gold WER cannot show the gain this augmentation was designed for,
  whether or not the model learned it.
- **Val cannot select for crosstalk.** It has 4 clips over 15% overlap. A crosstalk experiment
  needs a selection split that holds crosstalk, or its winner is chosen on clean speech.
- **The added data.** p = 0 against the 09-17 model (7,052 → 9,774 clips): gold −0.31 [−1.11,
  +0.19], clean clips −0.49 [−1.68, +0.15], both within noise. The crosstalk buckets are
  identical (5–15%: 17.26 against 17.26).
- **Verdict.** More of this augmentation does not help this model on real crosstalk. What is not
  ruled out: (1) the mismatch in shape, since the mixer's bursts have a median of 0.30 s while the
  >15% clips are sustained talk-over; (2) the mismatch in target, since training rewards leaving
  the other voice out while gold sometimes rewards writing it. A model that writes one stream of
  text for one speaker cannot be right both ways. Overlapped speech proper needs a
  speaker-attributed or serialized output, scored with cpWER, tcpWER or ORC-WER (roadmap, sections
  C and D).

---

## Can gold measure a crosstalk fix? Only a large one (2026-09-21)

The owner added 26 recordings (155 clips, all verified by ear, 12 edited) from `chill_pill_clips`
to gold on 2026-09-19 to measure the synthetic-crosstalk augmentation of roadmap item 3. The
09-17 fine-tune's int8 CPU export (playground sidecar, not stored as a run) transcribed all 660
labeled gold clips, scored under fold-v3 against the current labels. It agrees with the stored
bf16 run on the old clips (6.61 against 6.51 on the same 69 clips), and made 0 loops.

- **Gold now has crosstalk.** Before the batch it had 49 overlapped clips, 2 of them >15%. It now
  has 172 (45 episodes): 55 at 0–5%, 50 at 5–15%, 67 at >15%. Overlap is 3.4% of gold audio (the
  corpus is 3.1%); the new clips alone are 13.7%.

  | crosstalk | clips | episodes | WER [95% CI, episodes] |
  |---|---|---|---|
  | none | 488 | 89 | 6.97 [5.79, 8.20] |
  | 0–5% | 55 | 26 | 9.30 [6.18, 12.63] |
  | 5–15% | 50 | 16 | 16.57 [11.74, 22.73] |
  | >15% | 67 | 23 | 28.85 [24.52, 32.86] |

- **Most of the gap is the show, not the overlap.** The new show's clean clips score 17.33 (old
  gold's 6.48). Within the same episode (Mantel-Haenszel) the new clips' ratio against clean is
  0.86 at 0–5%, 1.00 at 5–15% and **1.54 at >15%**; across all gold, 1.23 / 1.24 / 1.61. Only the
  >15% bucket carries a clear crosstalk penalty, and eliminating it entirely would take that
  bucket from ~29 to ~18, about 11 points.
- **The bucket is narrow.** 41 of the 67 >15% clips, and 62% of that bucket's errors, come from
  three long episodes (183–185) of one show, which share a host (v002). Only 8 of the new episodes
  have both clean and crosstalk clips.
- **Smallest detectable paired change** (two-sided 5%, 80% power, clustered by episode). The
  per-clip noise is the disagreement between the 09-16 and 09-17 fine-tunes on old gold. It is
  heavy-tailed, since a handful of clips where one model collapses carry most of the variance, so
  the standardized differences were resampled rather than assumed Gaussian. Simulating clips
  independently understates the noise 3x: it predicts a 0.64-point CI on old gold where the real
  09-16 to 09-17 comparison has 1.93. The limits below are scaled by that 3x. Voice clustering
  gives the same numbers.

  | bucket | clips | WER | detectable change |
  |---|---|---|---|
  | none (regression guard) | 488 | 6.97 | ~1.5 pts (21% rel) |
  | any crosstalk | 172 | 18.95 | ~3.7 pts (20% rel) |
  | ≥5% | 117 | 23.74 | ~5.1 pts (21% rel) |
  | >15% | 67 | 28.85 | ~7.1 pts (25% rel) |

- **Verdict.** Gold can confirm an augmentation that removes about two thirds of the >15%
  penalty (7 of ~11 points). A 10–15% relative gain is within noise. Any result would be mostly
  a statement about one show's roundtables. Halving the detectable change takes about four times
  as many independent rooms with heavy crosstalk (many shows, many hosts), not more clips from
  183–185. Read any augmentation result as a within-episode contrast (crosstalk clips against
  clean clips from the same episodes) so the show's own difficulty cancels.
- **Caveats.** The 3x calibration comes from the whole of old gold and may be worse on a bucket
  dominated by three episodes. The overlap detector is still unchecked by ear.

**Update the same day: 86 more crosstalk clips from one episode.** The owner added one Prime
Television talk show (72.5 min, two voices v192/v193), kept 86 clips (17.9 min, 85 with
crosstalk, 18% of their audio overlapped) as gold and deleted the rest. Labels keep the stronger
voice and never invent words, but drop some of the weaker one. The same int8 model and noise
model were used, and the recalibrated clustering factor is 3.07.

| bucket | clips (before → now) | episodes | Kish effective episodes | WER now | detectable change |
|---|---|---|---|---|---|
| any crosstalk | 176 → 261 | 45 → 46 | 12.2 → 8.3 | 20.67 | 3.56 → 3.13 pts (15% rel) |
| ≥5% | 120 → 205 | 27 → 28 | 7.5 → 5.3 | 24.04 | 4.80 → 3.84 pts (16% rel) |
| >15% | 70 → 118 | 24 → 25 | 6.7 → 5.3 | 28.68 | 6.82 → 5.46 pts (19% rel) |

- The new episode scores 19.29 at 5–15% and 27.99 at >15%, close to chill_pill's 29.46. It has
  one clean clip, so it gives no within-episode baseline.
- **More clips, fewer effective rooms.** The detectable change shrinks by about a fifth if noise is
  per clip. But the new episode now holds 41% of the >15% clips, so the bucket's effective number
  of independent episodes fell from 6.7 to 5.3. Whether a fix generalises across rooms is no better
  known than before.
- **The references penalise hearing the second voice.** A model that transcribes the weaker
  speaker is charged with insertions for the words the label dropped (93 of the model's 783
  errors on these clips are insertions). Score augmentation by deletions and substitutions as well
  as WER, or a real gain can read as a loss.
- Verdict unchanged in kind: gold can confirm a gain of about 5.5 points (a fifth) at >15%, not
  a 10% one, and it speaks for about five rooms.

---

## The retrain on fold-v3 and the redrawn val (2026-09-17)

`indic-transcribe-flex-ft-2026-09-17` is 04c with the standard settings, trained on the D90 split
(6,417 train clips; val 635 clips / 2.18 h in 6 episodes) and scored under fold-v3.

| | val WER | val CER | gold WER | gold CER | gold raw WER | loops |
|---|---|---|---|---|---|---|
| base Flex | 13.15 | | | | | 0 |
| fine-tune 2026-09-17 (bf16) | **5.75** | 4.69 | **6.94** [5.8, 8.3] | 6.93 | 12.95 | 0 |
| same, int8 (accepted) | 5.78 | | 6.92 | | | 0 |
| fine-tune 2026-09-16, rescored under fold-v3 | | | 6.25 | 6.25 | | |

- **No clear change from 09-16.** Paired on the same 505 gold clips, it is +0.68 [−0.04, +1.82]
  points of WER when bootstrapping episodes. 68 clips are better, 70 worse and 367 tied.
- **Val kept falling.** By epoch: 6.84 / 6.18 / 6.06 / 5.89 / 5.84 / 5.75. The best epoch was the
  last and the early stop never fired.
- **CPU:** int8 runs at RTF 0.39 against 0.56 for bf16, on Colab's Xeon.
- **Where the errors are (raw rates per class, not within-episode ratios):**
  - Crosstalk: val goes from 4.5 with no overlap to 11.5 at 5–15%, and deletions grow fastest
    (0.9 → 3.8 per 100 words).
  - Noise: gold below 15 dB SNR scores 9.8 against ~6 above.
  - Reverb: gold with C50 below 40 dB scores 9.8 against 6.1 for dry rooms.
  - Clips under 5 s are the worst on both splits (gold 13.9, val 8.6).
  - A second speaker adds ~4 points on both splits. Code-mixing shows no trend.
- **Outputs** are in the private HF model repo `Sagyam/nepanglish-asr-flex-ft` under the run name
  (commit a13eb37): `best/`, `cpu/`, `harness/`, `hyps/`, `int8/`. From this run on, 04c uploads
  there instead of Drive.

---

## fold-v3: colloquial Nepali folded (2026-09-17)

D89 folds ten kinds of colloquial form (contracted verbs, `-या`, progressive, benefactive, first
person plural, pronouns, `लाउनु`, emphatic `-ै`, loose pairs, unseen forms). Same references, same
text:

| system | gold fold-v2 | gold fold-v3 | val fold-v2 | val fold-v3 |
|---|---|---|---|---|
| Flex fine-tune 2026-09-16 | 6.58 | **6.25** | 12.59 | **12.05** |
| Scribe | 7.08 | 6.68 | | |
| Gemini | 6.38 | 6.16 | | |
| MAI | 6.00 | 5.81 | | |

- **Small.** Item 6's ceiling was 2.02 points of same-word substitutions. Only ~115 of those 1,268
  errors were colloquial-against-standard pairs; the rest are grammar (`थियो`/`थिएँ`,
  `हामी`/`हामीले`, `भने`/`भनेर`).
- **Not fitted to the fine-tune.** Scribe gains most (0.40), Flex 0.33.
- **In the references**, spoken forms are common, not rare: `हैन` 2,230 against `होइन` 992,
  `थिएन` 170 against `थिइनँ` 10, `लाएर` 36 against `लगाएर` 11, `नि` 2,234 against `पनि` 4,671.

---

## Speaker-held-out gold: the retrain (2026-09-16)

The first measurement on a gold pot no training voice speaks in. The HF dataset
(`Sagyam/nepanglish-asr`, commit 5345974, harness `a45d467`) was re-exported:
- **gold**: 505 clips (2.17 h) from 82 shorts/reels, every clip listened to, 23 edited (4.6%).
  None of those recordings feeds train or val. Voice linking finds 93 gold voices, none among
  train's 32; the links are unchecked by ear.
- **train**: 6,131 clips (20.55 h), the old 706 gold clips included. **val**: 921 clips (3.94 h),
  of which 849 come from two podcasts.

`indic-transcribe-flex-ft-2026-09-16` is 04c with the standard settings, fold-v2:

| | gold WER (95% CI by recording) | gold raw WER | gold CER | val WER |
|---|---|---|---|---|
| base Flex, zero-shot | 12.26% | 22.36% | 11.60% | 22.38% |
| **fine-tune** | **6.58% (5.61–7.59)** | 12.36% | 6.25% | 12.59% |

- **Fine-tuning transfers to new voices.** It roughly halves gold WER, with 0 loops before or
  after, so the retry did nothing on this gold.
- **Per recording** WER has a median of 5.3%, a p90 of 11.4% and a maximum of 18.5% (`cars_in_nepal`).
  The CI resamples the 82 recordings. It is 2 points wide, against 4.4 points for the old gold
  resampled by its 27 voices.
- **Training.** Val by epoch: 14.20, 12.94, **12.59**, 12.65, 12.93, then early stopping (patience 2).
  Val is no longer comparable with the 5.58 of 2026-09-15: it now contains the bodybuilders
  roundtable, and 46% of val clips have crosstalk.
- **Gold has almost no crosstalk.** 10% of gold clips have any overlap, and overlap is 0.4% of
  gold audio (train 1.6%, val 7.3%). Gold measures clean single-voice speech, not the podcast
  failure mode that item 2 of the roadmap targets.
- **Recognisers on the same gold** (fold-v2): MAI 6.00%, Gemini 6.38%, Scribe 7.08%. The references
  are their fusion (the fusion itself scores 0.04%), so these are flattered. The fine-tune's 6.58%
  is independent of the references.
- **Selection.** Clips where Gemini returned SAFETY were dropped before gold was labeled (~16%), so
  gold holds only clips all three recognisers transcribed.

**Why val is twice gold: crosstalk (measured the same day).** Folded WER by the overlapped share of
each clip:

| overlap share | gold clips | gold WER | val clips | val WER | train clips (seen) | train WER |
|---|---|---|---|---|---|---|
| none | 456 | 6.40 | 497 | **5.71** | 200 | 7.01 |
| < 5% | 35 | 7.22 | 122 | 9.11 | 116 | 11.65 |
| 5–15% | 12 | 9.86 | 133 | 14.08 | 84 | 13.82 |
| > 15% | 2 | 16.47 | 169 | **25.45** | 151 | 20.30 |

- **With crosstalk removed, val and gold agree** (5.71 against 6.40), so the pipeline is not at fault.
  On val, 81% of errors are in overlapped clips and 49% in the >15% bucket. Deletions rise from 0.9%
  to 5.0% of reference words.
- **One episode dominates val.** The bodybuilders roundtable has 16.52% WER and 83% of val's errors;
  its clean clips alone score 8.54%. ep_612 scores 6.97%, the tech reviews 1.9–3.3%.
- **The model does not fit crosstalk even on clips it trained on.** Train clips with >15% overlap
  still score 20.30% after 3 epochs (deletions 7.0%). That is why val sat at ~12.6 from epoch 3:
  it is not a generalisation gap that more epochs would close. Only 2.5% of train clips are >15%
  overlapped. The references in overlap are screened fusion output, and nobody has listened to
  whether they are a consistent target.

**What the 6.58% is made of (error mining, 2026-09-17).** The 1,483 folded errors, each assigned
to the first rule that fits. The votes compare the word with the three recognisers' own
transcripts. Those recognisers are what the reference was fused from, so a vote is a proxy, not
ground truth.

| bucket | errors | WER pts | what it looks like |
|---|---|---|---|
| clip edge (first/last word) | 169 | 0.75 | reference holds a cut fragment (`सक्नुहु`), the model completes it; edge-word WER 12.7% |
| Devanagari spelling variant | 56 | 0.25 | vowel length, nasal marks, halant, स/श/ष, ब/व, ण/न |
| number / unit | 153 | 0.68 | `साढे नौ फिट` → `9.9 ft` (a real error: 9.5), `किलो` → `kg`; also catches छ-forms read as six |
| ≥2 recognisers side with the model | 132 | 0.59 | reference suspects: `गको` / `गएको`, dropped fillers |
| all 3 recognisers agree with the reference | 266 | 1.18 | clear model errors: brands (`ElevenLabs` → `11 lamps`, `Api` → `Appy`), English (`firm` → `form`) |
| split vote | 707 | 3.14 | suffixes (`हामी`/`हामीले`, `कुरा`/`कुराहरू`), colloquial against standard forms (`देछु`/`दिएछु`, `चै`/`चाहिँ`) |

- **Noise shows at the low end.** 39 gold clips below 10 dB SNR score 12.58%, against ~6% everywhere
  above. `api_base_camp`, recorded beside a waterfall, has a median SNR of 10.6 dB and 11.6% WER.
- **Concentration.** 113 clips are error-free; the worst 10% of clips hold 34% of errors. Clips
  the owner edited score 8.79%, against 6.48% for clips accepted unchanged.

Outputs are on Drive under `MyDrive/nepanglish-asr/indic-transcribe-flex-ft-2026-09-16/`: `best/`,
`harness/` for the Models page, and gold hyps. No CPU export or playground bundle was built.

---

## The current model (2026-09-15)

`indic-transcribe-flex-ft-2026-09-15` is a 04c full fine-tune of Indic-Transcribe-Flex with the
standard settings (6 epochs, peak LR 1e-5, best epoch 6). Its epochs were picked under fold-v2.
It is on the Models page, and it is the model the mic playground runs (D85).

| weights | val WER | gold WER | gold raw WER | gold CER | loops |
|---|---|---|---|---|---|
| bf16 (GPU) | 5.58% | 9.54% | 13.76% | 7.62% | 0 |
| **weight-only int8 (CPU export)** | **5.54%** | **9.58%** | — | — | 0 |

- **Training.** Val by epoch: 6.63, 5.89, 5.90, 5.75, 5.62, 5.58. The run took about 20 minutes,
  at ~620x realtime and ~88% GPU utilisation.
- **Same model as 2026-09-12.** The earlier fine-tune, rescored under fold-v2, gave val 5.59 and
  gold 9.65. The gap is within the ~0.3-point noise between identical runs.
- **The loop retry still earns its keep.** Greedy alone gave gold 10.46% with 7 looping clips; the
  retry fixed all 7.
- **int8 is free.** It gave the same text as bf16 on 337 of 403 val clips, and 04c's rule
  (int8 only within +0.3 of bf16 on val, with no more loops) accepted it.
- **CPU speed** is in [CPU inference](#cpu-inference-2026-09-15).

---

## Benchmark snapshot: gold (706 clips, 2.3 h)

The fold-v2 column was measured against `exports/gold/gold.jsonl`, with the recognisers' text read
from the harness. That source gives Scribe / Gemini / MAI 13.11 / 11.96 / 11.99 under fold-v1,
not the figures in the fold-v1 column, which came from the bake-off's copy of their text. Raw WER
does not depend on the fold.

fold-v2 also drops fillers and folds numbers, contractions and colloquial Nepali. Every system
gains 1.7–2.3 points under it, and the fine-tuned Flex no longer leads Gemini: they tie.

| Model | Setup | Folded WER (fold-v1) | Folded WER (fold-v2) | Raw WER | CER | Loops | Notes |
|---|---|---|---|---|---|---|---|
| **Scribe v2** | Cloud API (in ref) | 12.73% | 11.40% | 20.14% | 9.93% | 0 | Commercial; fused into reference |
| **Gemini 3.8 Flash** | Cloud API (in ref) | 12.03% | 9.66% | 20.64% | 10.69% | 0 | Commercial; fused into reference |
| **MAI Transcribe 2** | Cloud API (in ref) | 12.47% | 10.21% | 20.98% | 11.38% | 0 | Commercial; fused into reference |
| **Indic-Transcribe-Flex** | Zero-shot | 18.2% | — | — | 14.0% | 4 | Baseline |
| **Indic-Transcribe-Flex** | 2026-09-12 FT, greedy | 13.20% | — | 16.15% | 9.40% | 7 | 6 epochs (best ep 5) |
| **Indic-Transcribe-Flex** | 2026-09-12 FT + retry | 11.44% | — | 14.41% | 8.09% | 0 | 04c's decoder |
| **Indic-Transcribe-Flex** | 2026-09-12 FT, greedy + cap + retry | 11.53% | 9.65% (val 5.59%) | 14.52% | 8.07% | 0 | Standard decoder, on reloaded bf16 weights |
| **Indic-Transcribe-Flex** | 2026-09-12 FT, beam 4 + cap + rp1.1 + retry | 11.10% | — | 14.01% | 7.85% | 0 | Not adopted: ~4x decode time; chosen on gold |
| **Indic-Transcribe-Flex** | **2026-09-15 FT + retry** | — | **9.54%** (val 5.58%) | **13.76%** | **7.62%** | **0** | **Current model** |
| **Whisper-large-v3-turbo** | Zero-shot | 123% | — | — | — | 271 | Unusable zero-shot |
| **Whisper-large-v3-turbo** | Fine-tuned, greedy | 14.62% | — | 17.72% | 8.68% | 0 | 5 epochs (still improving) |
| **Omnilingual CTC-1B v2** | Fine-tuned (partial) | ~16.6% (val) | — | — | — | 0 | Stopped at epoch 6 |

Flex won the fine-tuning comparison. It made fewer errors than Whisper on 361 gold clips and more
on 163, with 182 ties. The gap is in the podcasts; the tech reviews are even. Whisper-turbo and
Omnilingual CTC were not fine-tuned further. Their notebooks (`04a`, `04b`) and the bake-off
notebook (`03`) were removed on 2026-09-14.

---

## How big gold has to be: voices, not hours (2026-09-16)

Measured on run 5 (the current model on the 706-clip gold pot) by bootstrapping its per-clip
errors 4,000 times. The question was what size gold has to reach before its WER is worth
publishing; the answer is that the number of clips stopped being the binding constraint a while
ago.

The same 9.54% carries three different intervals depending on what a resample treats as
independent:

| Resampled unit | 95% CI | Width |
|---|---|---|
| Clips | 8.79 – 10.30 | 1.52 pts |
| Episodes (36) | 7.26 – 11.33 | 4.07 pts |
| **Voices (27)** | **7.34 – 11.70** | **4.36 pts** |

Clips of one speaker are not independent evidence about the next speaker, so the voice-clustered
interval is the one a corpus can claim. It is nearly three times the clip interval, because
per-voice WER runs from 2.14% (v017) to 22.05% (v011) — between-voice variance dominates
everything else, which is the same thing the voice-exposure axis says (see the clip-classes
section).

That makes the clip curve misleading and the voice curve the real one:

| Clips (resampling clips) | CI width | Voices (resampling voices) | CI width |
|---|---|---|---|
| 706 (2.3 h) | 1.58 pts | 27 | 4.27 pts |
| 1,500 (4.9 h) | 1.06 pts | 60 | 2.92 pts |
| 3,000 (9.8 h) | 0.72 pts | 100 | 2.29 pts |
| 5,000 (16.3 h) | 0.58 pts | 150 | 1.85 pts |

A two-stage bootstrap (draw voices, then clips within each) prices the trade-off directly. At a
fixed budget of 700 clips:

| Shape | CI width |
|---|---|
| 7 voices x 100 clips | 8.33 pts |
| 27 voices x 26 clips (what gold was) | 4.46 pts |
| 70 voices x 10 clips | 2.86 pts |
| 140 voices x 5 clips | 2.19 pts |

Depth per voice saturates at about 20 clips: going from 20 to 80 clips a voice buys 0.2–0.5
points at any voice count, while going from 27 to 60 voices buys 1.6. **Roughly 60 voices x 20
clips (~1,200 clips, ~3.9 h) puts the published interval near +/-1.5 points; 100–120 voices is
what it takes to get near +/-1.**

Two consequences for how gold is filled:

- A clip is worth adding in proportion to how new its speaker is. Twenty clips from a voice
  already in gold are worth less than five from a voice that is not.
- Diversity on the other axes is only free when it does not cost voices. Hunting the extremes
  (crosstalk, low SNR, narrow band) concentrates on a few noisy episodes — sorting the queue by
  crosstalk returns one roundtable's clips for pages — so the hunt has to be run per episode, or
  gold buys rare conditions by spending voices.

Separately, this is measured on gold as the seed built it, and gold's clips were chosen by hand
from episodes that also fed train. It bounds precision, not leakage; see the leakage section.

---

## Decoder search (2026-09-13)

Gold was treated as a dev set.

- **The standard decoder is greedy + length cap + loop retry,** for every model, run and report.
  Post-processing is not worth it beyond these cheap parts.
- **Best decoder found: `beam4+cap+rp1.1+retry`.** Gold WER went 11.51 → 11.10% (Δ −0.41, 95%
  episode interval [−0.60, −0.19]) and CER 8.11 → 7.85%. Val went 7.57 → 7.27%. It was rejected:
  - **Too costly.** The gain is real but small, and it costs about 4x greedy's decode time.
  - **Optimistic.** The arm was chosen from ~20 on gold; val, which played no part in the choice,
    shows only −0.30.
  - **At the noise level.** Identical training runs already differ by ~0.3 on val.
  - The experiment's decision rule picked it because the rule had no cost term; the owner
    overrode it on cost.
- **The standard is free.** `greedy+cap+retry` equals 04c's decoder: 11.53 vs 11.51, Δ +0.02
  [+0.00, +0.06]. The cap only makes a looping clip stop at 13 tokens per second of audio instead
  of running to 300 tokens.
- **Where the cap is in the code.** The mic playground caps every decode. 04c caps only its retry:
  the first greedy pass still runs to 300 tokens, which changes nothing but the time a looping
  clip takes. A batched cap is a logits processor passed to `generate`:
  - each clip's cap is `min(300, ceil(13 × seconds))` tokens;
  - once a row's generated length reaches its cap, every score in that row except end-of-text
    goes to −inf;
  - under beam search, row `r` belongs to clip `r // num_beams`.

  A plain class with `__call__(input_ids, scores)` in a `transformers.LogitsProcessorList` worked
  with the Flex port's `generate`, and every clip of a batch stopped at exactly its own cap.
- **The retry is what earns its keep.** Decoding 8 looping clips a second time took greedy from
  13.31 to 11.51.
- **Global anti-repetition makes greedy worse.** Repetition penalty 1.2 cost +1.11 points (202 clips
  worse, 81 better), and n-gram blocking +0.51. 25% of gold references repeat a 6-token span,
  which blocking can never reproduce.
- **Beam alone does not replace the retry:** beam 4 still loops on 2 gold clips.
- **A WER below 10.5% (fold-v1) is out of reach by decoding.** Any further gain has to come from
  training or data.

### The anatomy of autoregressive loops

- **When greedy decoding sticks.** It falls into a self-reinforcing loop when cross-attention has
  little to attend to: a pause, or a filler such as `अँ` or `उम्`. Natural reduplication does it
  too: `mixed-mixed`, `खोज्दै खोज्दै`, `21, 21`.
- **The audio in these clips is clean.** Pushed past the repeated token with a mild repetition
  penalty (1.2), the decoder goes back to the audio and transcribes the rest of the clip with
  near-zero errors.

---

## Learning curve: more of the same data does not help (2026-09-13)

> **Superseded on 2026-12-22** by *More hours still pay*, above: on a gold set with no voice in
> train, more hours of the same voices do lower WER. Kept for its numbers; its gold slope (about
> 0.25 per doubling) agrees with the new one, and only its reading of the flat val did not hold.

One draw was run of Flex trained on 25% and 50% of the training episodes. The owner stopped the
experiment there, judging the answer clear.

- **Design.**
  - Whole episodes were drawn per genre (podcast / tech review), each to the nearest fraction of
    its hours, in a seeded order. The subsets nest within a draw: 25 ⊂ 50 ⊂ 75 ⊂ 100.
  - Every point got the full run's optimizer steps: its subset repeats within each epoch.
  - Each run kept its best epoch by val.
  - Decision rule, fixed before the runs: a val gain of ≥ 1.0 from 50% to 100% means volume
    helps; < 0.5 means saturated.
  - Draw 1 and both 75% points were not run.

  | point | hours | val WER | gold WER |
  |---|---|---|---|
  | 25%, draw 0 | 4.6 | 7.61 | 12.07 |
  | 50%, draw 0 | 9.3 | 7.45 | 11.84 |
  | 100% (2026-09-12 weights) | 18.3 | 7.57 | 11.53 |

- **Val is flat**, within the ~0.3 run-to-run noise. The rule reads −0.12 for 50%→100%, which
  means saturated.
- **Gold falls ~0.25 per doubling.** Part of that gain is gold episodes entering training, which
  new episodes would not give.
- **Paired gold test, 25%→50%.**
  - Clips whose episode stays unseen gain +0.24 [−0.29, +0.77] from doubling the hours.
  - Clips whose episode joins training gain +0.87 [+0.37, +1.42].
  - So an episode's own speakers are worth +0.62 [−0.16, +1.39] beyond the hours. That points at
    new speakers, but the interval includes zero.
- **Caveats.**
  - One draw only, so the spread between draws is unmeasured.
  - Val is 83% one podcast: 336 of its 403 clips come from `ep_612`.
  - The curve is flat for *this* distribution: 27 recurring voices and one tech-review host. That
    is why new gold must be new speakers.

---

## Crosstalk explains the podcast errors; speaking rate and CMI do not (2026-09-13)

- **Method.**
  - pyannote `speaker-diarization-community-1`, with overlap detection, ran on all 42 whole
    episodes at the declared speaker count: 17 minutes on an A100.
  - Clip-level features for all 1,109 gold and val clips were joined to Flex's per-clip errors
    (standard decoder, 2026-09-12 weights). The analysis code was discarded.
- **Speaker attribution is reliable except where it matters most.**
  - pyannote and the EDA's ECAPA voice prints are independent systems. They agree on who is
    talking in 97.3% of 41,285 three-second windows in multi-speaker episodes.
  - They agree on 99.2% of the windows pyannote calls single-speaker, which are 82% of windows.
  - The disagreements sit in the other 18%: turn changes and overlap.
- **Crosstalk is common inside clips.**
  - In multi-speaker episodes, 25% of clips contain some overlap, and 27% have two speakers
    talking ≥ 0.5 s each.
  - Overlap is 2.1% of clip time overall, and up to 10% in `on_air_with_sanjay_796`, the
    3-speaker episode.

  | overlap share of clip (podcasts) | clips | WER % [episode 95% CI] | share of errors |
  |---|---|---|---|
  | none | 747 | 9.01 [7.42, 11.53] | 50% |
  | 0–5% | 143 | 12.59 [10.23, 16.56] | 24% |
  | 5–15% | 77 | 17.81 [14.21, 20.18] | 19% |
  | > 15% | 26 | 24.29 [16.78, 27.91] | 8% |

- **Within an episode** (Poisson with episode fixed effects and episode-clustered SEs), the error
  rate ratios are:
  - **1.49 [1.32, 1.69] per 10 points of overlap share;**
  - 1.22 [1.00, 1.50] for a clip with two speakers;
  - 1.28 [1.15, 1.41] per 10 points of filler share;
  - 1.01 [0.93, 1.11] for speaking rate and 1.06 [0.98, 1.14] for CMI, i.e. no effect, which
    matches the EDA.

  Together these factors explain 14–17% of clip-level deviance.
- **What overlap does.** Deletions go from 1.6 to 8.3 per 100 words, and substitutions from 6.0 to
  12.9. Near-miss spellings stay flat (~1.5), so these are real misrecognitions and dropped words,
  not scoring artefacts.
- **Counterfactual.** If overlap clips had the no-overlap error rate, gold would be ~8.8% instead
  of 11.53% (fold-v1), and val 6.9% instead of 7.57%. That is the largest lever measured so far.
- **Not everything.** Across the 16 podcast episodes, overlap and WER correlate at only Spearman
  0.39. `ep_447` is at 20.7% WER with 1.8% overlap, so episode- or speaker-level effects remain.
- **Caveats.**
  - The overlap detector has not been checked by ear.
  - In overlap, the fused reference is at its least reliable: whose words are they, and are
    backchannels kept? Some "deletions" may be reference choices.
  - Single-host episodes were diarized with one speaker, so they have no overlap by construction.

The harness now measures overlap on every clip at ingest (D77), and the Models page breaks each
run down by the same buckets.

### Error skew and the long tail (2026-09-12 weights, fold-v1)

- **By genre:**
  - 1-speaker tech reviews (19 episodes): **3.5% WER**, near-human.
  - 2-speaker podcasts (15 episodes): **13.5% WER**.
  - 3-speaker podcast (`on_air_with_sanjay_796`): **22.2% WER**.
- **Long tail:** the median episode WER is **4.6%**, and the worst 10% of clips hold **46% of all
  errors**.

---

## Clip classes on the current model: what splits WER and what is ruled out (2026-09-15)

- **Method.** Every clip classified (D87); the gold run of `indic-transcribe-flex-ft-2026-09-15`
  (706 clips, 36 episodes, fold-v2) split by each axis. The ratio is the Mantel-Haenszel
  within-episode error-rate ratio against the axis's baseline, and the interval resamples
  episodes. Each axis is taken alone: the ratio adjusts for the episode and nothing else. The
  Models page shows these numbers live.

  | axis | bucket (clips) | WER | ratio [95% CI] | verdict |
  |---|---|---|---|---|
  | crosstalk | none (511) | 6.80 | baseline | **splits** |
  | | 0–5% (101) | 11.01 | 1.37 [1.19, 1.66] | |
  | | 5–15% (67) | 14.87 | 2.11 [1.60, 2.73] | |
  | | >15% (27) | 22.40 | 3.25 [2.03, 4.65] | |
  | speakers in clip | 1 (470) | 6.74 | baseline | **splits** |
  | | 2 (228) | 12.53 | 1.45 [1.18, 2.05] | |
  | turn changes | 0 (470) | 6.74 | baseline | **splits** |
  | | 1 (53) | 9.02 | 0.97 [0.70, 1.25] | |
  | | 2+ (183) | 13.93 | 1.63 [1.28, 2.38] | |
  | bandwidth | 6.5+ kHz (578) | 9.96 | baseline | splits, *downwards* |
  | | 4.5–6.5 kHz (116) | 6.70 | 0.75 [0.40, 0.98] | |
  | pause share | <2% (412) | 9.44 | baseline | ruled out |
  | | 2–10% (217) / >10% (77) | 9.54 / 10.77 | 0.96 [0.82, 1.16] / 0.87 [0.66, 1.38] | |
  | clip length | 5–15 s (255) | 9.97 | baseline | ruled out |
  | | <5 s (165) / 15+ s (286) | 9.19 / 9.39 | 0.89 [0.61, 1.03] / 1.04 [0.76, 1.28] | |
  | CMI (descriptive) | 0 (101) | 6.27 | baseline | ruled out |
  | | <15 / 15–30 / 30+ | 10.12 / 11.66 / 8.54 | 1.35 [0.95, 2.25] / 1.10 [0.66, 1.58] / 1.15 [0.91, 1.78] | |

- **Crosstalk still leads**, and more steeply than under fold-v1: over 15% overlap triples the
  error rate within an episode. Two speakers and 2+ turn changes split WER too. The three axes
  travel together, so each ratio carries part of the others.
- **A single hand-over does not hurt** (0.97). Only repeated back-and-forth does.
- **Ruled out: pauses, clip length, CMI.** A clip's pauses were the suspected trigger for decoder
  loops, but the current decoder's loop retry leaves no trace of them in WER.
- **Bandwidth runs the wrong way.** The band-limited clips (4.5–6.5 kHz; 99 of the 116 are
  podcast clips) do *better* within their episodes, and the interval only just clears 1. Nothing says narrow audio is easy, so the likely reading is a confound with the axes above;
  listen before building on it.
- **Noise splits WER only through crosstalk.** By Brouhaha's speech-to-noise ratio, against
  45+ dB (357 clips):
  - 35–45 dB gives 1.28 [1.02, 1.80], 25–35 dB 1.77 [1.04, 2.14] and 15–25 dB 1.98
    [1.61, 2.95] within episodes, while the pooled WER per bucket is flat, because the noisier
    buckets are full of easy tech reviews.
  - Crosstalk rises as SNR falls, though, from 1.0% to 3.8% of the clip: a second voice is noise
    to Brouhaha. On the 511 gold clips with no crosstalk, every SNR interval holds 1
    (35–45 dB: 1.08 [0.74, 1.26]).
  - So by this measure the corpus's background noise is not a source of errors. Item 3's noise
    augmentation is insurance for audio the corpus does not have yet, not a fix for measured
    errors. Trained into Flex on 2026-10-11, it tied vanilla everywhere, the noisy clips included
    (score-cards/flex-score-card.md, *Augmentation on Flex*).
- **Reverb is ruled out.** C50 is 55+ dB (a dry room) for 591 of 706 gold clips, and no bucket's
  interval clears 1. The one reverberant episode, the six-speaker `ep_344` roundtable (median C50
  43 dB), has too few gold clips to say more.
- **Voice exposure cannot be measured on this gold.** Gold shares its speakers with train (see
  Leakage verification). Only one gold voice is unseen in train: the guest of `ep_612`, a val
  episode, 50 clips. The guest's ratio against the seen host of the same episode is 1.20, from
  one episode, so there is no interval. That is item 5's argument, now as a number.
- **Declared gender and age cannot be separated from genre.** Female-declared clips are at 4.38
  WER, but almost all of them are the tech-review host's clean monologues. With no within-episode
  contrast, there is no ratio.
- **Word classes.**

  | class | words | WER | CER |
  |---|---|---|---|
  | Devanagari | 14,722 (63%) | 9.04 | 10.20 |
  | Latin | 8,252 (36%) | 6.82 | 8.07 |
  | at a code-switch | 8,742 (38%) | 7.31 | 9.51 |
  | first or last word of the clip | 1,411 (6%) | **11.13** | 10.45 |
  | numbers | 699 (3%) | 8.01 | 23.39 |

  - **A code-switch is not where errors land.** Switch words are no worse than either script's
    words. With the clip-level CMI result, code-mixing is ruled out as a cause of errors twice.
  - **Clip edges are the worst words**, which points at VAD cuts through a word.
  - **Number CER is mostly spelling.** A digit against a number word is a match in folded WER
    but a full character error, as in the run's own CER.
  - **Caveat.** The references are still the fused consensus (below), least reliable in crosstalk.

---

## The joint fit: overlapped time and rapid hand-overs are two enemies; the second speaker is exonerated (2026-09-15)

The crosstalk study's joint Poisson — episode fixed effects, episode-clustered SEs, offset log
reference words — run on the current model's gold run (706 clips, 36 episodes, fold-v2+norm-v3)
with all covariates together instead of one axis at a time. Covariates from the stored spans and
the newest diarization run; filler share is fillers per raw reference token. Analysis code
discarded.

| covariate | alone | joint |
|---|---|---|
| overlap share, per 10 points | 1.61 [1.42, 1.82] | **1.52 [1.35, 1.71]** |
| 2+ speakers in clip | 1.48 [1.10, 1.99] | **0.85 [0.66, 1.09]** |
| 2+ turn changes | 1.64 [1.23, 2.18] | **1.51 [1.25, 1.83]** |
| filler share, per 10 points | — | 1.07 [0.93, 1.24] |
| pause share, per 10 points | — | 0.97 [0.88, 1.06] |

- **Validation.** The bucket-alone fit reproduces the clip-classes table's ratios (1.32 / 2.05 /
  3.03 against the page's 1.37 / 2.11 / 3.25), and the recomputed classes match every clip's
  stored ones.
- **Overlapped time barely attenuates** (1.61 → 1.52): it is not the other axes in disguise.
- **The second speaker collapses** to 0.85, interval holding 1. Since 2+ turn changes requires
  two speakers, its coefficient is read off clips with a second voice but at most one
  hand-over — exactly the clips the clip-classes table already found harmless (0.97). A polite
  second voice costs nothing.
- **Rapid hand-overs keep their weight** at zero measured overlap: 1.51. Filler share's 1.28
  from the old study does not replicate on this model; pause stays ruled out. Together the five
  explain 17.6% of within-episode deviance.
- **Counterfactuals (joint fit).** 9.54% now; **8.03%** with overlap set to zero — the extraction
  prize, 16% of errors; **7.32%** if hand-over churn goes too (23%). The earlier 11.53 → 8.8
  counterfactual credited overlap with hand-over difficulty that is not overlap.
- **The reference is bounded, not acquitted.** Scoring substitutions and insertions only,
  overlap still carries 1.36 [1.24, 1.50] and hand-overs 1.41. The deletions charged in overlap
  clips are dominated by response tokens — हजुर, त, नि, you, हो, Thank — both the hardest to hear
  under crosstalk and the reference's least reliable keep-or-drop choices. The by-ear audit
  listens for exactly these.
- **For the roadmap.** Extraction (item 2) pays only on the overlapped seconds (~1.5 points);
  the ~0.7 points of hand-over churn need augmentation or a better architecture (items 3–4).
  Extraction does not need to erase the other voice, only the overlapped seconds.
- **Caveats.** Identification comes from the 16 multi-speaker episodes; dispersion is about 2,
  and episode-clustered SEs are the crosstalk study's convention for that.

---

## Overlap windows: how long they are and who is louder (2026-09-15)

A corpus-wide characterisation of crosstalk, to ground the synthetic mixing of roadmap item 3 in
what real overlap looks like rather than in LibriMix-style guesses. Analysis code discarded; every
number here is re-derivable from the stored spans and the newest diarization run.

- **Method.** Overlap windows are the measured D77 detector spans on **all 7,075 clips** (not just
  gold and val, which is what the 2026-09-13 study's 25% of clips and 2.1% of clip time cover).
  Speaker identity comes from the current pyannote community-1 run (D78/D79). Loudness is
  broadband frame RMS (25 ms window, 10 ms hop) of each speaker's **solo** speech — frames where
  only that speaker is active — referenced locally within ±15 s of each window, with an
  episode-global reference as fallback. No source separation ran, so "who is louder" is an energy
  model over solo reference levels, not a measurement of the two voices inside the window.
- **Overlap is common in clips but rare in time.** 1,887 of 7,075 clips (27%) carry 4,250 measured
  windows, 2,714 s in total — **3.1% of all clip audio**. The diarizer's own turn overlaps agree
  with the detector within 1% (2,694 s vs 2,714 s inside clips).
- **Windows are short.** 83% are under 1 s; only 84 windows (2%) exceed 3 s. The shape is a burst
  distribution — backchannels, interjections, laughter over speech — not extended duets.

  | percentile (s) | d10 | d20 | d30 | d40 | d50 | d60 | d70 | d80 | d90 | p95 | p99 | max |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | window duration | 0.07 | 0.17 | 0.27 | 0.35 | **0.42** | 0.52 | 0.66 | 0.89 | 1.33 | 1.93 | 4.03 | 8.94 |

- **Per overlapped clip.** Median total overlap 0.81 s (5.4% of the clip); p75 1.74 s (10.8%), p90
  3.48 s (20.2%), p99 9.3 s (51%). Median 2 windows per clip.
- **The two voices are nearly always at comparable levels.** Over the 3,450 windows (≥ 0.2 s) where
  both speakers have a solo reference — 33 (episode, pair) units — the **per-pair median level gap
  is 1.59 dB, IQR 1.17–2.06 dB, p90 2.51 dB, and no pair exceeds ~3.0 dB**. One voice is louder in
  ≥ 90% of a pair's windows in only 5 of the 33 pairs (gaps 0.9–3.05 dB); elsewhere the direction
  flips between windows, which at sub-dB gaps is estimate noise.
- **The mix itself confirms near-equality.** The measured level inside an overlap window sits
  **+0.78 dB above the louder speaker's solo reference** (p5 −4.2, p95 +6.2), and ~1.5 dB below the
  incoherent power-sum of the two solo references. That is the signature of two comparable sources
  actually summing: the "quieter" voice is fully audible, only ~7 dB down, not masked.
- **The negative finding: there is no consistently louder voice to train on.** Real crosstalk in
  this corpus is near-equal-level mixing, so a "focus on the dominant voice" model would discard
  roughly half the overlap energy on data that does not resemble the corpus. Target-speaker
  conditioning, if used, must key on voice identity, not level.
- **What item 3's mixer should sample** (all from these measurements): 2 speakers per window;
  duration from the decile table above (median ~0.4 s); level gap over 0–3 dB with mass at 1–2 dB;
  incidence such that ~27% of clips carry ≥ 1 window but only ~3% of frames are overlapped.
- **Caveats.** Loudness is solo-frame RMS, so sub-1-dB direction calls are noise and per-speaker
  levels inside a window were never separated; the diarizer labels are model outputs; the overlap
  detector remains unchecked by ear; and the fused reference is at its least reliable exactly in
  these windows (as the studies above warn).

---

## The reference is a consensus of the systems it scores

- The references are an LLM fusion of Scribe, Gemini and MAI (D74). Only 3 of 1,170 verified
  labels were ever edited, and 82% of clips were screened.
- The commercial models' ~12% WER (fold-v1) is their distance from their own consensus.
- Under fold-v1, Flex at 11.44% WER and 8.09% CER beat all three on their own consensus. On CER,
  that is an ~18–29% relative error reduction.
- Under fold-v2, Flex (9.54%) ties Gemini (9.66%) and beats Scribe and MAI.

## Leakage verification (D76)

- **Verified on disk:** 0 shared clip IDs, 0.0000 s of shared audio, and 0 exact transcript
  overlaps longer than 5 characters.
- **Adjacent clips.** Ten clips share a VAD cut boundary with a clip in the other pot (clip 23 is
  train, 24 and 25 are gold, 26 is train), but their audio samples are strictly disjoint.
- **Gold is not held out by speaker or episode:** 36 of 42 episodes have clips in both pots. The
  val set (4 unseen episodes) is the out-of-sample check: 7.60% under fold-v1 on the 2026-09-12
  model.

---

## CPU inference (2026-09-15)

**Base Flex on the owner's Ryzen 7 7700X.** Base Flex has the same architecture and speed as the
fine-tune. It ran with 8 threads, plain PyTorch and the KV cache, over 10 gold clips (117 s, 2.5–20
s each).

| variant | RTF | ms/token | WER (base model) |
|---|---|---|---|
| fp32 | 0.41 | 54 | 21.8% |
| **bf16** | **0.18** | **23** | **21.8%** (8/10 texts identical to fp32) |
| dynamic int8, per-tensor | 0.11 | 15 | 96.7%, 4 loops |
| dynamic int8, per-channel | 0.11 | 15 | 112.5%, 2 loops |

- **Decoding is the cost.** The encoder takes ~0.015 s per second of audio. Nepanglish runs about
  8 tokens per second of speech, and each token re-reads the 24 decoder layers, which is
  memory-bound.
- **bf16 is fast on this CPU.** Zen 4 has bf16 instructions, so bf16 runs 2.3x faster than fp32.
  The model card's "bf16 is slower on CPU" holds only on CPUs without them.
- **Dynamic int8 quantizes activations, and Flex cannot take it.** Besides the loops, the output
  lost the mixed-script convention: English came out in Devanagari.
- **Weight-only int8** (`notebooks/src/cpukit.py`) keeps activations in bf16 and stores int8
  weights with one scale per output channel. On a full-size Flex with random weights it decoded at
  16.5 vs 24.5 ms/token (1.5x).

**Measured on the 2026-09-15 fine-tune:**
- **Accuracy.** Weight-only int8 costs nothing measurable. The table is in
  [The current model](#the-current-model-2026-09-15).
- **Speed on the 7700X, through the mic playground's sidecar (8 threads).** A 20 s gold clip
  decoded in 2.3 s (RTF 0.11). Loading the model takes 5.2 s, and it holds 1.6 GB. The owner found
  push-to-talk from a live microphone "very fast".
- **Speed on Colab's Xeon,** which has no bf16 instructions: int8 ran at RTF 0.41 against 0.57
  for bf16. Only the ratio carries over to another CPU.
- **Output on the CPU.** On the 20 s clip, the playground's text matched the notebook's GPU text
  except for one word, which is not in the reference either.

**Flex is not a streaming model.** It decodes a whole utterance at once, so live use means
cutting the microphone at pauses and transcribing each utterance. The playground is push-to-talk
for that reason.

---

## Technical traps and operational gotchas

- **Two copies of `fold.py`.** The notebook scores with the copy in the HF dataset's `harness/`,
  and the Models page scores with the harness's own. Both have held fold-v2 since 2026-09-15 (HF
  commit `b1e25c6`). Check that `fold_version()` agrees on both sides before comparing a notebook
  number with the page.
- **Edit sources, not notebooks.** Notebooks are generated from `notebooks/src/`:
  - `ftkit.py` is the shared training kit, embedded via `%%writefile`;
  - `cpukit.py` is the weight-only int8 export, embedded via `%%writefile` and copied into
    `OUT/cpu/` (load it with `cpukit.load_int8`);
  - `build_finetune.py` builds notebook 04c (`python notebooks/src/build_finetune.py`).
- **The batch probe must keep gradients allocated** (`probe_max_items`). Without the ~4.8 GB
  gradient buffer, the probe measures activations alone and picks a batch that runs out of memory
  once training accumulates.
- **CUDA memory allocator.** Setup sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before
  torch is imported, to avoid fragmentation across variable sequence lengths.
- **Flex tokenization.** Targets are SentencePiece IDs offset by 1,152 special tokens. `।` maps to
  `.`, Devanagari digits to Latin digits, and ZWJ/ZWNJ are stripped.
- **Licence.** Fine-tuned Flex weights are a derivative under the Indic Open Model License v1.0.
  Keep them private: `data/` is gitignored.
- **Colab sessions start with an empty runtime.** Only Google Drive persists. Run Setup by hand
  for the `HF_TOKEN` secret and the Drive mount. The token needs write access for anything that
  uploads to the dataset.
- **Moving weights to this machine.** A model folder is too large for any connector, so 04c packs
  the harness files and CPU weights into one `<RUN_NAME>-playground.tar` on Drive, downloaded by
  hand.
