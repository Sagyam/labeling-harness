# Research roadmap: the last experiments

What is left of the ASR work on the Nepanglish corpus before the paper is written. Replanned on
2026-09-22, on 2026-10-20, and on 2026-12-16 for the final scope (D125). What has been measured is
in [findings.md](findings.md), and each model's runs in its score card in
[score-cards/](score-cards/). Retired items are listed at the end.

**Where this stands.** Single-speaker recognition is largely solved for this corpus: the teacher
(blend-075) scores 10.85 folded WER on gold and 7.08 on val. Distillation into other architectures
is finished, with five ASR students and two speech-LLM students at their 100 h points (best:
Omnilingual LLM-ASR 1B, gold 14.62, tied with Whisper). Crosstalk is what remains (17% at 5–15%
overlap and 29% above 15% on the 2026-09-22 gold), and it stays unsolved on purpose (D100, D124).
Gold stays single-stream: everything said, in time order, with overlap spans marked.

## The final scope (owner, 2026-12-16)

Five tasks, numbered by priority: task 1 is the most important, task 5 the least. Nothing else
is added. Each keeps the letter it had before 2026-12-16, so earlier citations still resolve.

| Task | Letter | What | State |
|---|---|---|---|
| 1 | H | Data dosing on Indic Transcribe Flex: hours against voices | done 2026-12-22 (03f, D127): hours pay (+0.29 per doubling on gold), voices undecided (+0.12, interval includes zero) |
| 2 | J | WER at code-switch points and by word rarity | done 2026-12-21: no switch penalty; errors on common words on our speech, rare words on read speech |
| 3 | L | Catastrophic forgetting in Flex | sketched; the owner fixes the design |
| 4 | M | Measuring script confusion | a vague idea; explore first |
| 5 | N (and K) | Model surgery, starting with a cut-down decoder | a vague idea; explore first |

**How a model is trained and evaluated (D105).** Through the numbered notebooks, generated from
`notebooks/src/` by `build_all.py`: `03a`–`03e` train, score, blend and freeze Flex, `03f` doses its data, and `09_Report`
puts every model in one table. Every model is scored by `notebooks/src/evalkit.py`, every choice is
made on val by a rule fixed before the result, and every notebook has a smoke switch. A new
experiment here is a new generated notebook in the same mould.

## Task 1 (H). Data dosing on Indic Transcribe Flex: hours against voices

**Result (2026-12-22, findings.md, *More hours still pay*).** Per doubling on gold: hours with 43
voices held +0.29 [+0.17, +0.43], *pays*; voices with 8.7 h held +0.12 [−0.04, +0.27], *undecided*;
hours with every voice in +0.21 [+0.08, +0.36], *pays*. The corpus advice is to label more hours,
with no case shown for hunting voices instead. The design below is kept as it was fixed before the
runs.

**Why.** The only learning curve (findings.md, *Learning curve: more of the same data does not
help*, 2026-09-13) was one draw at 4.6, 9.3 and 18.3 h with 27 recurring voices. Val was flat and
gold fell about 0.25 per doubling, but part of that was gold episodes joining training, and the
hint that new speakers matter more than new hours (+0.62 [−0.16, +1.39]) had an interval
including zero. Since then train has grown to 51.27 h and 173 linked voices, and gold has been
heard to share no voice with train (findings.md, 2026-10-10), so the confound is gone. The
2026-09-30 corpus analysis projected 0.2–0.6 points on clean gold from the growth; this measures
it.

**Design** (D127; `03f_Flex_Dosing`, `notebooks/src/dosing.py`). Two curves that cross at one shared
point, so the question "more hours or more people?" is answered directly rather than read off one
curve. Every number below is from the 2026-09-30 export, counted before any run:

| Point | Hours | Main voices | Shows | Podcast share | Clean-gold words its labels never hold |
|---|---|---|---|---|---|
| `cross` (two seeds) | 8.71 | 43 | 30 | 48% | 18.0% |
| `hours50` | 17.41 | 43 | 30 | 48% | 14.0% |
| `hours100` | 34.83 | 43 | 30 | 53% | 10.6% |
| `voices50` | 8.71 | 87 | 50 | 40% | 17.8% |
| `voices100` | 8.71 | 173 | 73 | 29% | 17.6% |
| vanilla (03a, already run) | 51.27 | 173 | 73 | 44% | 8.8% |

The held voices are the quarter with the most hours. The draw unit is the clip, given to the voice
that speaks longest in it, and not the whole episode as first planned: only 29 voices are in more than one
recording, so whole episodes cannot add hours and hold voices. Hours are spread evenly over a
point's voices. Voices are the linker's (D87), which undercount distinct people (findings.md,
2026-10-10), so shows are counted beside them.

**Recipe.** 03a's vanilla recipe and micro-batch budget, every point given the full run's optimizer
steps, best epoch by val.

**Reading it.** Folded and raw WER with S/D/I on gold, clean gold (no crosstalk), val and the five
public sets, and the word-rarity block (D123). Only gold is held out by speaker, so the curves are
read on gold. That is a measurement, not a choice of model, so D105's rule (never choose on gold)
is not broken; no point becomes a teacher.

**What the counts predict.** Hours bring vocabulary and voices hardly do (last column). If gain
follows words, as the 2026-09-30 analysis expects, hours pay and voices do not; a gain along the
voices curve would have to come from hearing more people.

**Decision rule, fixed before the runs** (`dosing.verdict`). Per doubling, on gold: at least D109's
0.15 with the interval clear of zero *pays*; an interval wholly under 0.15 is *saturated*; anything
else is *undecided*. If voices pay and hours do not, the corpus advice is to hunt voices, not hours.

**Cost.** Six runs of 03a's length, each followed by the public sets: $21.67 on Modal, smoke runs
and report included.

**Possible follow-up, not decided (2026-12-22).** The owner asked for a figure of WER against doubled
data, reaching lower than 8.7 h. `cross` is already the 25% point of both curves. Nothing below has
run, and the second item would be an addition to the final scope.

1. *Flex, starved.* Hours with the 43 voices held, counted on the 2026-09-30 export:

   | Hours | Clips | Most from one voice | Clean-gold words its labels never hold |
   |---|---|---|---|
   | 4.35 | 1,233 | 6.2 min | 23.0% |
   | 2.18 | 626 | 3.2 min | 28.9% |
   | 1.09 | 318 | 1.7 min | 35.7% |
   | 0.54 | 152 | 0.9 min | 42.6% |

   About $3.27 a run on Modal's A100-40GB and $0.59 for a report: about $20 for the four and a second
   draw of the two smallest. Expect points between base's 13.79 and `cross`'s 11.87, not a collapse,
   unless so little data overfits. Fewer voices at 8.71 h is feasible (22, 11 or 5 voices) but
   confounded: 5 voices are 5 shows.
2. *The Conformer from scratch, starved* (06f stage 1: gold 43.70 on 51.27 h). Beside Flex's curve it
   would show how many labelled hours pretraining is worth. It needs a notebook and a smoke run. It
   does not need an A100: it has 33M parameters and takes 120 s steps (D116). Scaled from the 71 to
   74 GiB it used at about 1,490 s a micro-batch, 120 s needs about 6 GiB, inside a T4's 16. Two things
   are untested there: training precision (`ftkit` autocasts to bf16, which a T4 has no hardware for;
   fp16 with loss scaling, or fp32, would be the change) and speed. Estimated 4 to 10 h a run on a T4,
   from about 40 min of training on the G4 (1,703x realtime, 22 epochs). An L4 (24 GB) has bf16 and
   needs no change to the code.

## Task 2 (J). WER at code-switch points and by word rarity

**Scope (2026-12-16).** Two analyses, both reading stored transcripts, no decoding: the
switch-point block below, and a reading of the word-rarity tables D123 already produces for every
model (`evalkit`'s `rarity` block, backfilled 2026-10-08). The rarity half is analysis, not new
code: per model and set, where in the buckets the errors sit, as S/D/I, plain per-bucket WER
against the labels, never framed as a gap to the teacher. The two meet in the confound control,
switch words within each rarity bucket.

**The question.** Do recognisers err more at a language switch than away from one? It is the
result most specific to code-switching that nothing here has measured yet, and it ties the ASR
work to [sociolinguistics.md](sociolinguistics.md) (a pause comes before 16% of switches into English against 7%
of Nepali-to-Nepali boundaries, in the median voice).

**Definitions** (fixed by the owner, D126).
- A word's language is its script, as CMI reads it (`app/services/analysis.py`): the labels write
  English in Latin and Nepali in Devanagari. A word in both (`queriesहरू`) or in neither (a
  number) is in a third region, `other`, and gives its neighbours nothing to switch from.
- A reference word is *at a switch* if its language differs from the reference word just before
  or just after it; only the next word counts, never one past a number.
- Substitutions and deletions belong to their reference word. An insertion belongs to the gap it
  falls in, and that gap is at a switch if either neighbour is; its language is the inserted
  word's script.

**What is compared.** S/D/I per 100 reference words, at a switch and away from one, for every
model on gold, val and nepali_cs, the only public set with much switching. The two regions sum to
the set's WER: a breakdown never changes a WER (D110).

**Confounds, controlled before reading it.**
- A switch word is often English and rare. Compare English words at a switch with English words
  inside an English run, and Nepali with Nepali, so being English is not read as being at a
  switch. Report it within the word-rarity buckets too (D123).
- Crosstalk: report it on the clean bucket as well.

**Built (2026-12-21).** `error_store.switch_points`, written by `evalkit` beside every breakdown
as `breakdown.switch` and tabled by `09_Report` on gold, val and nepali_cs: each region's WER with
S/D/I, each language against itself, the clean bucket, the rarity split, and the gap (switch minus
away) with an episode-resampled interval. It reads only the error rows, which hold every aligned
pair, matches included, so they are the whole denominator. All 27 report runs gained it on
2026-12-21 (`scripts/backfill_switch_points.py`); the harness copy on the dataset carries it.

**Read (2026-12-21; findings.md, *Code-switch points are not where recognisers fail*).** No
switch penalty on gold or val: not one of 216 within-clip intervals says a switch costs anything,
and on val Nepali words at a switch are easier in every run; nepali_cs's 1–2 point penalty is
mostly its writing conventions. Read the per-language, within-clip gaps (`within`, which
09_Report leads with), never the block's plain overall gap: the switch region holds more English,
and all-Nepali stretches come from other speakers. On near-monolingual public sets
(indicvoices) the English cells rest on a handful of words and are meaningless.

**Rarity read (2026-12-21; findings.md, *Where the errors are by word rarity*).** Every model's
WER rises as words get rarer, and rare-word errors are substitutions; but on gold, val and
nepali_cs words seen fewer than 10 times hold only 23–36% of a model's errors, against 47–79% on
the read-speech public sets. Task 2 is done.

## Task 3 (L). Catastrophic forgetting in Indic Transcribe Flex

**The question.** What did fine-tuning on Nepanglish cost Flex on what it could already do?

**What is already measured.** On the five public Nepali sets the 2026-09-17 fine-tune was about a
point worse than base Flex (folded; findings.md, *Public Nepali benchmarks, the error anatomy, and
weight blending*), and WiSE-FT blending recovered it; the teacher is blend-075 for that reason.
03b scores every Flex run on those sets. That is forgetting *within Nepali*, on read speech.

**What is not.** Flex is a multilingual Indic model, and nothing has scored the fine-tune on the
languages it was never shown here: Hindi and the other Indic languages it supports, and English
spoken on its own. Nor whether forgetting is in the encoder (hearing) or the decoder (writing),
which task 5 could act on.

**Sketch, to be fixed with the owner before any run.**
- Base Flex, the vanilla fine-tune (a = 1) and the teacher (blend-075) on a small held-out test
  set per language Flex claims, from the same public sources as the Nepali sets where they exist
  (FLEURS covers most), each scored with that language's own normalisation, paired against base,
  intervals by speaker or sentence.
- The forgetting curve along the blend axis is already free: a = 0, 0.25, 0.5, 0.75, 1 are
  rebuilt in seconds, so each language gets a curve, not a point.
- Which languages, and how many clips each, decide the cost: one decode of every model per set,
  no training.

## Task 4 (M). Measuring script confusion

**Status: a vague idea that needs exploring before it is designed.** Recorded so the exploration
starts from what the harness already knows.

**The idea.** A model can hear the right word and write it in the wrong script: English written in
Devanagari (`active` → `एक्टिभ`, which the removed Vertex recogniser did; `टिम`/`team`), or Nepali
romanised. Folded WER forgives exactly this (`fold.py` joins the two spellings), and raw WER
charges it as a substitution, so neither says how often it happens.

**Where to start looking.**
- The error rows already carry each side's script (`fold.script`, with `mix` for a word that
  switches inside itself) and both sides romanized: a substitution whose sides differ in script
  but agree once romanized is a candidate script confusion.
- The gap between raw and folded WER is an upper bound, because it also holds every other fold
  (numbers, colloquial forms, spacing). `which_rule` can attribute the gap to the
  transliteration rule alone.
- Open questions: is a confusion a property of a word, a model or a speaker; does it cluster at
  switch points (task 2); does fine-tuning move it (task 3); and what the labels' own
  convention is where they mix both scripts (fold-v3's caveat).

## Task 5 (N, K). Model surgery

**Status: a vague idea that needs exploring before it is designed.** K, the smaller Flex planned on
2026-10-20, is the same idea and is merged here (owner, 2026-12-16); it is the first form of surgery
worked out, not a commitment.

### A cut-down decoder (was K)

From `custom-arch.md` §1 (the file was deleted on 2026-10-20; its text is in git history), the
one idea in it that did not depend on diarization.

**Why.** Flex's time goes to its decoder. On the CPU the encoder takes about 0.015 s per second of
audio, out of an RTF of 0.11 (findings.md, *CPU inference*): each of the ~8 tokens per second of
speech re-reads all 24 decoder layers. Every student was a different architecture with its own
tokenizer, so none could learn from the teacher's per-token probabilities (soft distillation was
skipped for that reason), and model size was never swept. A Flex with a smaller decoder does both: it shares
the teacher's tokenizer by construction, and the number of decoder layers is the size axis.
[Distil-Whisper](https://arxiv.org/abs/2311.00430) did this to Whisper (two decoder layers kept)
and ran about 6x faster within about a point of WER.

**How.**
- Keep the teacher's 32-layer encoder as it is; give the student a decoder of 2 or 4 layers,
  initialised from teacher layers spread across the 24 (Distil-Whisper kept the first and last).
- Train on the teacher's 79.5 h of filtered labels plus the human labels, the human labels
  taking half of each epoch's draws as the students did (D106).
- The loss: cross-entropy on the labels plus KL to the teacher's per-token distribution. The
  KL needs the teacher's logits, either decoded again on the fly or stored per clip; a teacher
  forward pass is cheap beside the student's, so on the fly is the default. Run the pair with
  and without the KL term, since that is the comparison the students could not make.
- Encoder frozen first; unfreeze only if the frozen run falls short.
- Built from the Flex notebooks' existing training pieces (teacher-forced cross-entropy, target
  encoding, SpecAugment), as a generated notebook with a smoke switch (D105).

**Reported.** Each decoder size against the teacher: gold and val, folded and raw, S/D/I, per clip
class, the five public sets, the word-rarity block (D123). The success bar is the students' old one: gold and val within the
teacher's episode-bootstrap CI, per clip class. Beside it the cost term: ms per token and RTF on the GPU and on the CPU playground (int8, the owner's 7700X),
and model size. The result is a curve of decoder layers against WER and speed, not a winner; a
student that clears that bar at a fraction of the decode time is the one worth importing.

### Other cuts to explore

- **Blend or transplant by part.** WiSE-FT blended every tensor with one `a`; blending the encoder
  and decoder at different ratios, or grafting the fine-tuned encoder onto base's decoder, would
  say which half carries the Nepanglish gain and which the forgetting (task 3).

Whatever it becomes is scored like every Flex run: gold and val, folded and raw, S/D/I, the public
sets and the rarity block, with the cost term (RTF on GPU and CPU, model size).

## E. How any of this is measured

- **Single-stream WER only.** Per-speaker metrics (cpWER, tcpWER, ORC-WER) need references that
  say which words each speaker said. Real gold has none (D100), and the models that would have
  needed them are retired (D124).
- **Buckets.** Every number by crosstalk bucket, with the clean bucket as the no-harm check.
- **Pairing.** Paired against a baseline and resampled by episode (`sweep.paired_bootstrap`).
- **A selection split that holds crosstalk.** Val has 4 clips over 15% overlap, so a winner chosen
  on val is chosen on clean speech.
- **A cost term** (latency, GPU, CPU inference, paid calls) in every decision rule. A small gain
  does not buy a large cost.
- **Error mining, not yet built** (D110):
  - *Near miss or different word*, for a substitution: did the model hear something close
    (`cache`/`cage`) or unrelated? The rows carry `similarity` and both sides romanized, but the
    threshold must be calibrated on pairs the owner judges by ear, and similarity alone mostly
    finds grammar (findings.md, 2026-10-01).
  - *Notes while reading*: marking a pair as convention or real error from the page needs its
    own storage, and a decision on what a mark may change.
  - *S/D/I by language* (Nepali, English, numbers) as a reported block; the rows carry script,
    so it is a query.
  - *Reference audit*: public-set clips where the models agree with each other and not with the
    reference, top of the list heard. FLEURS, OpenSLR 54 and Common Voice references are the
    prompt the speaker read, not what was said.
  - `09_Report` prints the crosstalk and number blocks only; the confusion table and the
    attribution card are on the Models page.

## Retired items

Each keeps a line here so code comments and older documents that cite it still resolve. The full
text of every retired section is in git history.

**Retired 2026-12-16 (D125).**

- **B — distilling Flex into other architectures.** Done: Whisper-turbo (06a), IndicConformer
  (06c), Parakeet (06d), Omnilingual CTC 1B (06e), a Conformer from scratch (06f), Gemma 4 E2B
  (07a) and Omnilingual LLM-ASR 1B (07b) ran their 100 h points; no more students will be
  trained, and 06b (Qwen3-ASR) never ran. The recipe, the teacher's labels and the filter
  (steps 0–5) are recorded in the score cards and in findings.md. **Step 6**, the council rerun
  with every student, and **its word-level, ROVER-style vote** are cancelled.
- **C — the augmentation pipeline.** Built (`notebooks/src/augment.py`, `03c_Flex_Augment`) and
  run, and nothing it did improved WER: 03c's seven stages on Flex (speed, reverb, codec, gain,
  channel, crosstalk, noise) all failed D109's bar, speed closest at −0.07 on val, noise tying
  vanilla (score-cards/flex-score-card.md, *Augmentation on Flex: seven stages, nothing kept, and
  why*); synthetic crosstalk up to p = 0.5 moved no crosstalk bucket (findings.md, *Synthetic
  crosstalk does not move real crosstalk*, D95, D96). Flex is already robust to acoustic
  conditions, and what remains on gold is vocabulary. That negative result is the paper's
  material. The code stays; `label="everything"` and the clip-donor mixer were used by 03c.
  LLM-written conversations spoken by TTS (its item 4) were never built.
- **G1 — shallow fusion with a text-only language model.** Closed 2026-10-06 (D120): an LLM judge
  was a dead end (findings.md, *An LLM judge is a dead end*).
- **G2 — the low-risk fold rules** (maths symbols, number-word spellings, English number words in
  Devanagari, fractions). Never built; fold-v4 is the last fold.
- **I — the commercial recognisers on the public sets.** Never run; the paper makes no claim that
  Flex matches or beats them, which only the public sets could support (their gold reference is
  their own fusion, D74).
- **K — a smaller Flex.** Merged into task 5.
- **A — per-speaker labelling as a multitrack editor.** Stopped 2026-09-24 (D100): the owner ruled
  the diarizer's per-word attribution unusable (findings.md, *Diarization cannot say who said a
  word*). Built 2026-09-23 (D98, D99); its code stays, and nothing uses it.

**Retired 2026-10-20 (D124).** The owner closed overlapped speech and the diarizer for this
project. Code comments and other documents still cite these sections:

- **D — models for overlapped speech.** D1 DiCoW v3.3 and SE-DiCoW conditioned on diarization,
  D2 SOT-DiCoW, D3 target-voice extraction in front of Flex (the old item 2), D4 the multitalker
  Parakeet method transplanted into Flex's encoder, D5 commercial recognisers that diarize as
  zero-shot cpWER baselines. On hold since D100; all conditioned on diarization. Their design
  notes were in `docs/custom-arch.md`, deleted on 2026-10-20; the text is in git history.
- **F — fiddling with the diarizer.** The over-cluster-then-merge test and the exclusive-track
  check on episode 205 were never run. Its "who is who" half was answered corpus-wide on
  2026-09-28 (findings.md, *Same voice or not*); the parked idea of voice identity from similarity
  plus a short listening pass was not built. Turn boundaries and crosstalk (the *when* problem)
  stay closed by D100.
- **C1 — two-voice mixes from whole verified clips** as the bench where D would be developed;
  the mixer (`donor="clip"`, `label="everything"`) was built and used by 03c.
- **C2 — realistic conversation timing** (FastMSS, boosted overlap). Never built.

The roadmap before 2026-09-22 numbered its items 1–6. Code comments cite them by number.

- **Item 1 — clip classes.** In the standard pipeline since 2026-09-15 (D87). Open when retired:
  listen to the band-limited podcast clips, which score better within their episodes; check the
  voice links by ear.
- **Item 2 — target-voice extraction.** Now D3; the separation pilot never reached it.
- **Item 3 — synthetic augmentation for noise and crosstalk.** Crosstalk swept 2026-09-22 with no
  effect (D95, D96; findings.md). Noise and realistic mixing are now C.
- **Item 4 — newer architectures.** Now B and D.
- **Item 5 — held-out voices and microphones for gold.** Done 2026-09-16.
- **Item 6 — spelling convention.** Folded 2026-09-17 (D89, fold-v3). Open when retired: a
  listening check by native speakers; the references still mix both forms.

The first version of A (2026-09-22) had three parts, which findings.md cites:

- **A1 — separation pilot; A2 — separated tracks as child clips.** A dead end: MossFormer2,
  TF-GridNet and TF-Locoformer gave either bleed from the other voice or broken words, on every
  heavy-crosstalk clip (findings.md, 2026-09-22 and 2026-09-23). A2 was never built. Separating
  voices in a real recording is worth pursuing as research after the ASR paper is published; for
  now it only adds complexity.
- **A3 — attribute words instead of separating audio.** Replaced by the multitrack editor, which
  is the same idea made concrete. Its second path, synthetic overlap as a test bench, moved to C1.
