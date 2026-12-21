# Architecture

## System boundary

![Ingest pipeline: an upload or a YouTube URL is normalized, cut into clips, transcribed by three blind recognisers, fused into the seed, analysed, and imported with its queue; the diarizer runs on Modal alongside, and every paid call is logged and checkpointed](diagrams/ingest-pipeline.svg)

The harness provides an end-to-end web workflow: the annotator selects a podcast file directly in
the browser or pastes a YouTube URL, watches real-time progress and logs as it normalizes, segments,
and queries Cloud ASR, and immediately begins annotation in the Review UI without touching the CLI
or fragile Colab notebooks.

## Module map

```text
backend/app/
  config.py        YAML + env configuration, frozen pydantic models
  main.py          FastAPI application factory
  api/             HTTP routers (health, ingest, queue, tasks, segments, translit, episodes)
  db/              engine, session scope, declarative base
  models/          SQLAlchemy ORM models -- one module per concept group
  schemas/         JSON Schema for the manifest (episode.schema.json, segment.schema.json)
  services/        ingest pipeline (audio, silero_vad, analysis, youtube), importer, peaks,
                   scoring, queue builder, labeling, corpus, export, reporting,
                   model_eval / model_import / model_browse (fine-tuned models, D83),
                   error_mining / error_store / error_backfill / benchmark_overlap
                   (every aligned word pair of an evaluation, D110), attribution
                   (points of WER per recording condition, D111)
  storage/         ObjectStorage interface + local filesystem and MinIO implementations
  translit/        Latin -> Devanagari providers and the cache
  llm/             base (retry, dry-run, request log), openrouter, elevenlabs, and the
                   transcription dispatcher every ASR call in the pipeline goes through;
                   local_asr, the playground sidecar's client (D85)
  utils/           logging, hashing, time
scripts/           thin CLI wrappers over services
playground/        the CPU sidecar that runs a fine-tuned model for the Models page (D85)
config/            settings.yaml, llm_routes.yaml
```

Import and queue building are pure functions over a batch with no global state, so moving them
behind a job queue later is a wiring change, not a rewrite.

## Import handoff: the manifest

Ingest's last stage writes this directory in the job's work dir and imports it. It is an internal
handoff, not a way in: nothing produced outside the harness is imported (D86).

```text
<job work dir>/
  episode.json          object described by app/schemas/episode.schema.json
  segments.jsonl        one object per line, app/schemas/segment.schema.json
  clips/<segment_id>.flac    16 kHz mono FLAC, rejected otherwise
  peaks/<segment_id>.json    optional; generated at import when absent
```

Both files are validated against JSON Schema before a single row is written. Import is idempotent,
keyed on `segment_id` for segments and `(segment_id, system_id)` for hypotheses. A changed clip
checksum is an error.

## Data model

Postgres is the source of truth. All timestamps are `timestamptz` in UTC.

### Provenance and content

| Table | Purpose |
|---|---|
| `import_runs` | One row per import invocation, with counts and status |
| `episodes` | Episode metadata plus the **frozen** train/val/test split |
| `segments` | Time span, clip and peaks object keys, `pipeline_status`, VAD speech spans, overlapped-speech spans (D77), acoustic measurements (D87) |
| `asr_systems` | One row per upstream ASR system |
| `asr_hypotheses` | Immutable imported transcripts, one per (segment, system) |
| `hypothesis_words` | Optional word-level timings, languages and scripts; times are **clip-relative** (D26) |
| `segment_scores` | Imported agreement scores and rule flags, one row per segment |
| `diarization_runs` | One imported diarization of one episode: model, checksum, speakers by talk time (D78), per-speaker embeddings, and each speaker's anonymous voice linked across episodes (D87) |
| `speaker_turns` | A run's episode-relative turns; turns of different speakers may overlap |

### Fine-tuned models (D83)

| Table | Purpose |
|---|---|
| `asr_models` | One fine-tuned model per `data/models/asr/<slug>/` folder; the notebook's `model_card.json` kept whole |
| `model_eval_runs` | One import of a model's `gold.jsonl` or `val.jsonl`: decoder, `fold_version`, metrics (WER + episode CI, raw WER, CER, loops, by genre, by every clip class with within-episode rate ratios, skipped clips); sha256-keyed |
| `model_eval_clips` | Per clip: the model's text, a snapshot of the reference it was scored against, folded/raw/char counts, loop flag, overlap share at import, and its classes as of import or the last reclassification (D87) |

The model's text never enters `asr_hypotheses`, so it cannot reach disagreement, the queue or an
export. The harness never runs a model to score it: the notebook transcribes on a GPU and the page
scores the text with `fold.py`, exactly as the notebook does.

![Error mining: reference and model text pass through the folding rulebook, every aligned pair is classified into a Parquet row, and DuckDB answers every breakdown](diagrams/error-mining.svg)

**Error mining (D110).** No table: every aligned word pair of a run on a
set is a row in `data/models/asr/<slug>/errors/<set>.parquet`, written by `error_mining.write`
(from a notebook's `evalkit`, an upload, or `scripts/mine_errors.py` over the imported runs) and
read by `error_store` through DuckDB, one in-memory connection per request. A row carries the
clip, its group (the unit an interval resamples), the pair as written, its kind (`match`, `fold`,
`merge`, `sub`, `del`, `ins`), how a non-identical match was forgiven and by which rule of the
rulebook (`fold_rule`, D112), the tier-4 tag of an error (`variant`), each side's script,
whether a number is involved, the substitution's similarity, both sides romanized, and the
clip's crosstalk and SNR buckets. The public sets' crosstalk and acoustics are measured once
(`scripts/measure_benchmark_overlap.py`) and kept in the model repo's `benchmarks/overlap/` and
`benchmarks/acoustics/`; gold and val take theirs from the segment. Each breakdown carries the
attribution card (D111): the points of WER crosstalk and each SNR bucket cost, within episode, and the
rest split by kind of error.

Identical matches and forgiven pairs are rows too: matches are every bucket's denominator, and a
forgiveness can only be audited if it is kept. A pair is classified in three steps, each one
question: its kind (S, D, I, or forgiven, and by which rule), each side's script, and whether a
number is involved (`fold.is_number`: a token led by digits, or a number word followed only by a
counter, the ordinal ending or a case ending; no finer split into dates or times, which would
only add rules to maintain). A breakdown tags errors and never forgives them: folded WER is
whatever `fold.py` says. Every block is reported beside the WER with its S/D/I split, and against
a base model on the clips both scored, the set's own unit resampled:

- **Crosstalk buckets** (`clip_classes.overlap_bucket`: none, 0-5%, 5-15%, >15%), measured on
  every clip whatever a dataset claims about itself; per bucket clips, share of words and of
  errors, and WER.
- **Numbers.** Number formats are classified, never normalised beyond plain whole numbers (D84):
  `छत्तीस` for `06:30` is misheard, not differently written. Number errors with their share, and
  the WER over every pair that involves no number, as an extra column, never a replacement.
- **The confusion table** (`error_store.confusion`): which reference word was written as which,
  deletions and insertions, each with its share of its kind, optionally both ways or sorted by
  growth against base. Short words top it without dominating the errors, so a row is read beside
  its share.
- **The attribution card** (D111).
- **Word rarity** (`error_store.rarity`, D123): the set's WER within each bucket of how often a
  word occurs in what the students train on -- the human train labels plus the teacher's
  filtered pseudo-labels, counted by spelling key (`error_mining.word_counts`) into the dataset's
  `harness/word_counts.json`, which 05_Teacher writes with its labels. Buckets never, 1-9, 10-49,
  50-99, 100+; a substitution and a deletion are the reference word's, an insertion the inserted
  word's. Each bucket's WER with S/D/I is per 100 of its own reference words.
- **Code-switch points** (`error_store.switch_points`, D126): the set's WER at a switch (a
  reference word whose next word is in the other script), away from one, and on numbers and
  two-script words, which sum to the set's WER; each language against itself, the clean bucket,
  the rarity split, and the gap (switch minus away) with an interval from resampling the set's
  unit, both plain and within the clips that hold both regions (`within`, the one 09_Report
  leads with, since it holds the speaker). Written as `breakdown.switch`.

`09_Report` prints the first two per run and set, each run's WER by word rarity as one table
(a row per bucket, a column per set), and the switch-point gaps on gold, val and nepali_cs; the
Models page shows the first four. Runs scored before D123 gained their rarity block from their
error files (`scripts/backfill_rarity.py`), and every report run gains its switch-point block the
same way (`scripts/backfill_switch_points.py`).

The page's playground (D85) is the one place a model runs. A recording made on the page goes
through `POST /models/{slug}/transcribe`. The backend normalises it as ingest normalises an
episode, then sends it to the `playground` compose service: CPU PyTorch reading the model's
`cpu/` or `best/` weights. The route is `playground_transcribe`, and each attempt writes an
`llm_requests` row. Nothing else is stored. The service starts with `docker compose up -d` and loads a model only
on the first recording (D92).

### Annotation

| Table | Purpose |
|---|---|
| `annotation_tasks` | Queue rows with `priority_score`, `reason_jsonb`, `seed_hypothesis_id` |
| `label_versions` | Named label sets carrying a `policy_version` |
| `segment_labels` | Append-only human decisions; latest row per (segment, label_version) is current. A per-speaker label (`speakers-v1`, D98) also names its `diarization_run_id` |
| `label_words` | A per-speaker label's words: text, clip-relative span, the run's speaker label, the speaker the diarization proposed, the speaker a voiceprint suggested (D99), and `source` (`label`, `recogniser`, `typed`, `copy`) |
| `voice_confirmations` | The owner's verdicts on a voice's stretch alone in a clip (`confirmed`, `rejected`, `cleared`; newest per voice and clip current), with the stretch and, when confirmed, its voiceprint embedding (D99) |
| `voice_attributes` | A voice's gender and age bracket set by ear (D104); append-only, newest per voice current, both null clears. Outranks the declared rows' rules, field by field |
| `annotation_events` | Timing and action per interaction, for throughput measurement |
| `audit_logs` | Every write, with old and new values |
| `translit_cache` | Latin token -> ranked Devanagari candidates |
| `llm_requests` | Provider request log; every ASR attempt during ingestion is recorded here, whichever vendor served it |

### Status discipline

![Decision path: a task goes pending, in_progress, done or skipped; a decision says verified or screened, three cases are refused with 409, and the rest write a label, an event and an audit row in one transaction](diagrams/annotation-lifecycle.svg)

Exactly three status fields, each with one owner:

- `segments.pipeline_status` — `imported | queued | labeled | excluded`
- `annotation_tasks.status` — `pending | in_progress | done | skipped`
- `segment_labels.disposition` — `accepted_unchanged | edited | unusable_audio | uncertain`

No fourth status, and no boolean that duplicates one. `segment_labels` rows are append-only.

### Two pots

![Pots and splits: a clip's pot is chosen by hand, an episode's split by hash; a gold clip exports as test whatever its episode drew](diagrams/pots-and-splits.svg)

`segments.pot` is `gold` or `train` (D71). The owner puts individual clips in gold by hand —
`POST /segments/{id}/pot`, from the triage star, `g`, or the editor button — and can take them back
out; `set_segment_pot` (`app/services/pots.py`) is the only writer, refuses to move a clip with a
screened label into gold, and writes an `audit_logs` row per move. A gold clip exports as the
`test` split whatever its episode is (`effective_split`).

`episodes.split` is `train`, `val` or `unassigned`, drawn at import from a BLAKE2b hash of the
episode id against `dataset.val_fraction`, and subdivides only the clips that are not gold.

Per-clip selection puts clips of one episode on both sides of the train/test line. `pot_status`
counts the gold episodes that also feed train and the gold clips they hold, and every export row
carries `episode_spans_pots`, so a gold result can be reported with and without them.

### Verification tier

`segment_labels.verification_tier` is `verified` (clip played, transcript read) or `screened`
(accepted on cross-ASR disagreement without listening). It defaults to `verified` at every layer, so
a caller that omits it cannot weaken the corpus's claim about itself. Screening a gold segment is
refused with 409 at `record_decision`, and the `gold` export refuses to write if a screened row
reaches it anyway. Every export row carries the tier and each manifest reports the mix per split.

## Priority formula

![Priority score: three terms ask whether the fused seed is supported, three how hard the clip is; any hazard gate adds 1, so a gated clip sorts above every ungated one and cannot be screened](diagrams/priority-scoring.svg)

```text
priority_score =
    0.30 * unsupported_rate    (fused words no recogniser heard, by sound)
  + 0.20 * dropped_rate        (words two recognisers heard that the fused text lacks)
  + 0.20 * asr_disagreement    (script-folded disagreement among the recognisers themselves)
  + 0.15 * acoustic_gap        (the fused text against the aligner's own reading of the clip)
  + 0.10 * low_confidence      (Scribe's avg_logprob)
  + 0.05 * rule_flag_score

priority = priority_score + 1  when any hazard gate fired
```

Every component is in 0–1 and the weights sum to 1 (validated at load, `queue.weights`), so the
score is in 0–1 and a gated clip's priority is in 1–2: it sorts above every ungated clip, and
screening it is refused with 409. The weights are provisional (D74).

The seed is the fused transcript, which was built to agree with the recognisers, so the question
is not "how far is the seed from them" -- that is near zero by construction -- but "where does
it say something the evidence does not support, or omit something it does", plus "how hard is
this audio". `app/services/hazards.py` answers both, comparing everything through the
script-folding normalizer (`app/services/fold.py`), so a respelling like `टिम`/`team` is never
counted as a disagreement.

- `unsupported_rate` — share of fused words that no recogniser has at that position, even as a
  near-miss spelling (romanized similarity ≥ 0.6).
- `dropped_rate` — the longest run of words two recognisers both have and the fused text lacks,
  against the recognisers' median length.
- `asr_disagreement` — mean pairwise folded word error among the recognisers. Still an independent
  measurement: no recogniser sees another's output.
- `acoustic_gap` — from the aligner's `AcousticFit`: the mean, over speech frames, of how much less
  likely the fused text makes each frame than the model's own best reading, scaled by
  `acoustic_gap_full_scale`. On hard audio both are low and the gap stays small, which is what the
  plain forced-path posterior could not tell apart from hallucination. Uncalibrated: it ranks and
  gates nothing. Unmeasured (no aligner) is recorded under `unmeasured`, not scored as a fit.
- `low_confidence` — `clamp(avg_logprob / logprob_floor, 0, 1)` over Scribe, the only recogniser
  reporting one. It describes Scribe's text, not the fused text shown; it is a difficulty prior.
- `rule_flag_score` — fraction of rule flags raised for the segment (see below).

### Hazard gates

Any gate makes a clip unscreenable and lifts it above every clip without one. They are about the
*shape* of a failure, because a three-word invention in a forty-word clip barely moves a rate:

| Gate | Fires when |
|---|---|
| `invention` | ≥ `invention_run` (3) consecutive fused words no recogniser heard |
| `dropped` | ≥ `dropped_run` (3) consecutive words that two recognisers share and fusion lacks |
| `seam_bleed` | unheard fused words that the neighbouring clip's recognisers did hear |
| `length_outlier` | fused length outside 1/1.6–1.6× the recognisers' median, and ≥ 8 characters off |
| `emptied` / `speech_over_silence` | empty over heard speech / text where nothing was heard |
| `unaligned` | the aligner cannot fit the fused text into the clip |
| `fuser_uncertain` | the fuser coded the clip `u` |
| `unfused` | no fused text; the seed fell back to a recogniser |

The words behind each gate travel in `reason_jsonb.hazard_details` and show in the triage tooltip.
(D67's superseded score is gone — see D82.)

### Rule flags (computed at import)

`empty_transcript`, `repeated_ngram` (hallucination pattern), `high_no_speech_prob`,
`too_short` (< 1 s), `too_long` (> 30 s), `implausible_speaking_rate`, `script_conflict`,
`missed_speech`.

These eight are the whole vocabulary and the denominator of `rule_flag_score`, so a flag name from
outside the list is stored on the segment but contributes nothing to the score.

`missed_speech` fires when more than 25% of a clip's VAD-detected speech has no word from *any*
system over it (D55). It is the one flag that does not read a transcript: `segments.vad_spans_jsonb`
is the only timing in the schema that a transcriber did not produce, so it is what separates "no
system wrote anything here" from "there was nothing to write". It cannot fire on a segment with no
stored spans, or on one where no system reported word timings.

`speaker_overlap` is outside that vocabulary on purpose (`INFO_FLAGS`, D77). It fires when a
clip's `segments.overlap_spans_jsonb` adds up to `queue.overlap_flag_min_seconds` (0.5 s) of two or
more people talking at once, and it is a heads-up for the annotator only: it is shown as a chip and
exported, but `rule_flag_score` never counts it, so it moves no clip in the queue, gates nothing
and excludes nothing. Crosstalk explains a large share of the podcast errors, and ranking or
dropping on it would bias the corpus toward single speakers.

The importer
computes them itself, over every hypothesis of the segment, and unions the result with whatever
`flags` the manifest carried: `flags_jsonb = sorted(received | computed)`. That is the one place
the harness does not simply store what it receives.

### Seed hypothesis selection

Every clip, gold included, is seeded with its fused transcript (D74); when a re-fusion has added
a newer fusion system, the newest wins. A clip the fuser did not answer falls back to the
recogniser with the highest `avg_logprob` and is gated `unfused`. Gold's old per-system seed
rotation is gone: the owner chose the faster seed over a benchmark independent of the fuser, and
D74 records what that costs.

Segments with zero hypotheses go to the `error` queue, never to `review`. An audit queue takes a
seeded random sample (default 5%) of the low-priority half of the *ungated* clips, so quality on
the easy majority stays measurable.

The `speakers` queue is never built by the queue builder. `scripts/queue_speakers.py` opens a task
there for labelled clips of a pot with two or more diarized speakers (or one, with
`--min-voices 1`), optionally within a crosstalk band, most crosstalk first (D98). `--reopen`
puts a clip saved by mistake back, starting from its saved lanes.
Its tasks open in the multitrack editor, and their decisions go to the `speakers-v1` label
version without touching the clip's pot, pipeline status or single-stream label.
The queue was closed on 2026-09-24 (D100): its open tasks were skipped. The editor's code is kept, though roadmap F, which it was kept for, is retired (D124).

A labelled clip can be sent back to triage for a second listen (D114): `scripts/reopen_labels.py`
takes a JSON list of clips, each with a priority and what to listen for. It opens a `review` task
carrying the `relabel` hazard, seeded with the hypothesis the current label was made from. The
editor starts from the current label, and `record_decision` refuses to accept the seed over an
edited label, so a reopened correction cannot be undone by a stray accept.

## Ingestion and Cloud ASR

Ingestion runs inside the app, not in an upstream notebook: the annotator uploads an episode in the
browser -- or pastes a YouTube URL and lets the server fetch it (below) -- and watches it become a
queue. `POST /ingest` starts a background job and returns a job id; the six stages are:

1. **Normalize** — FFmpeg two-pass `loudnorm` to 16 kHz mono FLAC with linear normalization,
   avoiding dynamic AGC gain pumping between words. The downsample runs through libsoxr, whose
   stopband is steep enough that content above 8 kHz is discarded rather than folded back into the
   clip as alias (D39). The normalised episode also goes to the remote GPU diarizer here, which
   works while the next stages do (D79, "Speaker turns" below).
2. **Segment** — Silero VAD (ONNX, CPU) cuts on speech turns padded by 150 ms, bounded to 2.0 s–20.0 s,
   snapping long-turn subdivisions to low-energy pauses with a 15 ms raised-cosine edge fade so
   slices do not click. The same pass measures **overlapped speech** over the whole episode with
   pyannote's segmentation-3.0 in ONNX (`app/services/overlap.py`, ~25 s of CPU per hour of
   audio, D77) and gives each clip its clip-relative share. The model is fetched on first use,
   pinned and digest-checked; without it, or if it fails, the clips are simply left unmeasured.
   Episodes imported before it existed are measured by `scripts/backfill_overlap.py` from their
   retained audio. Each clip's **acoustics** are measured here too (`app/services/acoustics.py`,
   D87):
   - its **bandwidth**: the highest frequency at which its speech spectrum is within 40 dB of
     the voice-band peak, over its VAD speech only;
   - its **SNR** and **C50** (reverberation): the mean over its speech frames of pyannote's
     Brouhaha, run as ONNX over the whole episode (`app/services/brouhaha.py`, ~25 s of CPU per
     hour).

   Brouhaha is gated, so its graph is built once by `scripts/export_brouhaha_onnx.py` into
   `data/models/`, never fetched; without it the clips get bandwidth alone. The result is a
   versioned object in `segments.acoustics_jsonb`. A failure leaves the clips unmeasured, and
   `scripts/backfill_acoustics.py` measures older clips, clips measured under an older version,
   and bandwidth-only clips once the model is present, from the retained episode audio.
3. **Transcribe** — every route named `asr*` in `config/llm_routes.yaml` transcribes every clip,
   producing one ASR system per route, in the order the routes are written. Transcribers for a
   segment run concurrently via a worker pool with a shared `httpx.Client` for HTTP connection
   pooling, while up to `max_segment_concurrency` segments are processed in parallel. Each attempt is
   logged to `llm_requests`, whichever provider served it. `app/llm/transcription.py` dispatches
   on the route's `provider` and `api`; see the table below.
4. **Fuse** — a reasoning model reads every recogniser's text for ~30 minutes of consecutive
   clips at a time and writes one verbatim transcript per clip (D72, `app/llm/fusion.py`,
   `app/services/fusion_stage.py`). It never hears the audio; the CTC aligner places the fused text
   back on each clip for its word spans. The result is one more hypothesis per clip, under an
   `asr_systems.kind = fusion` system -- the seed, and never a disagreement signal. Skipped on a
   dry run; a clip the fuser did not answer keeps its recognisers and falls back to one of them.
5. **Analyse** — Devanagari/Latin ratio, code-mixing index, cross-system word disagreement, script
   conflict and the rule flags below. Disagreement is the mean over every *pair* of recognisers,
   never the fused text; code-mixing is measured on the fused text where there is one, because it
   is the only transcript that follows the script policy.
6. **Import and build** — segments, hypotheses, scores, the diarizer's speaker turns and queue
   tasks are written in one pass, so "Start Annotating" works the moment the job finishes.

### Fusion windows

A window is about `fusion.window_target_words` (7000 words sent across recognisers, ~13 minutes of speech),
and windows are balanced: an episode is cut into balanced word shares rather than full ones and a remainder,
because thinking cost and output token load scale with the volume of text the model reconciles.
Budgeting by words sent avoids token limit exhaustion (`MAX_TOKENS`) in word-dense episodes where
audio duration would pack too many words into a single request. Around its targets a window carries
`lookahead_seconds` of the following clips' raw hypotheses and `carryover_seconds` of the fuser's
own output for the clips before. Recognisers are shown as anonymous `A`/`B`/`C`, in route order.

The contract is one JSON object per target id. A missing, duplicate or invented id, or unparseable
output, earns one retry; a truncated answer (`finishReason` other than `STOP`) is halved at once;
halving stops at `max_depth`, and what still fails is left unfused rather than guessed. A 429 is
waited out in minutes. Each request is an `llm_requests` row; the fused hypothesis's
`metadata_jsonb.fusion` carries its window, the model's code (`k`/`s`/`m`/`c`/`u`), the prompt
version and the model version.

The route bounds thinking (`thinking_budget: 24576`) because thoughts and answer share
`max_tokens`: budgeting windows by ~7000 words sent keeps the thought + answer token footprint safely
within `max_tokens: 65536`.

### Configured transcribers

| Route | Provider | API shape | Returns | Steered by |
|---|---|---|---|---|
| `asr_scribe_v2` | ElevenLabs (direct) | `/v1/speech-to-text` | text, word spans, per-word logprob, speaker per word | `language_code: ne` — nothing else (D48) |
| `asr_mai_transcribe_2` | OpenRouter | `/audio/transcriptions` | text, word spans | `language: ne` — nothing else (D48) |
| `asr_gemini_flash` | Vertex AI (direct) | `POST …/gemini-3.8-flash:generateContent` | text only | the full policy prompt as `systemInstruction`, `language: ne` |

The fused hypothesis is what stage 5 measures the Devanagari/Latin ratio and the code-mixing
index on; the first route stands in for a clip the fuser did not answer. Rule flags are computed
at import over *all* hypotheses, fused included.

Scribe is first because it is the only configured transcriber reporting per-word log probabilities —
so it remains the source of the `low_confidence` term. Reordering the routes moves the CMI
measurement to a different model, and it also moves `low_confidence`, because a hypothesis with
no `avg_logprob` never wins the train/val "highest confidence" comparison.

Only `asr_gemini_flash` is actually steerable. It is the one route whose model reads the clip as a
chat model and takes the policy as a `systemInstruction`; the other two are dedicated recognisers,
and neither can be told anything in prose (D48).

Ingestion routes each clip across all three systems, producing a three-way disagreement signal for
queue prioritisation. Each hears only the audio -- no recogniser is ever shown another's
transcript, which is what keeps their disagreement an independent measurement rather than a
correlated one. The fuser is the only thing that reads all three, and it is not a recogniser.
Three systems is three paid calls per clip, plus one fusion request per ~30 minutes; the count is
the routing table's. It was four until D51 removed the composite, and Scribe cost a fifth call
per clip for script restoration until D73.

The three do not return the same thing. Scribe reports word spans, per-word log probabilities and
a speaker label per word (D49); MAI reports text and word spans; Gemini 3.8 Flash reports text
alone, and its word spans are measured afterwards by the local CTC forced aligner (D31, D32).
Flash is the one general-purpose model in the set -- it obeys the policy prompt, and it may
equally editorialise or hallucinate over silence, which is the price of that opinion.

No route diarizes (D52). `hypothesis_words.speaker` is null for everything ingested since, and
the column is retained for a future full-episode diarization stage rather than for any ASR route
to fill. Labels collected before D52 are clip-local -- `spk_1` in one hypothesis is not `spk_1` in
another, and neither is a `segments.speaker_id` from an upstream manifest -- so nothing should
join on them. The measurement behind the reversal is in D51 and D52: on a two-speaker episode, 51
of 68 clips were single-speaker for both diarizing systems, because the pipeline segments before
it transcribes.

### Fetching the audio instead of uploading it

A job may name a YouTube URL rather than carry a file. The download occupies the **same slot an
upload does** -- it is how the source file arrives, not a seventh stage -- so it reports under a
`downloading` stage that precedes stage 1 and leaves the six stages untouched.
`app/services/youtube.py` shells out to `yt-dlp`, and two rules shape it:

- **Nothing the annotator typed reaches the subprocess.** A URL is parsed down to its
  eleven-character video id and a canonical `https://www.youtube.com/watch?v=<id>` is rebuilt from
  that id alone. So the harness cannot be turned into a fetcher for arbitrary hosts, a URL
  beginning with `-` cannot become a yt-dlp flag, and a link copied from inside a playlist ingests
  the one video rather than the list.
- **The video is inspected before any bytes move.** `POST /ingest/youtube` looks the video up
  first, so a private, live or over-long video is a 422 on that request instead of a job that
  fails a minute later. `ingest.youtube.max_duration_seconds` (4 h by default) is a spend guard,
  not a technical limit: every `asr*` route transcribes every clip, so cost is linear in the
  duration transcribed. A clipped video is judged by its clip (below).

**Clipping (D103).** Either form may send `clip_minutes`, opt-in: stage 1 then keeps only the
recording's first that many minutes, FFmpeg reading no further, and the episode is imported as
that part with `metadata_jsonb.clip = {max_seconds, source_duration_seconds}`. A source no longer
than the clip is kept whole and unmarked. The form prefills the length from `ingest.clip` in
`settings.yaml` by genre, served by `GET /episodes/vocabulary`. The whole file is still
downloaded: yt-dlp's partial download ran at about 1.9x realtime.

`POST /ingest/youtube/probe` runs the same lookup on its own, downloading nothing and creating no
job, so the browser can prefill the title and slug and show what it is about to ingest. It
reports an over-long video with `max_duration_seconds` instead of refusing it, since a clip can
bring it under the limit. The
downloaded file keeps whichever container YouTube served -- stage 1 re-encodes it anyway, so
nothing transcodes twice -- and the canonical URL is stored as the episode's `source_uri`.

`GET /ingest/{id}` reports stage, progress and error state; `GET /ingest/{id}/events` streams the
same log lines the backend writes, over SSE, into a terminal panel in the browser. Each segment's
`llm_requests` rows are committed as it finishes, rather than in one transaction around the stage
(D20), so what a job spent is on record even if it never reaches the import.

**Surviving a crash or power cut (D93).** The episode itself lives in memory until stage 6 writes
it, so every paid result is also written, as it arrives, to `<work_dir>/checkpoint/`: each
transcript keyed by the clip's samples and the route's whole configuration, each fusion request by
its messages, the diarization by the episode's samples, and a marker for a finished download.
Every entry, and `queue_state.json`, is flushed to disk before it is renamed into place. At startup
the app reads the queue back and, with `ingest.resume_interrupted` on (the default), queues again
whatever was running or waiting, in the old order; a resumed run takes what its checkpoint holds
and pays only for the rest. A job whose episode is already in the database is marked complete
instead. A replayed result writes no `llm_requests` row -- the original call already did -- and
is reported at zero cost. The work directory still goes when a job finishes, checkpoint with it.

These two, a YouTube URL and an uploaded file, are the only ways an episode enters (D86). Nothing
processed outside the harness is imported; the manifest importer (below) is ingest's own last stage.

### Speaker turns (diarized remotely, never in-process)

Who spoke when comes from pyannote `speaker-diarization-community-1`, run on a Modal L4 GPU behind
a web endpoint (`scripts/modal_diarize.py`, D79). Right after stage 1, ingest sends the whole
normalised episode FLAC there on a background thread with the declared speaker count, carries on
with stages 2-5, and collects the answer at stage 6, where it is stored as one `diarization_runs`
row with its `speaker_turns` (D78). A failure is a warning, not a stage failure: the episode lands
with uncoloured words. The endpoint needs a Modal proxy-auth token
(`HARNESS_DIARIZATION__AUTH_TOKEN`), and a request past 150 s is carried by Modal's 303 redirects,
which the client follows. `scripts/diarize_episode.py` runs the same call for episodes already
imported; turns diarized outside the harness are not accepted (D86). Runs are append-only and
checksum-keyed; the newest per episode is current.

Turns are automatic and cannot be trusted (D100), neither for which speaker said a word nor for
where a turn changes: changes in pace, excitement and loudness read as a change of speaker. They
colour the editors and are never a reference, and voice ids are not a speaker count.

Every stored run is then **linked into voices** (`app/services/voices.py`, D87): each speaker's
embedding is matched to the centroids of the voices of every earlier run at cosine 0.6, the
middle of the corpus's widest similarity gap, with the closest pairs matched first and no two
speakers of one run sharing a voice; the rest start new voices. The result is an anonymous id per
label in `diarization_runs.voices_jsonb` (`v001`, never a name). Ingest and
`scripts/diarize_episode.py` link as they store; `scripts/link_voices.py` links runs stored
earlier, and `--relink` starts over.
The editor asks for the current run's turns inside the clip, clip-relative, with speakers numbered by
talk time across the episode, and colours each timed word by the speaker talking at its midpoint.

### Clip classes (what a WER is split by)

Every clip falls into one bucket on each axis of `app/services/clip_classes.py` (D87), computed
from what is stored about it and never from its reference, so train clips and unlabelled audio
have classes too:

| axis | from | buckets |
|---|---|---|
| crosstalk | `overlap_spans_jsonb` | none / 0–5% / 5–15% / >15% of the clip |
| speakers in the clip | newest run's turns, ≥ 0.5 s of talk to count | 1 / 2 / 3+ / none |
| turn changes | the same turns, in order of start | 0 / 1 / 2+ |
| pause share | clip time outside `vad_spans_jsonb` | <2% / 2–10% / >10% |
| clip length | `duration_seconds` | <5 / 5–15 / 15+ s |
| bandwidth | `acoustics_jsonb` | <4.5 / 4.5–6.5 / 6.5+ kHz |
| speech-to-noise | `acoustics_jsonb`, Brouhaha | <15 / 15–25 / 25–35 / 35–45 / 45+ dB |
| room (C50) | `acoustics_jsonb`, Brouhaha | <40 / 40–50 / 50–55 / 55+ dB (high is dry) |
| voice | the dominant speaker's linked voice | one bucket per voice |
| voice's hours in train | that voice's talk in train-pot clips of train-split episodes | unseen / <10 min / 10–60 min / 1 h+ |
| declared gender, age | episode metadata, only when every declared speaker shares it | the value / mixed |
| CMI (descriptive) | `segment_scores.code_switch_density` | 0 / <15 / 15–30 / 30+ |

Each axis also has a "never measured" bucket (`unmeasured`, `undiarized`, `unlinked`,
`undeclared`), kept apart from every measured one. A model run snapshots each clip's classes into
`model_eval_clips.classes_jsonb` at import and breaks down by every axis in
`metrics_jsonb.by_class`. For each bucket, the breakdown gives WER, CER and share of errors. It
also gives the Mantel-Haenszel ratio of the bucket's error rate to the axis baseline's, pooled
over episodes so that each episode compares only its own clips, with an episode-bootstrap
interval. A backfill or a voice link changes what is known about clips but not their scores:
`scripts/reclassify_runs.py` rewrites the snapshots and `by_class` and keeps every count.

A run is also split by **word class** (`metrics_jsonb.by_word_class`). Each reference word is
tagged by script (Devanagari, Latin or mixed), as a number, as sitting at a code-switch, or as the
clip's first or last word, and a class's WER counts its words' substitutions and deletions.
Insertions have no reference word. Reclassification re-aligns the stored texts only when the run
was scored under the current `fold_version()`. A fold version changes the scores instead:
`scripts/rescore_runs.py` scores every run made under older rules again from its stored
transcripts and its reference snapshot (never today's label), replaces its counts, breakdowns and
`fold_version`, and keeps the old WER and version in `audit_logs` (D113).
`scripts/remove_model.py` deletes a model with its runs and clips, records it in `audit_logs`,
and removes its folder, which a Rescan would otherwise import again.

### Known gaps

Recorded here rather than left to be rediscovered. Neither is load-bearing today, and both are
behaviour changes, so neither is fixed in passing.

- **Stage 4 writes three values the importer never reads.** `ingest.py` nests `cmi`, `avg_logprob`
  and `flags` inside the segment record's `scores` object, but the importer reads `flags` from the
  record's *top level* (as `segment.schema.json` specifies) and `SegmentScore` has no column for
  the other two. The flags survive anyway — the importer recomputes the same rules over the same
  hypotheses — and `avg_logprob` reaches the queue through the seed hypothesis, so the practical
  loss is CMI, which is only ever displayed in the ingest log.
- **The forced aligner's model file is not in the repository.** It is ~300 MB, against
  `silero_vad.onnx`'s 2.3 MB, so it is gitignored and built once by
  `scripts/export_aligner_onnx.py`. Without it, ingestion logs a line and Gemini's hypotheses
  carry no word spans; nothing else changes, and the boundary report simply finds no comparison
  source.
- **Skipping a task audit-logs the wrong old value.** `labeling.skip_task` hard-codes
  `old_values_jsonb={"status": "pending"}`, but any task opened through `/tasks/next` is already
  `in_progress` by then (decision D16). The new value and the action are correct; only the
  recorded prior state is wrong.

## Export

Four export kinds, each writing `manifest.json` next to the data:

1. **training** — `train` + `val` splits, approved labels only.
2. **gold** — `test` split only, retaining `seed_system_id` per segment.
3. **analytics** — includes word-level fields where hypothesis words were imported, episode metadata (speaker role and gender, and the episode topic — never a name or a dialect, D56), and automatically generates `timestamp_verification_report.json`. That report compares two independent timing sources — Scribe's own word spans against the forced aligner's spans over Gemini's transcript — on the tokens both agree were said, reporting agreement tolerances (<= 25 ms, <= 50 ms, <= 100 ms) and flagging divergence (> 200 ms) for human review (D33).
4. **error_mining** — `uncertain` and `unusable_audio` dispositions, for pipeline debugging.

Every row of every kind carries the clip's per-clip covariates next to its text:
- `verification_tier`;
- `episode_spans_pots`;
- `code_switch_density`;
- `overlap_spans`: its clip-relative crosstalk, `[]` when measured clean and null when never
  measured (D77). A result can then be reported with and without overlapped clips instead of
  dropping them;
- `acoustics`: the clip's acoustic measurements (D87), null when never measured;
- `classes`: the clip's bucket on every axis of `clip_classes.py` (D87), the same classes a
  model run is split by, so a result can be split or a training set weighted without the
  database. An unmeasured axis says so in its bucket.

The `training` and `analytics` kinds also carry `label_words`: the words of the row's `text` with
clip-relative spans, and `label_words_source` saying where they came from (2026-09-26; analytics
since D108, because it is the one file that holds gold too). A label accepted
unchanged is its seed's text, so it takes the seed's aligned words (`seed`); any other, an edited
one, is realigned on its own clip by the MMS aligner (`realigned`). The words are split and
normalised exactly as `text` is (a rule that writes two scripts, `कम्पनीले` to `companyले`,
gives two words sharing one span), and a span is never guessed: when the words do not spell the
text, both fields are null. `scripts/export_dataset.py` loads the aligner only for this, and
`--no-realign` (or the API, which never loads it) leaves those rows null; the manifest counts
`seed`, `realigned` and `missing`. They let a crosstalk mix write both voices' words in time order
(roadmap C).

The `analytics` and `error_mining` kinds also carry what the classes were computed from:
`vad_spans` (D55) and `speaker_turns`, the newest diarization run's turns cut to the clip, each
with its linked voice (D78, D87); null when never measured or never diarized. A turn also says
who its voice is (D107): `gender` and `age_bracket`, by ear where the owner set them (D104) and
otherwise what the declared rows force (D91), and `role`, which belongs to the recording and
comes from the rows alone. Each is null where nothing reached the voice. They are resolved by
`inventory.resolve_voices`, the voices page's own resolver, over the whole corpus whatever the
export's filters. Both kinds also carry `show_id` (D108), the show the episode was filed under at
ingest: a channel or series for a long recording, one shared bucket (`shorts_reels`) for the
short-form uploads. `episodes.published_at` is not exported: ingest writes the day of ingest
there, not the day the recording was published.

The manifest records label version, policy version, filters, split row counts, SHA-256 of each
output file, timestamp, git commit and the contributing `import_runs`. Exports are deterministic:
the same inputs and filters produce byte-identical output.

## HTTP API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process health plus Postgres and object storage reachability |
| `GET /stats` | Progress counters, disposition mix, accept rate, throughput, projected finish |
| `GET /queue` | Triage list; `limit`, `offset`, `episode`, `min_priority`, `queue`, `sort_by`, `sort_order` |
| `GET /tasks/next` | Highest-priority pending task; marks it `in_progress` so reopening resumes |
| `GET /tasks/{id}` | One task with its full segment payload; does not change status |
| `GET /segments/{id}` | Segment with all hypotheses, scores, flags and current label |
| `GET /segments/{id}/audio` | Clip stream with HTTP range support (206) |
| `GET /segments/{id}/peaks` | Precomputed waveform peaks JSON |
| `POST /tasks/{id}/accept` | `disposition=accepted_unchanged`; `verification_tier` says whether it was heard |
| `POST /tasks/{id}/label` | `disposition=edited`, body carries `final_text` |
| `POST /tasks/{id}/flag` | `unusable_audio` or `uncertain` |
| `POST /tasks/{id}/skip` | Defer; event only, no label |
| `POST /tasks/{id}/attribute` | Speakers queue only: every word with a span and a speaker, stored as a `speakers-v1` label (D98) |
| `GET /voices` | Every voice's profile across episodes (talk, episodes, roles, pots, gender and age with where they came from) and the corpus-wide summary (D104) |
| `GET /voices/{voice}` | A voice's episodes and its longest stretch alone per clip; `episode`, `limit` (D99); `shared=true` lists instead the clips it only speaks in alongside someone else, whole (D104) |
| `PUT /voices/{voice}/attributes` | Set a voice's `gender` and `age_bracket` by ear; null leaves a field to the declared rows; audited, no write when unchanged (D104) |
| `POST /voices/{voice}/clips/{segment_id}` | `confirmed`, `rejected` or `cleared` for that clip's stretch of the voice; a confirmed one is embedded into the voice's print |
| `POST /tasks/bulk-accept` | Accept many tasks in one transaction |
| `POST /translit` | Latin token → ranked Devanagari candidates |
| `POST /translit/choice` | Record the chosen form for the correction memory |
| `POST /ingest` | Upload an episode's audio with its own metadata; queues the job, returns its id and queue position |
| `GET /ingest` | Inspect queue status: running job, upcoming queue, bot backlog, and past jobs |
| `POST /ingest/youtube` | Ingest from a YouTube URL with its own metadata; the server fetches the audio itself |
| `POST /ingest/youtube/probe` | Read a video's metadata and the length limit; downloads nothing and creates no job |
| `POST /ingest/{id}/retry` | Requeue a failed, aborted, or backlogged ingestion job |
| `POST /ingest/retry-all` | Batch retry all jobs matching a status filter (e.g. `backlog`, `failed`) |
| `DELETE /ingest/{id}` | Cancel a queued/running job or remove a finished/backlog job |
| `POST /ingest/clear-past` | Prune finished history jobs from the manager |
| `GET /ingest/{id}` | Job stage, progress, active segment count, error state |
| `GET /ingest/{id}/events` | SSE stream of the job's log lines |
| `GET /episodes` | Episode list with per-episode segment counts, progress, genre and topic |
| `GET /episodes/vocabulary` | The closed genre (with each one's test), topic, gender and age-bracket lists (D102), and the suggested clip length per genre (D103) |
| `GET /episodes/{id}/metadata` | An episode's genre, topic, topic source and declared speaker rows |
| `PUT /episodes/{id}/metadata` | Replace genre, topic and speaker rows; 422 off the closed lists; audited (D102) |
| `GET /episodes/{id}/segments` | Segments of one episode with flags, transcripts and audio URLs |
| `DELETE /episodes/{id}` | Delete an episode, its child rows and its clips and peaks |
| `DELETE /segments/{id}` | Delete one segment and its stored objects |
| `POST /segments/bulk-delete` | Delete several segments, all or none; 409 if any is gold (D94) |
| `GET /stats/report` | Pipeline status: pots, coverage, verification mix, agreement, accept-rate trend |
| `GET /stats/inventory` | The corpus page's payload (D91, D104): every clip bucketed on fifteen categories, then per pot (`train` = train + val, `gold`) each bucket's hours, voices and status against that pot's `dataset.coverage` floor (missing, thin, enough, plenty, overdone), the paperwork checks, and the clip table for the cross-tab |
| `POST /segments/{id}/pot` | Put one clip in gold or take it out (D71); 409 for a screened clip |
| `POST /export` | Export dataset profiles (`training`, `gold`, `analytics`, `error_mining`) |
| `GET /export/download/{kind}/{filename}` | Download exported dataset JSONL or manifest |
| `GET /export/history` | List previous exported dataset artifacts on disk |
| `GET /costs` | Aggregate AI inference cost report across ElevenLabs, OpenRouter, and Google |
| `GET /costs/requests` | Filterable, paginated audit ledger of all external AI requests and incurred spend |
| `GET /models` | Fine-tuned models with every imported run and its metrics (D83) |
| `GET /models/{slug}` | One model, its card and runs |
| `POST /models/rescan` | Import every folder under `models.root` (default `data/models/asr/`); all or nothing, 422 on a bad folder |
| `GET /model-classes` | The axes every run is split by, with their buckets in display order, baseline and "not measured" bucket (D87) |
| `GET /model-runs/{id}/clips` | A run's clips; `sort` (errors, wer, deletions, insertions, substitutions, duration, overlap), `order`, `genre`, `overlap`, `class_axis` + `class_bucket`, `loops_only`, `min_errors`, `offset`, `limit` |
| `GET /model-runs/{id}/clips/{segment_id}` | One clip with the folded alignment ops behind its counts |
| `POST /models/{slug}/errors` | Store multipart `.parquet` error files as `errors/<set>.parquet` (D110); all or nothing, 422 for a file that is not rows of the current miner version, an unknown set, two files for one set, more than one run, or over 50 MB; writes `audit_logs` |
| `GET /models/{slug}/errors` | The model's error files, each with its WER and S/D/I from its rows, whether its fold is current, and on gold/val the imported run's WER; and the files it cannot read |
| `GET /models/{slug}/errors/{set}/breakdown` | WER with S/D/I and interval, crosstalk buckets (block 1), numbers (block 2), the set's own split values; `base=<slug>` adds each against that model's file, paired, the set's group resampled |
| `GET /models/{slug}/errors/{set}/confusion` | Block 3: counts of (reference, model) per kind with their share; filters `kind` (repeatable), `forgiven`, `ref_script`, `hyp_script`, `number`, `overlap_bucket`, `by`, `similarity_min`/`_max`; `both_ways`, `base`, `sort` (count, change), `offset`, `limit` |
| `GET /models/{slug}/errors/{set}/pairs` | The occurrences behind the same filters or one row (`ref`, `hyp`), with five steps of context each side; `sample` + `seed` draw at random; also `fold_rule` and `variant` |
| `GET /fold/rulebook` | Every rule and tag of `fold.py`'s `RULEBOOK` and `TAGS` (D112) with tier, description, examples and counterexamples, and per model and set what each covered: pairs, per 100 reference words, most frequent pairs; a file of another fold version is marked `current: false` |
| `GET /models/{slug}/errors/{set}/clips/{clip_id}` | One clip's steps in order; on gold/val also the imported run and segment that open it with audio |
| `POST /models/{slug}/transcribe` | Playground (D85): a multipart `audio` recording, ≤ 30 s, transcribed on the CPU; 409 without CPU weights, 422 for bad audio, 502 when the sidecar fails |

Every decision writes three rows in one transaction: an append-only `segment_labels` row, an
`annotation_events` row carrying the client-reported elapsed time, and an `audit_logs` entry.
Authentication is off when `api.auth_token` is empty; setting it requires `Authorization: Bearer`.
Deletions are audited like any other write; `/health` is the only unauthenticated route.

## Transliteration

`TranslitProvider.suggest(latin_token) -> list[str]` has three implementations: the remote Google
Input Tools endpoint (called from the backend, short timeout, degrades to nothing on failure), an
offline rule-based provider built on `indic-transliteration`, and a static provider for tests.
`TransliterationService` consults `translit_cache` first, so a recurring token never leaves
Postgres, and `record_choice` promotes a previously chosen form to the front of the candidate list —
the correction memory. The accumulated cache is a romanization lexicon for this speaker community.

## Review UI

`frontend/` is a Vite + React 19 single-page app in TypeScript, styled with Tailwind v4 and
shadcn/ui components vendored into `src/components/ui/` (Radix primitives plus local styling —
copied in, not a component-library dependency). `App.tsx` holds the whole session: which queue is
active, triage or editor mode, the focused row, the multi-select set and the open task.

| Piece | File | Role |
|---|---|---|
| Triage | `components/TriageView.tsx` | Dense keyboard-first list over `/queue`; one keystroke per decision |
| Editor | `components/EditorView.tsx` | Waveform, playback, transcript editing, hypothesis switching, live diff |
| Multitrack editor | `components/MultitrackEditor.tsx`, `lib/lanes.ts` | Speakers-queue tasks (D98): a lane per diarized speaker, a block per word on a 10 ms grid; move words between lanes (drag or the speaker's number), copy one both voices said (Shift+number), add words by typing at the playhead or taking one the recognisers heard, drag edges to size; undo, and a karaoke line of the mix tagged by speaker. Each lane plays its voice alone and opens its voice page; voiceprint suggestions mark blocks another voice sounds like (`V`, D99) |
| Voice dialog | `components/VoiceDialog.tsx` | `VoiceClips`: one voice's longest stretch alone in each clip, to play and confirm or reject (D99), or the clips it shares with others; confirmed stretches become its print. The dialog wraps it for the editor's lanes |
| Voices | `components/VoicesView.tsx` | Every voice from `/voices` (D104): search, pot filter, "needs gender or age"; for the picked voice a sample, gender and age set by ear, its episodes and co-voices, and `VoiceClips`. "Tag by ear" swaps in `components/VoiceTagger.tsx`: the voices still missing either field, most talk first, each playing its sample; `F`/`M` and `1`–`5` set gender and age through the same `PUT`, and the queue moves on once both are known |
| Playback speed | `lib/playback.ts` | 0.25× to 1.25×, remembered in the browser across clips by both editors |
| Video link | `lib/video.ts` | Both editors open a YouTube episode's video at the playhead, 2 s early, to see who is talking; `segment.video_url` is rebuilt from the video id (D23) and null for an uploaded file |
| Waveform | `components/Waveform.tsx` | Draws the precomputed peaks; click to seek, playhead follows audio |
| Karaoke line | `components/KaraokeTranscript.tsx` | Lights and grows the spoken word from `hypothesis_words` spans; click a word to play it. Words are tinted by diarized speaker (numbered, with an `S1`/`S2` tag at each change) and overlapped words get a dashed outline (D77, D78) |
| Dispute panel | `components/DisputePopover.tsx` | What the other systems heard at a disputed moment; plays it, and swaps the word in one click |
| Transliteration | `components/TranslitEditor.tsx` | Inline Latin → Devanagari candidate popup over `/translit` |
| Ingest | `components/IngestModal.tsx` | Upload, 5-stage stepper, progress bar, live SSE log console |
| Episodes | `components/EpisodesView.tsx`, `components/metadata/` | Browse episodes and segments, delete either, edit an episode's genre, topic and speakers (D102) |
| Models | `components/ModelsView.tsx`, `components/models/` | One model at a time (full name and slug in the list), in four tabs, each stating the question it answers. **Overview**: the WER of every set it has error files for, against another model if picked, the attribution card (D111: points of WER from nine sources -- crosstalk and noise, within episode and each expandable to its buckets, and seven kinds of error -- each its own row and colour in one stacked bar and a table) and the crosstalk block, whose buckets open the Errors tab filtered. **Clips**: run metrics and breakdowns (genre, and every clip class with its within-episode rate ratio and a splits / ruled-out verdict per axis, D87), and the gold and val clips worst first with audio and the folded diff (D83). **Errors** (D110): the error files and their import, the number block, the confusion table with its filters (crosstalk and SNR bucket among them), seeded samples of occurrences, and a clip. **Try it**: the playground (D85) |
| Rulebook | `components/RulebookView.tsx` | The folding rulebook (D112), by tier: each rule's description, examples and counterexamples, and for a chosen model its rate per set, most frequent pairs and a seeded sample of where it fired. Read-only |
| Every page | `components/PageIntro.tsx`, `components/Glossary.tsx` | One line under the header saying what the page answers (Models states it per tab, the editor has none), with a link to the glossary: the help dialog's first tab, the harness's terms in plain words with the decision behind each. The `?` key opens the dialog on its keyboard-shortcuts tab |
| Corpus | `components/AnalyticsView.tsx`, `components/analytics/` | One pot at a time from `/stats/inventory` (D104): the ledger, a summary of what is missing and thin beside what is overdone and plenty, a table per category in four groups (status, hours bar with the floor ticked, usable voices), the any-by-any cross-tab, and the records check |
| Progress | `components/Header.tsx` | Polls `/stats`: completed, accept rate, throughput, projected finish |

Audio is never decoded in the browser to draw a waveform (D8), and clips are streamed from
`/segments/{id}/audio` with range requests rather than fetched whole.
