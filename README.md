# Optional Offline Ranking Experiment Extension

Created by Brian Kim (Byungchan Kim)

This repository is a companion offline evaluation extension for [ad-creative-recsys](https://github.com/brianbckim/ad-creative-recsys). It evaluates ranking artifacts from the original pipeline through replay-style offline metrics and a secondary simulated-response workflow, without changing the original training code.

This document describes an **optional post-hoc offline extension** implemented in three files:

- `run_behavior_experiment.py` (CLI runner / orchestrator)
- `behavior_simulation.py` (exposure + simulated-response simulation + event log)
- `behavior_metrics.py` (simulated response-rate / user response-rate / avg simulated response rank + A/B deltas)

Goal: take a ranking artifact and run a reproducible offline comparison loop:

`ranking → exposure (impressions) → simulated response → event log → metrics → A/B comparison`

This extension is intentionally offline and artifact-driven: **no changes to the training pipeline**.

---

## 1) Why this exists

The core pipeline ends with a ranking CSV (often global). If you want an additional offline comparison workflow on top of that artifact, the useful questions are:

- how a ranking policy affects exposure,
- how users respond,
- how we compare variants (A/B),
- and how results are reproducible.

This extension makes those steps explicit and reproducible without changing the main pipeline.

Important scope note: the pipeline is trained on **proxy interactions / proxy labels** derived from external observation data, but it does not assume you have production-grade impression/feedback logs for evaluating an arbitrary ranking artifact. This extension therefore treats a ranking CSV as the input policy, then derives (a) exposure and (b) a modeled response signal (recorded as simulated `response` events) so that variants can be compared in a consistent, reproducible offline loop.

If you want the strongest link back to the main pipeline, use replay-style offline metrics (precision@K / recall@K / MRR) against a proxy-positive table such as the copy-head train samples CSV via `--replay_samples_csv`. In this document, those replay metrics should be treated as the primary evaluation signal, and the simulated-response metrics as a secondary stress-test.

---

## 2) Inputs

### A) Ranking CSV (Variant A)
Expected columns (per-user preferred):
- `user_id`, `item_id`, `score`, `rank`

Robustness:
- If `rank` is missing, it is inferred by sorting `score` descending within user.
- If the ranking is global (no `user_id`), the runner can create synthetic users.

### B) Ranking CSV (Variant B)
Two options:

1) Provide `--ranking_csv_b <path>`
2) Or build a **personalized per-user** B ranking from existing artifacts using:
   - copy-head model (`.keras`)
   - DIN user embeddings CSV
   - DIN theme embeddings CSV
   - copy embeddings CSV
   - copy-head train samples CSV (used to infer a representative theme per user)

---

## 3) Quickstart commands

### Option 1: A/B where both A and B are ranking CSVs

```bash
python run_behavior_experiment.py \
  --ranking_csv_a ranking_A.csv \
  --ranking_csv_b ranking_B.csv \
  --top_k 10 \
  --random_seed 42 \
  --synthetic_users 500 \
  --out_events_csv behavior_events_AB.csv \
  --out_summary_csv behavior_summary_AB.csv
```

Notes:
- `ranking_A.csv` / `ranking_B.csv` are placeholders. Point them at any ranking artifact(s) you want to compare.
- Per-user ranking format is preferred: `user_id, item_id, score, rank`.
- If your ranking is global and uses `copy_id` instead of `item_id`, the runner maps it automatically.

When rankings are global, `--synthetic_users` repeats them across N synthetic users so metrics are less noisy.

### Option 2 (Recommended): build personalized B inside the runner

This is the “meaningful user-based” path without retraining.

```bash
python run_behavior_experiment.py \
  --ranking_csv_a ranking_A.csv \
  --build_personalized_b \
  --copy_head_model copy_head.keras \
  --user_emb_csv din_user_embeddings.csv \
  --theme_emb_csv din_theme_embeddings.csv \
  --copy_emb_csv copy_embeddings.csv \
  --train_samples_csv copy_head_train_samples.csv \
  --replay_samples_csv copy_head_train_samples.csv \
  --exclude_theme_id 0 \
  --top_k 10 \
  --random_seed 42 \
  --out_events_csv behavior_events_AB_personalized.csv \
  --out_summary_csv behavior_summary_AB_personalized.csv
```

Notes:
- The paths above are placeholders; point them at the artifacts produced by your run.
- `--build_personalized_b` is mutually exclusive with `--ranking_csv_b`.

Fairness note:
- If A is global but B is per-user, the runner automatically replicates A across B’s user set so both variants have the same users.

### Seed sweep (recommended)

```bash
for s in 1 2 3 4 5; do
  python run_behavior_experiment.py \
    --ranking_csv_a ranking_A.csv \
    --build_personalized_b \
    --copy_head_model copy_head.keras \
    --user_emb_csv din_user_embeddings.csv \
    --theme_emb_csv din_theme_embeddings.csv \
    --copy_emb_csv copy_embeddings.csv \
    --train_samples_csv copy_head_train_samples.csv \
    --exclude_theme_id 0 \
    --top_k 10 \
    --random_seed $s \
    --out_summary_csv behavior_summary_seed${s}.csv

done
```

---

## 3.1) Dataflow

This extension is intentionally artifact-driven. The diagram below spells out **exactly which files** feed which steps and **which outputs** are produced.

```mermaid
flowchart TD

  %% =====================
  %% Entry
  %% =====================
  CLI["run_behavior_experiment.py\nCLI args"]

  %% =====================
  %% Variant A inputs
  %% =====================
  ACSV["ranking_csv_a\n(e.g., copy_ranking_...csv)\ncolumns: (user_id?) (item_id|copy_id) score (rank?)"]

  %% =====================
  %% Variant B inputs (two modes)
  %% =====================
  BCSV["ranking_csv_b (optional; mutually exclusive with --build_personalized_b)\ncolumns: (user_id?) (item_id|copy_id) score (rank?)"]

  BPERSONAL["--build_personalized_b (mutually exclusive with ranking_csv_b)"]
  KERAS["copy_head_model\n(.keras)"]
  UEMB["user_emb_csv\n(din_user_embeddings_...csv)\nuser_id + emb_*"]
  TEMB["theme_emb_csv\n(din_theme_embeddings_...csv)\ntheme_id + emb_*"]
  CEMB["copy_emb_csv\n(copy_embeddings_...csv)\ncopy_id + emb_*"]
  SAMPLES["train_samples_csv\n(copy_head_train_samples_...csv)\nuser_id theme_id copy_id label (+sample_weight?)"]

  %% =====================
  %% Schema adapters / fallbacks
  %% =====================
  MAPCOLS["_maybe_map_columns\n- item_id <- copy_id fallback\n- rank <- position fallback\n- score <- pred/prob fallback\n- user_id <- uid/user_idx fallback"]
  ENSUSER["_ensure_user_col\nIf user_id missing:\n- synthetic_users=1 -> user_id=0\n- synthetic_users=N -> repeat ranking across uid=0..N-1"]
  ENSRANK["simulate_exposure()\nIf rank missing: infer by score desc\n(rank is 1-based per user)"]

  %% =====================
  %% Personalized B builder details
  %% =====================
  THEMESEL["infer per-user theme context\nfrom positive samples\n(label>=1)\nchoose mode(theme_id) per user\n(exclude_theme_id optional)"]
  PERSCORE["copy-head scoring per user\nfor each user u:\n- user_vec = user_emb[u]\n- theme_vec = theme_emb[t_u]\n- score all copy_id via model.predict\n-> per-user ranking rows"]
  BRANKDF["B ranking DataFrame\ncolumns: user_id item_id score rank\n(rows = #users * #copies)"]

  %% =====================
  %% Fairness alignment
  %% =====================
  ALIGN["Align A to B user set\nIf A is global but B is per-user:\nreplicate A rows across B's distinct user_id"]

  %% =====================
  %% Simulation
  %% =====================
  EXP_A["simulate_exposure(A)\nkeep top_k per user\n-> impression rows"]
  EXP_B["simulate_exposure(B)\nkeep top_k per user\n-> impression rows"]
  RESP_A["simulate_responses(A impressions)\n- p(any simulated response) from max(score)\n- softmax(score/temperature)\n- position bias 1/rank\n- max_responses_per_user=1"]
  RESP_B["simulate_responses(B impressions)\n(same response model; uses random_seed+1)" ]
  EVENTS["build_event_log()\nconcat impressions + simulated responses\nadd event_id + synthetic ts"]

  %% =====================
  %% Metrics
  %% =====================
  METRICS["summarize_experiment()\nper-variant metrics:\n- impressions, simulated_responses, simulated_response_rate\n- users_exposed, users_with_simulated_response\n- simulated_user_response_rate\n- avg_simulated_response_rank"]
  DELTAS["add_pct_diff_vs_baseline(A)\nadds *_pct_diff_vs_A\n(only when B exists)"]

  %% =====================
  %% Outputs
  %% =====================
  OUTE["--out_events_csv\nbehavior_events_*.csv"]
  OUTS["--out_summary_csv\nbehavior_summary_*.csv"]

  %% =====================
  %% Edges
  %% =====================
  CLI --> ACSV
  CLI --> BCSV
  CLI --> BPERSONAL

  %% A path
  ACSV --> MAPCOLS --> ENSUSER --> ENSRANK --> EXP_A --> RESP_A

  %% B path (either from CSV or built)
  BCSV --> MAPCOLS --> ENSUSER --> ENSRANK --> EXP_B --> RESP_B

  BPERSONAL --> KERAS
  BPERSONAL --> UEMB
  BPERSONAL --> TEMB
  BPERSONAL --> CEMB
  BPERSONAL --> SAMPLES

  SAMPLES --> THEMESEL --> PERSCORE
  KERAS --> PERSCORE
  UEMB --> PERSCORE
  TEMB --> PERSCORE
  CEMB --> PERSCORE
  PERSCORE --> BRANKDF --> MAPCOLS

  %% Fairness alignment (only when needed)
  BRANKDF --> ALIGN
  ACSV --> ALIGN
  ALIGN --> MAPCOLS

  %% Event log + metrics
  EXP_A --> EVENTS
  RESP_A --> EVENTS
  EXP_B --> EVENTS
  RESP_B --> EVENTS

  EVENTS --> METRICS
  METRICS --> DELTAS
  METRICS --> OUTS
  EVENTS --> OUTE
  DELTAS --> OUTS
```

---

## 4) Outputs

### A) Event log CSV (`--out_events_csv`)
Contains impression and simulated response rows.

Typical columns:
- `event_id`
- `timestamp` (synthetic monotonically increasing timestamp)
- `event_type` in `{impression, response}` (`response` is simulated)
- `variant` in `{A, B}`
- `user_id`
- `item_id`
- `rank`
- `score`

### B) Summary CSV (`--out_summary_csv`)
Metrics are computed per variant.

- `impressions`: number of impression events
- `simulated_responses`: number of simulated response events
- `simulated_response_rate`: `simulated_responses / impressions`
- `users_exposed`: distinct exposed users
- `users_with_simulated_response`: distinct users with >= 1 simulated response
- `simulated_user_response_rate`: `users_with_simulated_response / users_exposed`
- `avg_simulated_response_rank`: average rank of responded-to items (simulated; lower is better)

If A/B is run, percent differences vs A are added:
- `*_pct_diff_vs_A`

---

## 5) Modeling assumptions (explicit on purpose)

This is an offline approximation layer. Absolute values are less important than **relative comparisons**.

For reviewers: the replay-style offline metrics (computed from proxy positives via `--replay_samples_csv`) are the primary signal here. The simulated-response metrics are a lightweight secondary model used only to stress-test ranking differences when true impression/feedback logs are unavailable.


- Exposure model: show top-K items per user.
- Simulated response model:
  - user-level probability of “any simulated response” is a simple heuristic derived from max score
  - conditional on responding, choose item via softmax(score / temperature)
  - position bias optionally applied via inverse-rank weight (1/rank)

These assumptions are kept deliberately simple and explicit so the extension does not over-claim what it measures.

---

## 6) Where the logic lives

- `behavior_simulation.py`
  - `simulate_exposure(...)`
  - `simulate_responses(...)`
  - `build_event_log(...)`

- `behavior_metrics.py`
  - `summarize_experiment(...)`
  - `add_pct_diff_vs_baseline(...)`

- `run_behavior_experiment.py`
  - CLI entrypoint and orchestration
  - global ranking fallback via `--synthetic_users`
  - personalized variant B generation via `--build_personalized_b`

---

## 7) Notes for reviewers

What this demonstrates:
- artifact-driven offline comparison design on top of an existing ranking pipeline
- clear contracts: ranking → events → metrics
- explicit assumptions and limitations
- minimal surface area changes (optional post-hoc layer, no training code edits)

What this does not claim:
- it complements, rather than replaces, online evaluation and real user-feedback logs
- it is separate from the core training pipeline
- its simulated-response metrics are intended for relative offline comparison, not calibrated production behavior estimation