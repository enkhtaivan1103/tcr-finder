# Choosing the candidate pool for receptor prediction

**Date:** 2026-11-26
**Status:** approved design, not yet implemented

## Intent and why

The "Receptors predicted for this pMHC" section ranks receptors against a
trained target, but its candidate pool is fixed: it reads
`MODELS["receptors"]`, which is set once at training time from the training
library (`main_api.py:263`). So the only receptors it can ever return are
receptors the model trained on.

The user's question was whether novel, untrained receptors can be scored
against a trained target. They can — the model generalises from sequence
features, and the grouped held-out split exists to measure exactly that — but
there is no way to point the ranker at a different set of receptors.

This change lets the user choose where candidates come from: the training
library (today's behaviour) or one or more of the public databases the app
already knows about. Train on VDJdb + McPAS, pool from 10x Genomics, and the
ranking is over receptors the model has never seen.

## What is actually on disk (measured 2026-11-26)

All five sources are `paired=True`; four have files present.

| Source | Paired receptors | Distinct peptides |
|---|---|---|
| VDJdb | 27,228 | 1,695 |
| 10x Genomics dextramer | 19,949 (all with V/J) | 40 |
| McPAS-TCR | 8,630 | 324 |
| Custom AIRR | 14 | 6 |
| IEDB | — | needs a manual export |

**The finding that shaped this design.** The default training library is the
prebuilt merge `data/processed_tcr_library.csv` (34,013 paired receptors), and
`DEFAULT_SOURCES` is `('vdjdb', 'mcpas', 'tenx')` — so the default build
already contains the public sources. Overlap of each pool against it:

| Pool | Exact receptor already in training | β already in training |
|---|---|---|
| VDJdb | 99.9% | 99.9% |
| 10x | 85.1% | **100%** |
| McPAS | 22.7% | 24.9% |

So on the default path, "pool from 10x" returns a table in which ~85% of rows
are memorised and *every* row's β was trained on. The feature would behave
exactly as specified and still be nearly useless, which is this design's
central anti-goal.

It works when the model is trained on a subset. Novel fraction of the pool
(exact pair / β only):

| Pool ↓ / trained on → | VDJdb | McPAS | 10x |
|---|---|---|---|
| **VDJdb** | — | 98.5% / 98.0% | 56.2% / 55.4% |
| **McPAS** | 95.5% / 93.6% | — | 99.3% / 99.0% |
| **10x** | 39.7% / 27.0% | 99.7% / 99.0% | — |

McPAS and 10x are nearly disjoint in both directions. Train on McPAS, pool
from 10x: 99.7% unseen, 19,949 candidates, full V/J genes. That is the
experiment this feature exists to support; VDJdb-trained + 10x pool, at 39.7%,
is the weakest useful pairing.

This is why the overlap has to be visible *before* a scoring pass, not only in
the counts above the results table.

## Goals

- Pick the candidate pool from the public sources already defined in
  `src/library_sources.py` — VDJdb, McPAS-TCR, 10x Genomics dextramer, IEDB,
  custom AIRR — independently of what the model trained on.
- Make every row's provenance legible: whether the pool source records it
  against this exact pMHC, whether it was in the training library, or neither.
- Show those counts *above* the table, so the user knows how much of the
  ranking is memory before reading any of it.
- Before a scoring pass is spent, show how novel each available source is
  against the model that is actually loaded, and mark the best pool.
- Keep the current behaviour as the default, unchanged.

## Non-goals

- **Uploaded pool files.** Considered and set aside in favour of the public
  source selector. The design leaves room for it (see "What's left"), but it
  is not built here.
- **β-only pools.** This section scores whole receptors on the paired α/β
  model, which reads both chains. A pool without α chains has nothing to
  score, so only sources with `paired=True` are offered.
- **Changing the scoring path.** `pool_size`, `top_n`, feature method and the
  `known_share` reserve in `receptors_for_pmhc` all stay as they are.

## Anti-goals

These would make the feature a net negative even if it worked:

- A table that presents a memorised training receptor as a discovery. This is
  the failure the existing `known_binder` flag guards against, and pooling
  from a database the model trained on makes it far more likely — train on
  VDJdb and pool from VDJdb and essentially every row is memory.
- Silently skipping a source whose file is not on disk. A pool assembled from
  one of three requested databases looks identical to one assembled from
  three, and the difference is what got ranked.
- Generating α chains to manufacture a larger pool. Among β sequences within
  one edit of each other, 0.04% share an α (`NEIGHBOUR_ALPHA_AGREEMENT`), so a
  simulated pairing is noise, not a weak prediction. Every candidate must be a
  pairing that was actually sequenced from one cell.

## Constraints

- `main_api.py` already imports from `src` and runs against the same `data/`
  directory as the app, so the API can load sources itself.
- Source frames carry `peptide` and `mhc_allele`, so the existing
  `known_binder` logic in `receptors_for_pmhc` works on them unchanged.
- `paired_receptors(..., require_genes=False)` needs only `cdr3` and
  `cdr3_alpha`; V/J genes affect display and assembly only.
- The API is stateful per process: models live in `MODELS`. The trained
  library's receptors are therefore available for overlap checking without
  re-reading anything.

## Approaches

**A. The app loads the source frames and sends the rows** with the request, as
`/api/v1/analyze` does for repertoire data (`main_api.py:96`). Works, and the
app may already hold the frames, but it ships megabytes of JSON on every click
and forces a cap on pool size for no benefit.

**B. Upload the pool to the API once and hold it in `MODELS`**, referencing it
afterwards. Big pools travel once and re-scoring is free, but it needs a second
endpoint plus clear/replace semantics, and it adds failure modes — a pool
outliving the model it was scored against, two tabs overwriting each other.

**C. Send the source keys and let the API load them. — CHOSEN.** The request
carries `pool_sources: ["tenx"]`; the API calls `load_selected_sources`. Tiny
payload, no size cap, no file-format validation, and the selector offers
exactly the sources the Training tab already offers.

**Rejected outright: route the chosen source through `/train`.** Retraining on
the pool would make the candidates training data, which is the opposite of the
point.

C was chosen because A's only advantage appears when the pool comes from
somewhere the API cannot reach — the upload case, which is a non-goal here —
and B's only advantage appears above the existing 5,000-receptor `pool_size`
ceiling, which would be a change to the scoring path rather than the pool path.

## The design

### API

`ReceptorRequest` gains:

```python
pool_sources: Optional[List[str]] = None
```

`None` keeps today's behaviour exactly: pool from `MODELS["receptors"]`.

When keys are given, `predict_receptors`:

1. Rejects keys that are unknown, or whose source is not `paired=True`, with a
   400 naming them.
2. Calls `load_selected_sources(keys)` and keeps its per-source report.
3. Builds the pool with `paired_receptors(frame, require_genes=False)`.
4. Flags training overlap against `MODELS["receptors"]`.
5. Passes the result to `receptors_for_pmhc` and scores it as now.

Errors, each a 400 rather than an empty table: no paired source selected;
every selected source failed to load; no row in the pool carries both chains.

The response gains `pool_origin` (the chosen source labels, or "training
library"), `pool_report` (the per-source report, so a missing file is named),
and `n_seen_in_training`.

### Settled during the builder check

- **The pool is not filtered by pMHC.** `receptors_for_pmhc` takes `peptide`
  and `hla` only to compute `known_binder` and to reserve the `known_share`
  slice; it never drops a receptor for binding something else. A public pool
  is therefore scored against the requested target regardless of what the
  source says each receptor binds, which is the whole point.
- **Loaded sources are cached per key-tuple** in a module-level dict in
  `main_api.py`, alongside the existing `MODELS` process state. 10x is the
  largest source and re-reading it on every click would make the button feel
  broken. *My call.*
- **`data_dir` stays at the `"data"` default** for both processes, per the
  constraint above. *My call.*
- **The public-pool option is disabled in synthetic mode.** Scoring real
  sequenced receptors against a model trained on generated strings produces a
  ranking that reads as a result and is noise — the same combination
  `load_data` already refuses for candidate ranking
  (`src/app_helpers.py:495`). The app knows the library's origin, so the gate
  lives next to the radio, with a message pointing at the Training tab. *My
  call.*

### Overlap flagging

A new function in `src/chain_pairing.py`, beside the other provenance helpers:

```python
def flag_training_overlap(pool, trained_receptors):
    """Add seen_in_training and beta_seen_in_training to a candidate pool."""
```

- `seen_in_training` — the exact (`cdr3`, `cdr3_alpha`) pair is in the
  training library. This is the receptor identity `paired_receptors` already
  uses to deduplicate, so "the same receptor" means the same thing here as it
  does there.
- `beta_seen_in_training` — only the β matched. **My call**, not something the
  user asked for: the β carries most of the model's signal, so a pool receptor
  whose β was trained on is the case most likely to produce a flattering score
  while still looking novel. One column would hide that difference.

Both default to `False` when the training receptors are empty or absent.

### What the table shows

Three provenance states, read off the existing `known_binder` plus the new
flags, reported as counts above the table before any ranking is read:

| State | Meaning |
|---|---|
| **known binder** | the pool source records this receptor against this exact pMHC |
| **seen in training** | it was in the library the model trained on — its score is memory |
| **novel** | neither; the actual candidates |

Both new flags also appear as columns in the table and in the CSV download.

### Pool recommendation

Chosen by the user over two alternatives: warning next to each source without
guidance, or relying only on the after-the-fact counts. Both leave the default
combination quietly producing a table that is 85% memory.

A new endpoint, `GET /api/v1/receptors/pool-sources`, returns one entry per
source in `SOURCES` with `paired=True`:

```
key, label, available, message        # from source_status
n_paired                              # scorable receptors in the source
n_novel, novel_fraction               # exact (β, α) pairs absent from MODELS["receptors"]
beta_novel_fraction                   # β chains absent from training
recommended                           # the highest novel_fraction among available sources
```

`available: false` entries carry their `source_status` message and no counts.
400 if no model is trained. Results come from the same per-key cache as the
pool loading, so the sources are read once per process.

The picker shows each source's novel fraction and marks the recommended one.
Every available source stays selectable — the user may have a reason to score
a pool the model has seen, and recall against a known set is a legitimate
sanity check. Nothing is blocked.

### UI

In the receptor section of the affinity tab (`app.py:2113`):

- A radio, "Candidate pool": **Training library** (default, current
  behaviour) or **Public database**.
- When Public: a `st.multiselect` over the `paired=True` sources, following
  the Training tab's picker (`app.py:769`) — `format_func` for labels, and an
  expander showing each source's `source_status` message so a source that
  needs downloading says so.
- Each option shows its novel fraction from `/pool-sources`, with the
  recommended source marked, so the picker itself says which pool is worth a
  scoring pass against the loaded model.
- Selected-but-missing sources get the same warning the Training tab gives,
  and the response's `pool_report` is surfaced after scoring.
- The caption above the table names the pool origin and the three counts.

### Tests

Following the existing per-module layout:

- `tests/test_chain_pairing.py` — `flag_training_overlap`: exact pair match,
  β-only match, no match, empty training set, missing columns.
- `tests/test_api_affinity.py` (or a new `tests/test_api_receptors.py`) — the
  pool-source path with source loading stubbed: unknown key, unpaired key,
  all-sources-failed, pool with no α, and the happy path asserting the
  provenance counts.
- The same file — `/pool-sources`: no model trained, an unavailable source
  carrying its message and no counts, and `recommended` landing on the
  highest novel fraction among available sources.

No test loads a real source file. The measurements in "What is actually on
disk" were taken once by hand and are recorded there; a test that reads
`data/vdjdb.tsv` would be slow and would fail on a machine that has not
downloaded it.

## What's left to the builder

- Whether the provenance counts read better as a caption or as
  `st.metric` columns.
- Exact wording of the warnings and the caption.
- Whether `tests/test_api_receptors.py` is worth splitting out or the existing
  affinity API test file is the right home.
- An uploaded-file pool, if it is wanted later, drops in as a third radio
  option plus approach A's row-passing for that branch only; nothing in this
  design needs to change to allow it.
