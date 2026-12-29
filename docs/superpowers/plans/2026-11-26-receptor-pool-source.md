# Receptor Pool Source Selector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the user rank receptor candidates from a chosen public database instead of only from the training library, with every row's training-overlap made visible and the most novel pool recommended before a scoring pass is spent.

**Architecture:** The request carries source keys, not rows; the API loads them itself with `load_selected_sources` (it already imports `src` and reads the same `data/`), caches each key-tuple per process, flags overlap against `MODELS["receptors"]`, and scores through the unchanged `receptors_for_pmhc` path. A separate read-only endpoint reports each source's novel fraction so the picker can recommend one.

**Tech Stack:** FastAPI + pydantic (`main_api.py`), pandas (`src/chain_pairing.py`, `src/library_sources.py`), Streamlit (`app.py`), pytest + `fastapi.testclient`.

**Spec:** `docs/superpowers/specs/2026-11-26-receptor-pool-source-design.md`

## Global Constraints

- Default behaviour is unchanged: `pool_sources` omitted or `None` pools from `MODELS["receptors"]`.
- Only sources with `paired=True` may be offered or accepted; a β-only source has nothing the paired α/β model can score.
- `data_dir` stays at the `"data"` default for both processes.
- Receptor identity is the `(cdr3, cdr3_alpha)` pair — the same subset `paired_receptors` deduplicates on.
- No test reads a real source file from `data/`. Source loading is stubbed.
- Nothing is blocked on low novelty: every available source stays selectable.

## Review Focus

Input classes the spec implies but which no task's happy path exercises. Each has its test assigned to the task that owns the code.

1. **`pool_sources: []`** — an empty list is ambiguous between "default pool" and "nothing selected". It must be a 400, not a silent fall-back to the training library. → Task 2.
2. **A selected source whose file is missing** — must be named in `pool_report`, never silently dropped from a multi-source pool. → Task 2.
3. **`MODELS["receptors"]` is `None` or empty** — a model trained before this change, or on a library with no paired rows. Overlap flags must come back `False`, not raise. → Task 1.
4. **The same receptor present in two selected sources** — must appear once in the ranking, not twice. → Task 2.
5. **A source that loads but carries no α chains** — must be a 400 naming the problem, not an empty table. → Task 2.

---

### Task 1: Training-overlap flags

**Files:**
- Modify: `src/chain_pairing.py` (add beside `attach_alpha`)
- Test: `tests/test_chain_pairing.py`

**Interfaces:**
- Consumes: `paired_receptors` (existing, same module).
- Produces: `flag_training_overlap(pool: pd.DataFrame, trained_receptors: pd.DataFrame | None) -> pd.DataFrame` — returns a copy of `pool` with two added boolean columns, `seen_in_training` and `beta_seen_in_training`. Task 2 calls this.

- [ ] **Step 1: Write the failing tests**

```python
def _trained():
    return pd.DataFrame({
        "cdr3": ["CASSYSLGYTF", "CASSLGETQYF"],
        "cdr3_alpha": ["CAVMDSNYQLIW", "CAVSTGFQKLVF"],
    })


def test_an_exact_receptor_from_training_is_flagged_both_ways():
    pool = pd.DataFrame({"cdr3": ["CASSYSLGYTF"],
                         "cdr3_alpha": ["CAVMDSNYQLIW"]})
    out = flag_training_overlap(pool, _trained())
    assert out["seen_in_training"].tolist() == [True]
    assert out["beta_seen_in_training"].tolist() == [True]


def test_a_trained_beta_with_a_new_alpha_is_flagged_on_the_beta_only():
    pool = pd.DataFrame({"cdr3": ["CASSYSLGYTF"],
                         "cdr3_alpha": ["CAVNEWALPHAF"]})
    out = flag_training_overlap(pool, _trained())
    assert out["seen_in_training"].tolist() == [False]
    assert out["beta_seen_in_training"].tolist() == [True]


def test_a_receptor_absent_from_training_is_flagged_neither_way():
    pool = pd.DataFrame({"cdr3": ["CASSNOVELQYF"],
                         "cdr3_alpha": ["CAVNOVELIW"]})
    out = flag_training_overlap(pool, _trained())
    assert not out["seen_in_training"].any()
    assert not out["beta_seen_in_training"].any()


@pytest.mark.parametrize("trained", [
    None,
    pd.DataFrame(columns=["cdr3", "cdr3_alpha"]),
    pd.DataFrame({"cdr3": ["CASSYSLGYTF"]}),          # no alpha column
])
def test_no_training_receptors_means_no_flags_rather_than_an_error(trained):
    pool = pd.DataFrame({"cdr3": ["CASSYSLGYTF"],
                         "cdr3_alpha": ["CAVMDSNYQLIW"]})
    out = flag_training_overlap(pool, trained)
    assert not out["seen_in_training"].any()
    assert not out["beta_seen_in_training"].any()


def test_the_pool_is_not_mutated():
    pool = pd.DataFrame({"cdr3": ["CASSYSLGYTF"],
                         "cdr3_alpha": ["CAVMDSNYQLIW"]})
    flag_training_overlap(pool, _trained())
    assert "seen_in_training" not in pool.columns
```

Add `flag_training_overlap` to the module's import block at the top of the test file.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_chain_pairing.py -q -k overlap_or_training`
Expected: FAIL — `ImportError: cannot import name 'flag_training_overlap'`

- [ ] **Step 3: Implement `flag_training_overlap(pool, trained_receptors)` in `src/chain_pairing.py`**

Compare on string-cast columns so a pool read from CSV and a library read from TSV match. The third parametrize case (a frame with no `cdr3_alpha`) must yield all-`False` rather than a `KeyError` — guard on the columns being present, the way `paired_receptors` does at `src/chain_pairing.py:60`.

Give it a docstring saying why two flags exist and not one: the β carries most of the model's signal, so a pool receptor whose β was trained on is the case most likely to score flatteringly while still looking novel.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_chain_pairing.py -q`
Expected: PASS, with the pre-existing tests in the file still passing.

- [ ] **Step 5: Commit**

```bash
git add src/chain_pairing.py tests/test_chain_pairing.py
git commit -m "feat: flag candidate receptors that were in the training library"
```

---

### Task 2: Pool from chosen public sources

**Files:**
- Modify: `main_api.py` — `ReceptorRequest` (line 123), `predict_receptors` (line 470), new module-level cache beside `MODELS` (line 43)
- Test: `tests/test_api_receptors.py` (create)

**Interfaces:**
- Consumes: `flag_training_overlap` from Task 1; `load_selected_sources`, `SOURCES_BY_KEY` from `src/library_sources.py`; `paired_receptors`, `receptors_for_pmhc` (existing).
- Produces:
  - `ReceptorRequest.pool_sources: Optional[List[str]] = None`
  - `_load_pool(keys: tuple[str, ...]) -> tuple[pd.DataFrame, list[dict]]` — the deduplicated paired-receptor pool for those keys and `load_selected_sources`'s per-source report. Cached per key-tuple in `_POOL_CACHE`. Task 3 calls this.
  - Response keys `pool_origin: str`, `pool_report: list[dict] | None`, `n_seen_in_training: int`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_api_receptors.py`. Follow `tests/test_api_affinity.py`'s fixture shape, but note its `_clear_registry` does **not** reset `"receptors"` — this file's fixture must, or pools leak between tests:

```python
@pytest.fixture(autouse=True)
def _clear_registry():
    main_api.MODELS.update({"clf": None, "aff": None, "aff_paired": None,
                            "receptors": None, "antigens": [], "metrics": {}})
    main_api._POOL_CACHE.clear()
    yield
```

Stub source loading rather than reading `data/`:

```python
@pytest.fixture
def fake_sources(monkeypatch):
    """Tests fill the returned dict with {key: frame} for the loader to serve."""
    tables = {}

    def _load(keys, data_dir="data"):
        frames = [tables[k] for k in keys if k in tables]
        report = [
            {"key": k, "label": k.upper(), "ok": k in tables,
             "message": "" if k in tables else "file not found",
             "rows": len(tables.get(k, [])), "paired": 0}
            for k in keys
        ]
        merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return merged, report

    monkeypatch.setattr(main_api, "load_selected_sources", _load)
    return tables
```

The stub matches the real `(library, report)` contract at `src/library_sources.py:255`. It concatenates where the real loader calls `merge_libraries`; that difference does not matter here, because the dedup Review Focus 4 asserts on comes from `paired_receptors` (`src/chain_pairing.py:68`), not from the merge.

Tests, with `_train(make_paired_library())` from `tests.test_models` + `tests.test_api_affinity`'s `_train` helper reused (import it, don't duplicate it):

```python
def test_omitting_pool_sources_keeps_the_training_library_pool()
    # pool_origin == "training library"; n_receptors_available matches MODELS["receptors"]

def test_a_chosen_source_supplies_the_pool_and_flags_training_overlap()
    # one pool receptor identical to a training row, one novel
    # -> n_seen_in_training == 1, the novel row carries seen_in_training False

def test_an_empty_pool_sources_list_is_refused()        # Review Focus 1
    # status_code == 400, detail names that no source was selected

def test_a_missing_source_file_is_named_in_the_report()  # Review Focus 2
    # two keys, one absent from `tables` -> 200, pool_report has ok False for it

def test_a_receptor_in_two_sources_is_scored_once()      # Review Focus 4
    # same (cdr3, cdr3_alpha) in both frames -> n_pool == 1

def test_a_source_with_no_alpha_chains_is_refused()      # Review Focus 5
    # frame with cdr3 but all-NaN cdr3_alpha -> 400 naming both chains

def test_an_unknown_key_is_refused()
def test_a_beta_only_source_key_is_refused()             # paired=False source
def test_all_sources_failing_to_load_is_refused()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_api_receptors.py -q`
Expected: FAIL — `AttributeError: module 'main_api' has no attribute '_POOL_CACHE'`

- [ ] **Step 3: Implement the pool path in `main_api.py`**

Add `_POOL_CACHE: dict[tuple[str, ...], tuple[pd.DataFrame, list[dict]]] = {}` beside `MODELS`, with a comment that 10x is ~10 MB and re-reading it per click makes the button feel broken.

Add `from src.library_sources import SOURCES_BY_KEY, load_selected_sources` to the import block, and `flag_training_overlap` to the existing `src.chain_pairing` import.

`_load_pool(keys)` returns `(pool, report)`: serve from `_POOL_CACHE` when present, else `load_selected_sources(keys)` → `paired_receptors(frame, require_genes=False)` → cache. Dedup comes free from `paired_receptors` (`src/chain_pairing.py:68`).

In `predict_receptors`, before the existing `receptors = MODELS["receptors"]` block, branch on `req.pool_sources is not None`:

- `[]` → 400, no source selected.
- unknown key, or `SOURCES_BY_KEY[key].paired` false → 400 naming the keys.
- `_load_pool(tuple(keys))`; pool empty → 400 distinguishing "every source failed to load" (nothing in the report is `ok`) from "no row carries both chains".
- `receptors = flag_training_overlap(pool, MODELS["receptors"])`.

Then the existing `receptors_for_pmhc` / scoring path runs unchanged. Add the two new flags to the `columns` list at `main_api.py:526` so they reach the table, and add `pool_origin`, `pool_report` and `n_seen_in_training` to the returned dict. `pool_origin` is `"training library"` or the source labels joined with `", "`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_api_receptors.py tests/test_api_affinity.py -q`
Expected: PASS. `test_api_affinity.py` must stay green — the default path is unchanged.

- [ ] **Step 5: Commit**

```bash
git add main_api.py tests/test_api_receptors.py
git commit -m "feat: pool receptor candidates from chosen public databases"
```

---

### Task 3: Pool-source recommender endpoint

**Files:**
- Modify: `main_api.py` (add after `predict_receptors`)
- Test: `tests/test_api_receptors.py`

**Interfaces:**
- Consumes: `_load_pool` from Task 2; `flag_training_overlap` from Task 1; `SOURCES`, `source_status` from `src/library_sources.py`.
- Produces: `GET /api/v1/receptors/pool-sources` → `{"sources": [...]}`, each entry carrying `key`, `label`, `available`, `message`, `n_paired`, `n_novel`, `novel_fraction`, `beta_novel_fraction`, `recommended`. Task 4 reads this.

- [ ] **Step 1: Write the failing tests**

```python
def test_pool_sources_needs_a_trained_model()
    # no model -> 400

def test_an_unavailable_source_carries_its_message_and_no_counts()
    # source_status stubbed False -> available False, message passed through,
    # n_paired is None

def test_the_most_novel_available_source_is_recommended()
    # two available sources, one wholly in training and one wholly novel
    # -> recommended True on the novel one only, novel_fraction 0.0 and 1.0

def test_only_paired_sources_are_listed()
```

Stub `main_api.source_status` alongside the existing `fake_sources` fixture.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_api_receptors.py -q -k pool_sources`
Expected: FAIL — 404, the route does not exist.

- [ ] **Step 3: Implement `GET /api/v1/receptors/pool-sources` in `main_api.py`**

400 when `MODELS["aff_paired"]` is `None`, matching `predict_receptors`'s existing guard at line 485.

For each `SOURCES` entry with `paired=True`: `source_status(source)` gives `available` and `message`. For an available source, `_load_pool((key,))` then `flag_training_overlap(..., MODELS["receptors"])`; `n_novel` counts rows where `seen_in_training` is false, and the two fractions are the novel share of exact pairs and of βs. An unavailable source gets `None` for every count.

`recommended` is `True` on the single available source with the highest `novel_fraction`, `False` elsewhere, and on nothing when no source is available. Break a tie by the larger `n_paired`, so the recommendation is stable rather than dependent on `SOURCES` order.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_api_receptors.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add main_api.py tests/test_api_receptors.py
git commit -m "feat: report and recommend candidate pool sources by novelty"
```

---

### Task 4: Pool selector in the affinity tab

**Files:**
- Modify: `app.py` — the receptor section, `app.py:2113`–`2196`
- Test: `tests/test_app_ui.py`

**Interfaces:**
- Consumes: `GET /api/v1/receptors/pool-sources` and `ReceptorRequest.pool_sources` from Tasks 2–3.
- Produces: no new module interface.

- [ ] **Step 1: Write the failing tests**

Follow the existing harness in `tests/test_app_ui.py` (it runs `app.py` against a mock Streamlit and inspects the recorded widgets). Two tests:

```python
def test_the_pool_radio_defaults_to_the_training_library()
    # the radio exists and its value is the training-library option

def test_synthetic_mode_disables_the_public_database_pool()
    # with a synthetic library the radio is disabled and a caption
    # points at the Training tab
```

Note: `tests/test_app_ui.py` has two failures on `main` unrelated to this work (`test_candidates_tab_survives_a_training_run`, `test_a_one_antigen_model_refuses_to_score_specificity`). They were failing before this branch; leave them alone and do not count them as regressions.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_app_ui.py -q -k pool`
Expected: FAIL — no radio recorded.

- [ ] **Step 3: Implement the selector in `app.py`**

In the `else` branch that currently starts at `app.py:2119`, above the existing `top_n` / `pool_size` columns:

- `st.radio("Candidate pool", ["Training library", "Public database"])`, defaulting to the first. Disable the public option and caption why when the library origin says synthetic — `load_data` already refuses this combination for candidate ranking (`src/app_helpers.py:495`), and scoring sequenced receptors against a model trained on generated strings reads as a result while being noise.
- When "Public database": `GET /api/v1/receptors/pool-sources`, then a `st.multiselect` over the available keys following the Training tab's picker at `app.py:769` — `format_func` for labels, an expander showing each source's `message`. Each option's label carries its novel fraction, and the recommended source is marked. Warn on a selected-but-unavailable source the way `app.py:791` does.
- Pass `pool_sources` on the POST only when the public pool is chosen.
- After scoring, surface `pool_origin`, `n_seen_in_training` and any not-`ok` rows of `pool_report` in the caption above the table, beside the existing known-binder counts. Add the two flag columns to the `display` rename map and the column list at `app.py:2186`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_app_ui.py -q`
Expected: the two new tests PASS; the two pre-existing failures named in Step 1 still fail and nothing else regresses.

- [ ] **Step 5: Run the whole suite**

Run: `python -m pytest tests/ -q`
Expected: PASS apart from the two pre-existing `test_app_ui.py` failures. The suite takes a few minutes.

- [ ] **Step 6: Commit**

```bash
git add app.py tests/test_app_ui.py
git commit -m "feat: choose the receptor candidate pool in the affinity tab"
```
