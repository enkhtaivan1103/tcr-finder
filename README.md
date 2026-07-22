# 🧬 TCR Sequence Finder

Ranks T-cell receptor clones from a patient repertoire by combining clonal
expansion with a predicted antigen specificity, and assembles the top
candidates into full-length DNA constructs for synthesis.

> **Research prototype.** The ranking is a triage heuristic for wet-lab
> follow-up, not a prediction of clinical efficacy. See
> [Interpreting the output](#interpreting-the-output) before acting on results.

## Architecture

A Streamlit client talks to a FastAPI backend that does the modelling work:

```
app.py  ──HTTP──▶  main_api.py  ──▶  src/
(UI, charts)       (REST API)        classifier, affinity, assembler
```

| Module | Role |
| --- | --- |
| `src/data_loader.py` | Downloads and merges VDJdb and McPAS-TCR |
| `src/preprocessor.py` | Validates residues, filters CDR3 length |
| `src/featurizer.py` | One-hot, BLOSUM62, physicochemical, or ESM-2 embeddings |
| `src/classifier.py` | Random forest predicting antigen specificity |
| `src/affinity_predictor.py` | TCR + peptide + HLA binding probability |
| `src/sequence_grouping.py` | Similarity-aware grouping for leak-free splits |
| `src/repertoire_analyzer.py` | Expansion index and candidate ranking |
| `src/tcr_assembler.py` | Full-length α–2A–β constructs via stitchr |
| `src/structure_predictor.py` | Predicts the entered TCR's 3D structure (TCRBuilder2) |
| `src/hla_data.py` | HLA class I pseudo-sequence lookup |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
stitchrdl -s human                 # one-time IMGT reference download
brew install hmmer                 # or: apt-get install hmmer (for anarci)
```

`stitchrdl` is required for DNA assembly. Without it the assembly endpoint
returns a 503 explaining what to run — it will not emit a placeholder sequence.

Structure prediction (the 3D view on the Affinity tab) needs a HMMER binary on
PATH for `anarci`; the TCRBuilder2 weights (~0.5 GB) download on first use. If
any of this is missing, the affinity score still works and the 3D view reports
that prediction is unavailable rather than failing.

Optionally build a real library (downloads ~35 MB):

```bash
python -m src.data_loader
```

## Running

Start the backend, then the UI, in two terminals:

```bash
uvicorn main_api:app --host 127.0.0.1 --port 8000 --reload
streamlit run app.py
```

Point the client at a different backend with `TCR_API_URL`.

There is also a headless pipeline:

```bash
python main.py --library data/processed_tcr_library.csv \
               --patient patient.csv --healthy healthy.csv
```

## Tests

```bash
pytest
```

Tests that need stitchr skip automatically when its reference data is absent.

## Interpreting the output

Public TCR data makes it easy to produce metrics that look excellent and mean
nothing. The app reports several guards alongside every score; read them.

**Accuracy vs. the majority baseline.** VDJdb is dominated by a handful of
epitopes — one epitope can be over 99% of a filtered library. Accuracy is shown
next to the accuracy of always guessing the most common antigen, and macro F1 is
usually the honest headline number.

**Grouped train/test splits.** Related sequences are kept on the same side of
the split so the model cannot be scored on near-copies of its training data.
`cdr3` groups identical sequences; `similarity` also groups sequences within one
edit, falling back automatically when single-linkage chaining collapses the
repertoire into one component.

**How affinity negatives were made.** Non-binders are synthesised, and the
method determines whether the score means anything:

- Peptide and HLA always move together. Reassigning the peptide alone creates
  peptide–HLA pairs that never occur in nature, and the model learns to spot
  those instead of learning about TCRs.
- `peptide_shortcut_auc` reports how much of the label is recoverable from the
  peptide alone. It should be near 0.5.
- `tcr_only_auc` reports whether the CDR3 alone separates the classes without
  any peptide context. Binding cannot be decided that way, so a high value means
  the negatives are a different population — randomly generated CDR3s do this —
  and the headline AUC is measuring that, not binding. Above 0.9 the app says so.

Supply a real background repertoire (the app passes the healthy donor set) for
sound negatives. Shuffling within the library is unreliable when one epitope
dominates it, because essentially every TCR in such a library is a binder.

**Unknown HLA alleles are rejected, not defaulted.** Pseudo-sequences are
derived from the IPD-IMGT/HLA protein alignments; an unrecognised or class II
allele raises rather than silently substituting a common allele's groove.

**The 3D view is a real prediction of the entered TCR.** TCRBuilder2
(ImmuneBuilder) models the α and β variable domains from the entered V/J genes
and CDR3 loops, refined with OpenMM — changing the TCR changes the structure.
It models the receptor only: the peptide and HLA are not included and no
TCR–pMHC docking is performed, so it is not a structure of the ternary complex.
Requires the `ImmuneBuilder`/`anarci`/`openmm`/`pdbfixer` stack and a HMMER
binary; the app falls back to reporting unavailability if they are absent.

**Mock data mode** generates random strings with a motif inserted. It exercises
the interface; it does not reproduce real repertoire statistics, and models
trained on it say nothing about real performance.

## Known limitations

- The specificity model uses CDR3β only, though the library carries α-chain
  columns.
- Mean-pooled ESM-2 embeddings discard positional information that determines
  contact residues.
- Trained models live in backend process memory: they are lost on restart and
  shared across all clients.
- Training data is sent as JSON in the request body, which is slow for large
  libraries.
- No cross-reactivity screening against the self-peptidome. Off-target
  recognition is the main clinical safety risk for engineered TCRs and is not
  assessed here.

## Deployment

Both processes must run. Streamlit Community Cloud hosts only the client, so
the backend needs separate hosting with `TCR_API_URL` pointed at it.
