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
| `src/data_loader.py` | Downloads and merges VDJdb and McPAS-TCR, pairing α to β |
| `src/library_sources.py` | Registry of public datasets the library can be built from |
| `src/preprocessor.py` | Validates residues, filters CDR3 length |
| `src/featurizer.py` | One-hot, BLOSUM62, physicochemical, or ESM-2 embeddings |
| `src/germline.py` | CDR1/CDR2 for a V gene, and whether they were observed or germline |
| `src/classifier.py` | Random forest predicting antigen specificity, with an optional rejection class so the probabilities are open-set |
| `src/affinity_predictor.py` | TCR + peptide + HLA binding probability, β-only or paired α/β |
| `src/chain_pairing.py` | Recovers the observed α for a β; retrieves whole receptors |
| `src/sequence_grouping.py` | Similarity-aware grouping for leak-free splits |
| `src/repertoire_analyzer.py` | Expansion index, its Fisher/BH significance, and candidate ranking |
| `src/repertoire_simulator.py` | Non-binder CDR3α and CDR3β drawn from V(D)J recombination models (OLGA) |
| `src/tcr_assembler.py` | Full-length α–2A–β constructs via stitchr |
| `src/construct_qc.py` | What a synthesis vendor rejects: windowed GC, homopolymers, repeats, sites |
| `src/codon_recode.py` | Synonymous recoding to clear those, protein held identical |
| `src/structure_predictor.py` | Predicts the entered TCR's 3D structure (TCRBuilder2) |
| `src/complex_builder.py` | Places that TCR on a template peptide–MHC |
| `src/interface_analysis.py` | Contacts and buried area per CDR loop, and the ranked residue-residue interactions, against the peptide |
| `src/docking.py` | Refines that pose against a force field and scores the interface |
| `src/structure_view.py` | The 3Dmol scene: CDR loops by IMGT number, styles, legend |
| `src/theme.py` | Light and dark palettes for everything Streamlit does not theme |
| `src/hla_data.py` | HLA class I pseudo-sequence lookup |
| `src/pmhc_binding.py` | Whether an allele presents a peptide at all (MHCflurry 2.0) |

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

Build the real library (downloads ~35 MB) so the app can train on it:

```bash
python -m src.data_loader
```

This writes `data/processed_tcr_library.csv` from VDJdb and McPAS-TCR. Without
it the app still runs, but only the synthetic library is selectable.

### Adding more public datasets

VDJdb is the only source with a machine-readable release, so it is the only one
that downloads itself. The rest sit behind a Shiny app, an export form or a
licence click — drop the file into `data/` and the sidebar picks it up. Choose
**Real database → Public databases (choose sources)** to merge whichever are
present:

| Source | File to place | Where to get it |
| --- | --- | --- |
| VDJdb | `data/vdjdb.tsv` | automatic |
| McPAS-TCR | `data/mcpas.csv` | [friedmanlab.weizmann.ac.il/McPAS-TCR](https://friedmanlab.weizmann.ac.il/McPAS-TCR/) — the old direct link is dead; use the site's download control |
| 10x Genomics dextramer | `data/10x_tcr.csv` | [10xgenomics.com/datasets](https://www.10xgenomics.com/datasets) — the largest public source of *paired* α/β |
| IEDB receptor export | `data/iedb_receptors.csv` | [iedb.org](https://www.iedb.org/) receptor browser, export as CSV |
| Your own AIRR/lab data | `data/airr_library.csv` | the only route to an antigen the public sets do not cover |

Column names are matched flexibly (`src/library_sources.py` declares the
candidates per source). A file whose headers do not match fails with the
columns it *does* have rather than being mapped onto the wrong ones — for a TCR
library a silent mismatch means α chains in the β column, which nothing
downstream would catch. A selected source that is missing is reported by name;
it is never quietly dropped from the merge.

**What the public data does and does not cover.** It is overwhelmingly viral.
Measured on the current build:

| antigen | distinct β | paired α/β | largest binder family |
| --- | --- | --- | --- |
| pp65 (CMV) | 14,004 | 5,720 | |
| IE1 (CMV) | 12,780 | 10,203 | |
| MLANA | 1,554 | 375 | 0.04 |
| NY-ESO-1 | 29,738 | 40 | **0.67** |
| WT1 / KRAS | 29 / 26 | 29 / 21 | |
| MAGE-A4 | **1** | 1 | |

NY-ESO-1 looks abundant but two thirds of its binders are one mutational family
— a variant scan of 1G4, not a repertoire — so a model trained on it scores
near 1.0 while having learned that family. MAGE-A4, HER2, gp100 and PRAME are
effectively absent. For a therapeutic cancer target other than MART-1/MLANA, no
amount of downloading fixes this; the data has to be yours.

## Running

Start the backend, then the UI, in two terminals:

```bash
uvicorn main_api:app --host 127.0.0.1 --port 8000 --reload
streamlit run app.py
```

Point the client at a different backend with `TCR_API_URL`.

### Appearance

The UI ships in both light and dark. Pick one from the ⋮ menu in the top right
— System (the default) follows the operating system, or force Light or Dark.
Streamlit themes its own widgets from the `[theme.light]` and `[theme.dark]`
sections of `.streamlit/config.toml`; the rest of the palette — the custom CSS,
the 3D viewer's canvas, its legend and the footprint chart — comes from
`src/theme.py` and `src/structure_view.py`. Colours are defined in both
appearances in all four places, so changing one means changing its counterpart;
`tests/test_theme.py` fails if the config and the palettes disagree.

There is also a headless pipeline:

```bash
python main.py --library data/processed_tcr_library.csv \
               --patient patient.csv --healthy healthy.csv \
               --background healthy.csv       # rejection class; see below
```

`--background` takes a CSV with a `cdr3` column of sequences not known to bind
any trained antigen. Without it the specificity score is closed-set — see
[Interpreting the output](#interpreting-the-output). `--min-count` and `--fdr`
control the expansion test.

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

**Sequences are padded in the middle, not on the right.** A CDR3's two ends are
germline — the V-side cysteine and the J-side F — while the length varies in
the hypervariable middle. Padding on the right would put those anchors in a
different column for every length, and the forests downstream split one column
at a time, so no column would mean the same thing across the library. The pad
is split instead, which pins both anchors and makes an over-length CDR3 (the
library admits 25 residues, the chain block holds 20) lose middle residues
rather than its J anchor.

Measured on the local library the effect is small, because 81% of CDR3s are
13–16 residues and 82% of peptides are 9-mers, so right-padding was never
displacing the anchors far: the affinity model gains ROC-AUC 0.863 → 0.866 with
`context_gain` +0.342 → +0.352, and the specificity classifier moves within
seed noise. It is corrected because it is wrong, not because it was costly.

**How affinity negatives were made.** Non-binders are synthesised, and the
method determines whether the score means anything:

- Peptide and HLA always move together. Reassigning the peptide alone creates
  peptide–HLA pairs that never occur in nature, and the model learns to spot
  those instead of learning about TCRs.
- `peptide_shortcut_auc` reports how much of the label is recoverable from the
  peptide alone. It should be near 0.5.
- `tcr_only_auc` reports whether the CDR3 alone separates the classes without
  any peptide context. Binding cannot be decided that way, so a high value means
  binders and non-binders are two different populations and the headline AUC is
  measuring that, not binding. Above 0.9 the app says so.
- `positive_family_fraction` reports the share of the binders sitting in one
  cluster of sequences within a single substitution of each other. This decides
  which half of a high `tcr_only_auc` is at fault. Above 0.5 the binders are a
  mutational scan of one receptor rather than a repertoire — VDJdb's NY-ESO-1
  entries are 67% one such family — and no choice of non-binders can repair
  that, so the app names the binders instead of blaming the background.

Non-binders are taken from the best source available, in this order:

1. **A sequenced healthy repertoire**, when one has been uploaded. Real donor
   data always wins.
2. **OLGA-simulated CDR3s** — sampled from a model of V(D)J recombination, so
   they carry real germline V and J ends and realistic junctions. Unlimited, so
   one distinct negative can be drawn per positive rather than recycling a small
   pool, and unlike the option below they are not TCRs selected for binding
   something else. The paired model also gets simulated α chains (OLGA's `VJ`
   model — the α locus has no D segment); they are drawn independently of the β
   chains, so each is a plausible chain but the pairing is not a real cell.
3. **The library's own TCRs for the antigens not being trained on** — real
   sequences, used when OLGA is not installed.
4. **Shuffling within the library**, the last resort. Unreliable when one
   epitope dominates, because essentially every TCR in such a library is a
   binder; with a single peptide it cannot produce non-binders at all, and
   training refuses rather than proceeding.

Nothing generated by the synthetic library is ever used as a background:
random strings are separable from real CDR3s on sight, which is the artifact
`tcr_only_auc` exists to catch. Note what OLGA supplies here and only here —
sequences. It no longer produces repertoires, because it does not model clonal
abundance and the counts it invented were what candidate ranking read.

**Specificity is open-set, or it is conditional.** Trained on
epitope-labelled rows alone, the classifier's classes are exhaustive:
`predict_proba` spreads a total of 1.0 across the trained antigens, so every
sequence scored — a germline-looking CDR3, a clone that binds something outside
the panel, a receptor that binds nothing — comes back with a confident
`best_antigen`. That number answers *which of these antigens, assuming one of
them*, and candidate ranking is asking *does this clone bind any of them*.

So the classifier takes a rejection class: background CDR3s (a healthy
repertoire, OLGA recombinants, or the library's other antigens) enter training
as `none of the trained antigens`. Probability mass can then leave the antigens,
`specificity_score` becomes a score a non-binder can fail, and `p_background`
reports the mass withheld. Two numbers describe the cost and benefit:
`background_recall` is the share of held-out background the model rejects, and
`antigen_reject_rate` the share of real binders it throws away. `macro_f1` is
reported beside `antigen_macro_f1`, because binder-versus-background is usually
the easiest class in the problem and lifts the average without saying anything
about telling antigens apart.

Without a background the model still trains and is marked closed-set
(`metrics["open_set"] is False`); the app and the CLI both say that its score is
conditional. A sequence trained as background is also memorised as background,
so callers withhold what they intend to score — the app subtracts the patient's
own clones from the rejection class before sending it.

**One antigen trains a binder model, not a specificity model.** Selecting a
single antigen *with no background* leaves the specificity classifier with
nothing to tell apart: it returns probability 1.0 for every sequence and cannot
be evaluated. The app says so before training, leaves the specificity and
effectiveness columns empty rather than filling them with that 1.0, and ranks
candidates on expansion alone. One antigen *with* a background is a different
case — binder versus non-binder, a weaker question than "which antigen" but a
real one — so it trains and is evaluated normally. The affinity model is
unaffected either way.

**Expansion carries a test, not just a ratio.** `expansion_index` is patient
frequency over healthy frequency, floored at one baseline read. It is an effect
size, and on its own it cannot tell a clone seen 2,000 times from one seen
twice: both divide by the same floor. Each clone therefore also gets a one-sided
Fisher exact test of its reads against the rest of its own repertoire in both
donors, Benjamini-Hochberg corrected across the clones tested (`expansion_p`,
`expansion_q`, `expansion_significant`). Clones below `min_count` patient reads
are reported with `expansion_tested = False` and not tested — a singleton cannot
reach significance at any depth, and testing it only costs the other clones FDR
power. Exact tests are affordable on a real repertoire because the 2x2 tables
are memoised by count pair, and most clones sit at a handful of reads.

A shallow baseline is the usual reason nothing comes out significant: absence
from a 20,000-read healthy sample is weak evidence, absence from a
2,000,000-read one is strong, and the index does not change with depth while the
q-value does. That is why both are reported. One baseline is also one donor —
nothing here estimates between-donor variance, so the q-value is conditional on
that comparison being the right one.

**`effectiveness_score` is an ordering, not a quantity.** It is the geometric
mean of two percentile ranks within the run — expansion evidence and
specificity — and replaced `log1p(expansion_index) * specificity`, which
multiplied a read-count ratio by a probability. That product had no units, no
calibration and no exchange rate between its halves, so the gap between two
clones invited a reading it could not support. Percentile ranks carry the same
information (an ordering) without the implied arithmetic, and the geometric mean
keeps one half from carrying the ranking alone. A percentile is relative to the
clones it was computed over, so the score is comparable within one run and
meaningless across two. Untested clones take evidence percentile 0 — no
evidence, rather than a weak result.

**Unknown HLA alleles are rejected, not defaulted.** Pseudo-sequences are
derived from the IPD-IMGT/HLA protein alignments; an unrecognised or class II
allele raises rather than silently substituting a common allele's groove.

**Predicting both chains for a pMHC.** "Which TCR recognises this peptide?"
should be answered with a receptor, not half of one. The Affinity tab's
*Receptors predicted for this pMHC* section scores complete α/β receptors from
the library with the paired model and ranks them, returning CDR3β, CDR3α and
the V/J genes of both chains — enough to fold or order the clone.

The α chain is **retrieved, never generated**, and the reason is a measurement.
In the local library:

| | |
| --- | --- |
| Paired βs mapping to exactly one α | 99.1% |
| β-only clones with an exact β match in the paired subset | 1.7% |
| β pairs within one edit that share an α | **0.04%** (7 of 18,280) |

The first row says an observed pairing is unambiguous. The third says a
*similar* β tells you nothing about the α — so nearest-neighbour α inference is
noise wearing the costume of a prediction, and no code path here produces one.
That leaves two honest sources: the single-cell record for that exact β, and
retrieval of receptors that already have both chains. Candidate ranking uses
the first (an `alpha_source` column marks each clone `observed` or `unknown`);
receptor prediction uses the second.

Receptors the library already records against the requested peptide are marked
**known binders**. They were in the training set, so their rank measures
whether the scoring works rather than predicting anything, and the results
table says so instead of letting memorised rows read as discoveries.

**Two affinity models, and the app says which one answered.** Binding is scored
by one of two random forests, trained side by side on the same run:

| | β-only | paired α/β |
| --- | --- | --- |
| feature vector | `[CDR3β \| peptide \| HLA]` | `[CDR3β \| CDR3α \| peptide \| HLA]` |
| trained on | every row of the selected antigens | only rows with an α chain |
| can score | any clone | clones whose α is known |

CDR3α contacts roughly half the peptide, so the β-only model is blind to it —
but only a minority of clones have an α on record, so it cannot simply be
replaced. Both are kept. Entering an α chain on the Affinity tab routes the
score to the paired model; leaving it blank uses the β-only one, and the result
is labelled either way. On a two-antigen slice of VDJdb (MLANA, BZLF1) the
β-only model trains on ~2,000 rows for ROC-AUC ≈ 0.81 and the paired model on
~700 for ≈ 0.82 — **not** a like-for-like comparison, since the two are scored
on different rows, which is why the app reports them separately rather than
picking a winner.

The paired model inherits every diagnostic described above, and `tcr_only_auc`
does extra work for it: OLGA-simulated backgrounds draw the α and β chains
independently, which is not how a cell pairs them, so a model can separate
binders from non-binders on pairing statistics alone. When that happens the
warning names it. A background of sequenced paired clones removes it.

**CDR1 and CDR2, and who they belong to.** CDR3 is one loop of six. CDR1 and
CDR2 lie over the MHC helices and are germline-encoded — they follow from the V
gene, which the local library records for 99.5% of its β chains and 98% of its
paired receptors. Passing `use_loops=True` appends them to each chain block, so
the receptor becomes `[CDR3 | CDR1 | CDR2]` per chain instead of CDR3 alone. On
a two-antigen slice (MLANA, BZLF1) the β-only model goes ROC-AUC 0.742 → 0.788
with `context_gain` +0.166 → +0.182, and the paired model 0.836 → 0.933 with
`context_gain` +0.183 → +0.232 — though the paired figure is **not** like-for-
like, because rows with no `v_alpha` are dropped and it is scored on 10% fewer
rows. The β-only comparison loses 15 rows of 3,165 and is close to one.

The reason `src/germline.py` reports where each loop came from, rather than
just returning it, is a receptor pair this project cares about. PDB 6D78 and
6DKP are engineered DMF5 variants with different affinities that differ by one
residue, α-Y50A, sitting in CDR2:

| | CDR1α | CDR2α | V gene |
| --- | --- | --- | --- |
| 3QDJ DMF5 wild-type | **D**RGSQS | **IY**SNGD | TRAV12-2\*01 |
| 6D78 DMF5 αD26Y/βL98W | **Y**RGSQS | IYSNGD | TRAV12-2\*01 |
| 6DKP DMF5 αD26Y/αY50A/βL98W | YRGSQS | I**A**SNGD | TRAV12-2\*01 |

All three carry the same V gene, so a germline lookup returns DRGSQS/IYSNGD for
every one of them. Germline is the right answer for a database row whose only
record is a gene call, and the wrong answer for exactly the engineered
receptors a maturation campaign ranks. So observed loops win where a full
V-domain sequence exists — `scripts/fetch_structures.py` reads them off the
crystal structures with ANARCI — germline fills in otherwise, and
`loop_source_counts` in the metrics says how many rows got which.
`tests/test_germline.py` asserts that 6D78 and 6DKP featurise identically
without the loops and differently with them.

An ambiguous V call (`TRBV12-3*01,TRBV12-4*01`) resolves to nothing rather than
to one of its candidates, and a row whose loops cannot be established is
dropped and counted, never given a default loop. A background repertoire has to
carry V genes to train a loop model; OLGA's helper returns CDR3s only, and the
error says so instead of failing later.

**Presentation is a different question from recognition, and it comes
first.** Every model above scores a TCR against a peptide–MHC. The *pMHC
Presentation* tab scores the peptide against the MHC: whether the allele puts
that peptide on the surface at all. A confident affinity score for a pMHC the
allele does not display is a number about a complex that never forms, so the
Affinity tab now runs the check beside the TCR score and says so when the
target is not presented.

Three numbers are reported and they are not interchangeable. **Affinity in nM**
is what people quote and the weakest guide to what is displayed. **Percentile
rank** is comparable between alleles where nM is not — 100 nM is good on one
groove and mediocre on another — so the strong (≤0.5%) and weak (≤2%) calls are
made on rank. **Presentation score** combines binding with antigen processing
and is the best single estimate of what reaches the surface.

The reason to trust it on an unknown peptide is that it reproduces known
answers on the project's own targets, from sequence alone:

| peptide | nM | presentation | |
| --- | --- | --- | --- |
| `ELAGIGILTV` | 83.6 | 0.913 | MART-1 A27L — **45× stronger** than its natural parent |
| `EAAGIGILTV` | 3,740.2 | 0.388 | the natural decamer |
| `SLLMWITQV` | 12.3 | 0.990 | NY-ESO-1 9V — **27× stronger** than native |
| `SLLMWITQC` | 332.1 | 0.216 | the native 9C |
| `GVYDGREHTV` | 51.1 | 0.964 | MAGE-A4, afami-cel's target |
| `NLVPMVATV` | 16.6 | 0.970 | CMV pp65, positive control |
| `KKKKKKKKK` | 30,012.6 | 0.004 | negative control |

Both analogues were engineered to sit better in the A\*02:01 groove and both
come out that way here, which is a check the predictor could have failed.

**It is a gate and a data-quality check, never a model feature.** The Training
tab offers a presentation audit of the selected antigens' peptide–HLA pairs: a
row asserting that a TCR binds peptide X on allele Y, where Y is not predicted
to present X, is more likely a mis-annotation than a discovery. But the
presentation score is deliberately *not* fed to the affinity model. It is
constant for a given peptide–HLA pair, so within one peptide it separates
nothing and across peptides it can only tell the model which epitope it is
looking at — which is exactly the shortcut `peptide_shortcut_auc` exists to
detect. Adding it would raise every headline number while making the model
worse at its actual job.

Unusable pairs are named, not coerced: a class II allele is not swapped for a
class I one, an unsupported allele is not replaced by a common one, and an
over-length peptide is not trimmed. Each row keeps its place with a `problem`
column saying why it could not be scored.

**A construct is more than a correct reading frame.** The assembler emits
Kozak + α + 2A + β + stop from real IMGT germline, which translates. Three
things decide whether it also *works*, and each is now a choice rather than an
unstated default.

*Constant regions.* A TCR transduced into a T cell meets that cell's own α and
β, and the four chains pair every way. Two of those pairings are receptors
nobody characterised, and every one of them is surface expression the intended
clone did not get. `constant_preset` selects the countermeasure:

| preset | what it splices on | cost |
| --- | --- | --- |
| `human` | germline TRAC / TRBC1-2 | mispairs — this is the default only because it always was |
| `human_cys` | an extra cysteine in each constant domain | none obvious; the added disulfide is one the endogenous chains cannot join |
| `murine` | mTRAC / mTRBC2 | a xenogeneic sequence, which can itself be immunogenic |
| `murine_cys` | both | both |

The cysteine position is anchored on a **motif, not an index**, and the reason
is a measurement. The modification is quoted everywhere as "TRAC T48C / TRBC
S57C". In the constant region stitchr actually emits, the β serine is at 57 as
advertised — and the α threonine is at **47**, with a valine at 48. An index
copied from a paper substitutes the wrong residue, and the result is a
construct that looks correct, orders correctly, expresses, and has no extra
disulfide. So the site is located by a unique flanking motif, the residue it
lands on is checked before anything is written, and
`tests/test_tcr_assembler.py` re-derives the constant region from whatever
reference is installed and fails if either the motif or the residue moves.

*Codon usage does less than its name suggests.* stitchr's `-cu` is now plumbed
through to the API and the UI, one table per chain — but it only sets how the
**CDR3 junction** is back-translated. V, J and constant segments are spliced in
as germline nucleotide sequence whatever table is chosen. Measured on a real
construct, switching tables moves overall GC by 0.001 and changes no GC window
and no repeat. It is exposed because it controls the junction codons, not
because it optimises anything.

*Recoding is the thing that does.* `recode=True` rewrites codons synonymously
to pull local GC back into band, break direct repeats, and remove the
backbone's restriction sites. The protein is re-translated and compared
afterwards rather than assumed — a silent amino-acid substitution in a sequence
headed for synthesis is the worst failure available here and would be invisible
in a nucleotide diff. On the reference construct it clears every vendor
objection by changing **6 of 607 codons**. It is off by default because a
recoded construct is no longer germline, and anyone comparing it against a
reference or a sequencing read needs that to have been a decision.

*QC now separates two questions.* `reading_frame_ok` is whether the construct
translates — frame, internal stops, start codon. `manufacturable` is whether a
vendor would make it and whether it survives a lentivirus: GC in 50 and 100 bp
windows (a construct can sit at a comfortable 53% overall and carry a 72 nt
stretch at 76%), homopolymer runs, G-quadruplex *motifs* rather than any run of
four Gs, and the longest exact direct repeat. Restriction sites are always
reported and only count as failures once you name the enzymes your backbone
uses — a 1.8 kb natural sequence contains several common sites and none of them
matter until a vector is chosen.

*The leader is checked, not assumed.* stitchr emits the V gene's signal peptide
unless `-nl` is passed, and it is never passed — verified by translating the
output, not by trusting the flag. Without a signal peptide the chain is
translated into the cytosol and never reaches the surface, so the construct
would express and present nothing, and no other check here would catch it.
Assembly refuses rather than returning such a chain.

**The α chain is never invented.** A receptor is two chains, and both the 3D
structure and the synthesis construct need the α chain — CDR3α forms roughly
half the peptide-binding surface. VDJdb records both chains only for clones that
were sequenced as pairs, marked in the library's `chain_pairing` column:

| | rows in the local library |
| --- | --- |
| `paired` — α and β from the same cell | ~30,100 |
| `beta-only` — the partner chain was never sequenced | ~65,100 |

Where the α is known it is filled in from the library. Where it is not, the
fields stay **empty** and the Predict Structure button and DNA assembly are
disabled with an explanation, rather than falling back to a reference α. That
fallback used to exist: every structure was folded against `CAVMDSNYQLIW`, so
the model on screen was a receptor nobody had sequenced, presented as the
entered one. Ambiguous V/J assignments (VDJdb records candidate sets) are
treated the same way — unknown, not a coin flip, because stitchr will splice
whichever germline it is handed into a sequence meant for synthesis.

Bulk TCR-seq reads one chain per cell, so a β-only clone is not a data-quality
failure; it is what most sequencing produces. Such a clone can still be ranked
and scored — those steps use β alone — but it cannot be folded or ordered until
its α chain is known.

**The 3D view is a real prediction of the entered TCR.** TCRBuilder2
(ImmuneBuilder) models the α and β variable domains from the entered V/J genes
and CDR3 loops, refined with OpenMM — changing the TCR changes the structure.
Requires the `ImmuneBuilder`/`anarci`/`openmm`/`pdbfixer` stack and a HMMER
binary; the app falls back to reporting unavailability if they are absent.

**The peptide–MHC around it is borrowed, not predicted.** Ticking *Show the
peptide–MHC as well* adds the pMHC by superposing a solved TCR–pMHC complex's
receptor onto the predicted one and carrying its MHC, β2m and peptide across.
Each part of the resulting model has a different status, and the UI labels
them:

- *TCR α/β* — predicted from the entered sequence.
- *MHC and β2m* — experimental coordinates from the template.
- *Peptide* — experimental when a template carries that exact peptide,
  otherwise the requested sequence threaded onto the template's peptide
  backbone with **side chains omitted** rather than invented.
- *The pose* — copied from the template. No docking is performed.

The consequence worth internalising: the model looks like a bound complex no
matter what you type, because the geometry comes from a complex that was bound.
It is not evidence of binding — that is the affinity score's job. Held out
against solved complexes (rebuilding each from a different template), the
borrowed pose reproduces the true peptide position to about 3–7 Å when the
template's TCR is unrelated to the query, and to ~1.5 Å when the template
happens to contain the same receptor. The interface is placed rigidly and never
minimised, so the reported steric-clash count is usually non-zero; the reported
template TCR identity tells you which regime you are in.

Templates are matched on the **groove**, not the allele name: the requested
allele's 34-residue pseudo-sequence must equal the template's, so any of the
hundreds of alleles sharing a groove is served by it. An allele with no
matching groove, or a peptide length no template carries, is refused — the TCR
is still shown alone rather than being placed on the wrong MHC. Templates
download from RCSB on first use and are cached under `data/structure_templates/`.
Coverage is currently HLA-A\*01:01, A\*02:01, A\*11:01, A\*24:02, B\*07:02,
B\*08:01, B\*27:05, B\*35:01, B\*35:08, B\*37:01 and B\*44:05, with 9-, 10-, 11-
and 13-residue peptides depending on the allele.

**Comparing CDR3α and CDR3β against the peptide — in contacts, not in
kcal/mol.** Under the 3D view, *How each chain reads the peptide* measures the
assembled complex: heavy-atom contacts within 4.5 Å, the peptide surface each
chain buries, and a per-position split showing which chain sits over which
residue. It answers "does this receptor read this peptide mostly with α or
mostly with β, and where" with a number.

Every quantity is geometric. **On the copied pose, no interaction energy or
force is reported, and that is deliberate** — refine the pose (below) and one
becomes available. The TCR and the pMHC are placed rigidly by superposition
and never minimised against each other, so the interface keeps atom pairs
closer than van der Waals contact — the steric-clash count above it is
routinely non-zero. A Lennard-Jones or Poisson–Boltzmann term evaluated on that
geometry is dominated by those overlaps: it would swing by hundreds of kcal/mol
on collisions that are an artefact of the placement, and would rank receptors
by how badly the rigid superposition happened to collide rather than by how
well they bind. Contact counts degrade gracefully where an energy does not — a
clashing pair is still a contact — so the numbers stop at counts and areas
until the geometry is fixed. For a binding estimate, the affinity score is the
thing that was trained on measured binders.

Hydrogen bonds and salt bridges are counted on distance alone (donor–acceptor
heavy atoms within 3.5 Å; opposite charges within 4 Å) and are labelled
**potential**: there are no usable hydrogens at the interface and no
minimisation, so no angular criterion is applied.

**Which residue against which residue.** *The interactions carrying this
interface* groups those atom pairs by the two residues they join and ranks the
residue pairs, so the interface is a dozen named rows instead of four hundred
atom contacts. On 1OGA's own crystal structure the top row reads
`α Q96 · p4 G — hydrogen bond, 3.16 Å`, and the second `β Q52 · p6 V —
hydrogen bond, 2.97 Å`; a predicted receptor is IMGT-numbered, so its rows name
the loop as well (`CDR3β …`). The same ranking can be drawn on the model
itself: **Key interactions**, in the viewer's contact
controls, draws the top ten as labelled dashed lines between the two residues,
with the five strongest carrying the label. Every interaction overlay is
dashed — an atom contact, a potential hydrogen bond and a key interaction are
told apart by weight and dash pattern, not by being solid, because none of them
is a bond and a solid stick between two atoms is how a viewer draws one that
is. A
salt bridge counts as 4 atom contacts and a potential hydrogen bond as 2, a
stated convention rather than a fit to data, which is why every term of the
score sits in the table beside it. The score is not an energy, and buried area
is reported next to each row as context rather than scored — two TCR residues
over one peptide residue would each be credited with all of it.

⚠️ **These named pairs are the least transferable numbers the app reports.**
The same validation run, rebuilding each solved complex on an unrelated
template, recovers on average **1.2 of the crystal structure's top five
pairs**, and none at all in 7 of 18 trials — against 16/18 for which chain
leads. On the receptor's own template the ranking is exact; between the two
lies everything. The chain-level comparison is what survives a borrowed pose;
a named residue is a hypothesis to check against a solved structure, and the
app says so under the table.

*What the comparison is worth.* `scripts/validate_interface_analysis.py`
rebuilds each solved template on every other template sharing its groove and
peptide length, then compares the result with the crystal structure's own
interface:

| | |
| --- | --- |
| Leading chain recovered, by buried area | 14/18 |
| Leading chain recovered, by contact count | 16/18 |
| Top-5 residue pairs recovered, per rebuild | 1.2 of 5 (24%) |
| Solved complexes where the two measures disagree with each other | 4/18 |

So the *ranking* — which chain does more of the reading — survives a borrowed
pose about eight times in ten. The magnitudes do not: rebuilt on a template
with an unrelated receptor (35–55% identity), buried areas are often under half
the true value and occasionally zero, which would read as "this chain does not
touch the peptide" when the crystal structure says it buries 90 Å². The app
warns below 70% template identity for exactly this reason.

Because buried area and contact count disagree on 4 of the 18 solved complexes,
a dominant chain is named **only when both measures agree**. When they split,
the app says so and reports each rather than picking the flattering one.

Two further caveats travel with the numbers:

- A **threaded peptide has no side chains** — side chains are most of a
  peptide's exposed surface, so every contact it can make is a backbone
  contact and the α/β split is a backbone-only comparison. The app says so
  outright when the peptide was threaded.
- Loops are located by IMGT residue number, which is what TCRBuilder2 writes.
  The numbering is verified against the scheme's own anchors (C23, W41, C104,
  F/W118) before any loop is named; a chain numbered otherwise gets per-chain
  totals and an explicit refusal of the per-loop breakdown, rather than the
  label "CDR3" on a stretch of framework.

**Refining the pose, and the interaction energy that becomes available once you
have.** *Refine the pose and score the interface*, under the pMHC checkbox,
takes the copied placement and does to it the one thing that makes an energy
meaningful: relaxes the two halves against each other. `src/docking.py`
perturbs the pose, minimises each perturbation with Amber ff14SB and GBn2
implicit solvent, scores the relaxed interfaces, and keeps the best. What comes
back is a model with no residual clashes, side chains packed rather than
frozen wherever the superposition left them, and a number.

What moves and what does not is a deliberate choice:

- *MHC and β2m* are held rigid. Their coordinates are experimental, they are
  the frame everything else is expressed in, and freezing them means the
  refined model still carries an experimental MHC.
- *The TCR* is free. It was a prediction to begin with, so relaxing it spends
  nothing that was not already modelled.
- *The peptide* is free, and where it was threaded onto a template backbone,
  **its side chains are built here** and minimised into place. They are a
  plausible packing, not a measured one, and the app labels them as such — the
  earlier "no side chains at all" caveat is replaced by a different one, not
  removed.

The score is a **single-trajectory MM-GBSA interaction energy**: complex, TCR
alone and pMHC alone are all evaluated at the bound coordinates and subtracted,
so every bonded term cancels exactly and what survives is the van der Waals and
electrostatic energy across the interface against the cost of desolvating it.
Both halves are reported, because they pull in opposite directions and their
balance says more than the sum.

Three things it is not. It is **not a binding free energy** — no entropy, no
explicit water, no reorganisation term. The search is **local**: it refines the
pose copied from the template and never looks elsewhere, so it cannot discover
a different binding mode. And a favourable score is **not evidence of binding**
— a receptor that recognises nothing still relaxes into a settled interface and
still scores negative, because two proteins pressed together always find
favourable contacts. Single-trajectory MM-GBSA is well documented as ranking
poses of one complex far better than it separates binders from non-binders.

A pose only yields a reading once it has actually settled. A perturbation that
drives a loop into the groove can leave two heavy atoms on top of each other
that the minimiser does not resolve in its iteration budget, and a single such
pair puts the number in the thousands of kcal/mol. Poses are re-minimised while
hard clashes remain; one that still clashes at the end is reported with its
number but takes no part in choosing the winner, and if nothing settles the app
says so instead of presenting the least-bad pose as a result.

What refinement does establish is whether the copied pose is *physically
viable* for this receptor and how far it has to move to become so. A receptor that travels
more than ~2 Å from the template placement is telling you the borrowed geometry
did not suit it, and the app warns at that point. Every pose tried is reported
with its score, not just the winner, because a winner that beats the field by
less than the field varies has not really won.

*How finely it ranks, measured.* `scripts/validate_docking.py` takes a solved
complex's own receptor, places it back on its own template — which reproduces
the crystal pose — and then displaces it in known directions, relaxing and
scoring each offset identically. On 1OGA:

| Displacement | 0 Å | 1 Å | 2 Å | 4 Å |
| --- | --- | --- | --- | --- |
| Off the interface | −59 | −43 | −21 | −1 |
| Across the groove | −59 | −57 | −53 | −14 |
| Into the groove | −59 | **−69** | **−66** | +803, unsettled |

Two of the three directions behave: moving away from the interface or sliding
across it costs 40–60 kcal/mol by 4 Å. The third does not. Pressed 1–2 Å *into*
the groove the score improves on the crystal pose by about 10 kcal/mol, because
burying more surface is rewarded and a rigid MHC cannot push back the way a
real one would. That is an ordinary property of MM-GBSA rather than a defect
here — a crystal pose optimises a free energy with entropy and explicit solvent
in it, and this does not — but it is the honest bound on what the number is
for. **Poses within a couple of angstroms of each other are not separable, and
differences of ~10 kcal/mol at that range are noise rather than ranking.**
Only displacements of several angstroms are told apart reliably.

That has a direct consequence for how the pose ensemble should be read. The
perturbations are deliberately small — about 1 Å and 4° — which puts the whole
ensemble *inside* the resolution limit. So the winner among them is not a
better geometry than the copied pose in any meaningful sense, and the app says
so rather than dressing a 3 kcal/mol margin up as an improvement. What the
ensemble is genuinely good for is the opposite reading: **the spread across
poses is the error bar on the reported energy.** Eight poses that all land
within a few kcal/mol say the number is stable; a spread of 40 says it is not,
and usually means one perturbation fell out of the local optimum.

`tests/test_docking.py` locks in the part that holds: the crystal pose must beat
poses lifted off the interface and slid across the groove by 4 Å.

Cost is one energy minimisation of a ~13,000-atom system per pose: seconds on a
GPU platform, a minute or two per pose on CPU. The dependency is the one
structure prediction already needs — OpenMM and PDBFixer are what TCRBuilder2
refines with — so a machine that can predict a TCR can refine its pose. Without
them the checkbox is disabled and everything else works unchanged.

**Choosing the data sources.** The sidebar picks two things independently, and
the distinction matters because they answer different questions.

*Training library* is either the synthetic set or a real one. Synthetic CDR3s
are random strings with a motif inserted: they exercise the interface and say
nothing about real performance. Choosing **Real database** then offers the
local build (the default — `data/processed_tcr_library.csv`, ~95,000
CDR3β–peptide pairs from VDJdb and McPAS, ~30,000 of them carrying the paired
CDR3α) or **Upload custom CSV**, whose file
picker appears only when selected. An uploaded library needs `cdr3` and
`epitope` columns; `peptide` and `mhc_allele` are additionally required for the
affinity model, and their absence is reported rather than discovered mid-run.
Selecting upload without supplying a file trains nothing — it will not quietly
fall back to the local database.

The local library spans 396 antigens, 166 of which have a single sequence, so
the antigen picker shows per-antigen counts, defaults to the ten
best-populated, and warns when a selection has fewer than 50 sequences —
hundreds of singleton classes train slowly and score meaninglessly.

*Patient / healthy repertoires* are what candidate ranking actually runs on,
and they come from **uploaded donor data or nowhere**. A real library cannot
supply them: VDJdb and McPAS give a CDR3 with an antigen label, but no clone
counts and no per-donor repertoires. Upload both as CSVs (`cdr3`, `count`) —
bulk TCRseq works, and single-cell data with a `cdr3_alpha` column
additionally gives observed α chains. Supply one file and not the other and
both are dropped: an expansion index needs a numerator and a denominator that
were each counted.

### Why the two stand-ins were removed

There used to be a synthetic placeholder and an OLGA-simulated repertoire
beside the uploader. Both are gone, and the reason is stronger than "they were
unrealistic".

**Each planted the answer it then found.** Both spiked known library clones
into the patient set at counts far above the background and withheld them from
the healthy set, so the clones heading the candidate table were the clones the
app had put there — and with a synthetic library they were then scored by a
classifier that had trained on those exact sequences. Both factors of the
effectiveness score were arranged in advance; typically 18 of 18 planted clones
filled the top 20. It was disclosed as a positive control, which was honest,
but a positive control belongs in the test suite and not in the product.

**The expansion index degenerated anyway.** This is the part the caveats never
said. `calculate_expansion` divides patient frequency by healthy frequency,
floored at `1/hel_total` for clones the healthy set never saw. Two independently
generated repertoires share almost no CDR3s — measured on a 5,000-clone OLGA
pair, **3 shared sequences, and 5,009 of 5,012 rows hit the floor**. With a
constant denominator the formula collapses to

```
expansion_index = count_patient × (hel_total / pat_total)
```

which the output confirms exactly: `1821 → 808.60` and `83 → 36.86` are both a
factor of `0.4441`. The expansion index was the patient count column, linearly
rescaled. Nothing was being compared, and the counts it rescaled were
themselves `ceil(rng.pareto(2.0) + 1)` for the background and
`rng.integers(200, 2000)` for the plants. OLGA never contributed to that number
at all — it generates sequences, not abundances.

So expansion is now a measurement or it is absent. Nothing else in the app
changed: training, specificity and affinity scoring, pMHC presentation,
assembly and the structure tabs all still run on the synthetic library, which
is what a demo mode is for.

**OLGA kept the job it can do honestly.** `src/repertoire_simulator.py` still
supplies `generate_cdr3`, which is where the affinity model's non-binder
background comes from and remains the best available source after real donor
data. It lost `generate_repertoire`, the function that invented clone counts.

Because ranking is unreachable on a real library alone, the Results tab also
scores sequences directly against the trained antigens (`POST
/api/v1/predict/specificity`): paste CDR3βs or upload a CSV with a `cdr3`
column, and each is scored for which trained antigen it most resembles. This
needs no clone counts, so a real library still produces a result. It answers a
narrower question than ranking — which of *these* antigens does the sequence
look like, not whether it binds anything — and a TCR specific for something
outside the trained set still receives its highest score somewhere. Sequences
that are not 8-25 standard residues are rejected and counted rather than scored.

## Known limitations

- The **specificity** model still uses CDR3β only, so the antigen it names for
  a clone ignores half the binding surface even when the α chain is known. Only
  the affinity model reads the α.
- `use_loops` is available on the affinity model but is **not yet wired into
  the API or the UI**, so nothing in the app turns it on. It also has no route
  to observed loops for a library row: those exist only in
  `data/benchmark_receptors.csv`, and the merged library carries V genes alone.
- The paired affinity model is limited by how much paired data exists: ~30,000
  of ~95,000 library rows, and only 26 epitopes with 50 or more paired
  examples. Select a narrow antigen set and there may be too few paired rows to
  train it at all, which the Training tab reports rather than silently skipping.
- Candidate ranking is β-only by construction, because bulk TCR-seq reads one
  chain per cell. A ranked clone with no α cannot be scored by the paired
  model, folded, or synthesised — and its α cannot be inferred, only looked up.
- Receptor prediction ranks receptors that are already in the library. It
  cannot propose a TCR nobody has sequenced, so it is a retrieval-and-rank
  step, not a generative design tool.
- Mean-pooled ESM-2 embeddings discard positional information that determines
  contact residues.
- Trained models live in backend process memory: they are lost on restart and
  shared across all clients.
- Training data is sent as JSON in the request body, which is slow for large
  libraries.
- No cross-reactivity screening against the self-peptidome. Off-target
  recognition is the main clinical safety risk for engineered TCRs and is not
  assessed here. `src/pmhc_binding.py` supplies the piece such a screen needs —
  filtering proteome motif hits down to peptides the same allele would present
  — but the proteome scan itself does not exist yet.
- Presentation prediction needs MHCflurry, which needs TensorFlow (~600 MB) and
  ~330 MB of weights. On Python 3.13 the `mhcflurry-downloads` command is
  broken upstream (it imports `pipes`, removed from the stdlib), so the weights
  have to be unpacked by hand; prediction itself is unaffected. Without any of
  it the tab reports unavailability and nothing else changes.
- The pMHC view uses a fixed template library, so it covers 11 HLA grooves and
  a few peptide lengths. A co-folding method (TCRdock, AlphaFold-Multimer,
  TCRmodel2) would remove that limit and would predict the docking geometry
  rather than starting from a copy of it.
- The CDR3α/CDR3β interface comparison inherits the copied pose. It reports
  which chain reads more of the peptide, which survives the borrowed geometry;
  the absolute areas and contact counts do not. Refining the pose fixes the
  geometry it is measured on, but not where that geometry came from.
- Pose refinement is a **local** search. It relaxes the copied pose and scores
  it; it does not search for the binding mode, so it can neither find a
  different one nor conclude that a receptor does not bind. Its MM-GBSA score
  ranks poses of one complex and should not be read across receptors or
  peptides as an affinity — that comparison is what the affinity model is for.
  A global or co-folding docking stage is the missing piece, and it is the same
  missing piece as the bullet above.
- Refinement rebuilds a threaded peptide's side chains rather than leaving them
  out. That is an improvement on having none, but they are modelled, and the
  contacts they make are the least trustworthy numbers the interface panel
  reports.

## Deployment

Both processes must run. Streamlit Community Cloud hosts only the client, so
the backend needs separate hosting with `TCR_API_URL` pointed at it.
