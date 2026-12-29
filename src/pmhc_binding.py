"""Whether an MHC allele presents a peptide at all.

Every other model here scores a TCR against a peptide-MHC: recognition. This
scores the peptide against the MHC: presentation. They are different questions,
and the second gates the first. A TCR affinity score for a peptide the patient's
allele cannot display is a number about a complex that never forms — the
receptor is being ranked against a target that is not on the cell.

Predictions come from MHCflurry 2.0, which reports three things worth keeping
apart:

* **affinity**, in nM, which is the number people ask for and the weakest of
  the three as a guide to what is actually displayed;
* **affinity percentile**, the rank against random peptides on that allele.
  Ranks travel between alleles in a way nM does not — 100 nM is a good binder
  on one allele and mediocre on another — so the strong/weak calls here are
  made on rank, following the usual 0.5% / 2% cuts;
* **presentation score**, MHCflurry's combined binding-and-processing model,
  which is the best available guess at what a cell puts on its surface and is
  the headline number.

Validated on epitopes whose answer is known independently. The MART-1 A27L
analogue binds 45x better than the natural decamer, and NY-ESO-1's 9V
heteroclitic analogue 27x better than the native 9C — both are anchor
modifications engineered for exactly that, and both come out that way here.
CMV pp65 lands at 17 nM and a poly-lysine control at 30 uM.

The dependency is optional. MHCflurry pulls in TensorFlow and ~330 MB of
weights, so everything degrades to an explicit "unavailable" rather than
failing, in the same way structure prediction does.
"""

import os
import warnings
from functools import lru_cache

import pandas as pd

from .hla_data import is_class_ii, normalize_allele

# MHCflurry's supported peptide lengths for class I.
MIN_PEPTIDE_LEN, MAX_PEPTIDE_LEN = 8, 15

STANDARD_RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")

# The conventional NetMHCpan cuts, applied to the affinity percentile rank.
STRONG_BINDER_RANK = 0.5
WEAK_BINDER_RANK = 2.0

RESULT_COLUMNS = (
    "peptide", "allele", "affinity_nm", "affinity_percentile",
    "processing_score", "presentation_score", "presentation_percentile",
    "binder_class", "problem",
)


def available():
    """(ok, message) for whether predictions can be made right now."""
    try:
        from mhcflurry import Class1PresentationPredictor  # noqa: F401
    except ImportError as e:
        return False, (
            f"MHCflurry is not installed ({e}). Install it with "
            f"`pip install mhcflurry tensorflow`, then fetch the weights.")
    try:
        _predictor()
    except Exception as e:
        return False, (
            f"MHCflurry is installed but its models could not be loaded ({e}). "
            f"Fetch them with `mhcflurry-downloads fetch "
            f"models_class1_presentation`. On Python 3.13 that command is "
            f"broken upstream — it imports the removed `pipes` module — so the "
            f"release tarball has to be unpacked into the MHCflurry data "
            f"directory by hand.")
    return True, "MHCflurry presentation models loaded."


@lru_cache(maxsize=1)
def _predictor():
    """
    Load once. Construction reads several networks off disk and takes seconds,
    which is fine per process and not fine per request.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mhcflurry import Class1PresentationPredictor
        return Class1PresentationPredictor.load()


@lru_cache(maxsize=1)
def supported_alleles():
    return frozenset(_predictor().supported_alleles)


def classify(percentile):
    """Strong / weak / non-binder from an affinity percentile rank."""
    if percentile is None or pd.isna(percentile):
        return None
    if percentile <= STRONG_BINDER_RANK:
        return "strong"
    if percentile <= WEAK_BINDER_RANK:
        return "weak"
    return "non-binder"


def check_inputs(peptide, allele):
    """
    (peptide, allele, problem) — the normalised pair, or why it cannot be used.

    Nothing is coerced into validity. A class II allele is not swapped for a
    class I one, an unsupported allele is not replaced by a common one, and an
    over-length peptide is not trimmed: each would return a number about a
    different pMHC than the one asked about.
    """
    text = str(peptide or "").strip().upper()
    if not text:
        return None, None, "no peptide"
    bad = sorted(set(text) - STANDARD_RESIDUES)
    if bad:
        return None, None, f"non-standard residue(s) {''.join(bad)}"
    if not MIN_PEPTIDE_LEN <= len(text) <= MAX_PEPTIDE_LEN:
        return None, None, (
            f"length {len(text)} outside the {MIN_PEPTIDE_LEN}-"
            f"{MAX_PEPTIDE_LEN} residues class I presents")

    if is_class_ii(allele):
        return None, None, "class II allele — this predictor is class I only"
    normalised = normalize_allele(allele)
    if normalised is None:
        return None, None, f"unrecognised allele {allele!r}"
    if normalised not in supported_alleles():
        return None, None, f"{normalised} is not in MHCflurry's allele set"
    return text, normalised, None


def predict(peptides, alleles):
    """
    Score peptide/allele pairs, returning one row per input in input order.

    `alleles` may be a single allele applied to every peptide, or a list paired
    positionally with `peptides`. Pairs that cannot be scored come back with
    their scores empty and `problem` saying why, rather than being dropped —
    a caller counting rows should not have to guess which ones vanished.

    `problem` is NaN rather than None on a scored row, because pandas coerces
    None during frame construction. Test it with `.isna()`, as `summarise`
    does; the API layer converts it back to JSON null.
    """
    peptides = list(peptides)
    if isinstance(alleles, str):
        alleles = [alleles] * len(peptides)
    alleles = list(alleles)
    if len(alleles) != len(peptides):
        raise ValueError(
            f"{len(peptides)} peptides against {len(alleles)} alleles: pass one "
            f"allele, or one per peptide.")

    rows = []
    scorable = []
    for index, (peptide, allele) in enumerate(zip(peptides, alleles)):
        clean_peptide, clean_allele, problem = check_inputs(peptide, allele)
        rows.append({
            "peptide": peptide, "allele": allele, "problem": problem,
            "affinity_nm": None, "affinity_percentile": None,
            "processing_score": None, "presentation_score": None,
            "presentation_percentile": None, "binder_class": None,
        })
        if problem is None:
            scorable.append((index, clean_peptide, clean_allele))

    if scorable:
        predictor = _predictor()
        # One MHCflurry call per allele: the presentation model takes a sample
        # of alleles rather than a per-peptide allele, so mixed input has to be
        # grouped. Grouping also keeps the network calls batched.
        by_allele = {}
        for index, peptide, allele in scorable:
            by_allele.setdefault(allele, []).append((index, peptide))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for allele, entries in by_allele.items():
                batch = [peptide for _, peptide in entries]
                presentation = predictor.predict(
                    peptides=batch, alleles=[allele], verbose=0)
                affinity = predictor.affinity_predictor.predict_to_dataframe(
                    peptides=batch, allele=allele)
                for (index, _), (_, pres), (_, aff) in zip(
                        entries, presentation.iterrows(), affinity.iterrows()):
                    percentile = float(aff["prediction_percentile"])
                    rows[index].update({
                        "allele": allele,
                        "affinity_nm": float(pres["affinity"]),
                        "affinity_percentile": percentile,
                        "processing_score": float(pres["processing_score"]),
                        "presentation_score": float(pres["presentation_score"]),
                        "presentation_percentile": float(
                            pres["presentation_percentile"]),
                        "binder_class": classify(percentile),
                    })

    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


def summarise(frame):
    """Counts by binder class, plus how many pairs could not be scored."""
    scored = frame[frame["problem"].isna()]
    counts = scored["binder_class"].value_counts().to_dict()
    return {
        "n": int(len(frame)),
        "n_scored": int(len(scored)),
        "n_unscorable": int(frame["problem"].notna().sum()),
        "strong": int(counts.get("strong", 0)),
        "weak": int(counts.get("weak", 0)),
        "non_binder": int(counts.get("non-binder", 0)),
    }
