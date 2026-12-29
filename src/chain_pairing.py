"""Recovering the α chain that belongs with a β clone, and predicting whole
receptors for a pMHC target.

The app ranks and scores CDR3β because that is what bulk sequencing produces.
A receptor is two chains, so the question "which TCR recognises this pMHC?"
should be answered with both. There are two honest ways to produce an α, and
one dishonest one:

**Observed pairing.** The β appears in a single-cell record, so its α is on
file. Where that record exists it is unambiguous: 99.1% of the paired β
sequences in VDJdb map to exactly one α. It is also rare — only 1.7% of the
β-only clones in the merged library have an exact match in the paired subset.

**Receptor retrieval.** Rather than starting from a β, start from the pMHC:
take the receptors that were sequenced with both chains and score each whole
receptor against the target. Every result has a real α that was sequenced
beside its real β.

**Inferring α from a similar β — not supported.** Among β sequences within one
edit of each other in the paired data, 0.04% share an α chain (18,280 neighbour
pairs, 7 sharing). Two clones with near-identical β chains almost never carry
the same α, so a nearest-neighbour α is not a weak prediction, it is noise. No
function here returns one.
"""

import pandas as pd

# Columns that together describe a complete receptor.
RECEPTOR_COLUMNS = ("cdr3", "v_beta", "j_beta", "cdr3_alpha", "v_alpha", "j_alpha")

OBSERVED = "observed"
UNKNOWN = "unknown"

# Measured on data/processed_tcr_library.csv; quoted where the UI has to
# explain why no α is offered for most clones.
NEIGHBOUR_ALPHA_AGREEMENT = 0.0004


def _usable(frame, columns):
    """Rows where every named column is present and non-empty."""
    ok = pd.Series(True, index=frame.index)
    for column in columns:
        values = frame[column].astype("string").str.strip()
        ok &= values.notna() & (values != "") & (values.str.lower() != "nan")
    return ok


def paired_receptors(library, require_genes=True):
    """
    The library's complete receptors, one row per distinct clonotype.

    `require_genes` keeps only receptors whose V and J genes are known for both
    chains — what folding or synthesis needs. Dropped rows are still real
    receptors, so scoring can ask for them with require_genes=False.
    """
    if library is None or library.empty:
        return pd.DataFrame(columns=list(RECEPTOR_COLUMNS))

    needed = RECEPTOR_COLUMNS if require_genes else ("cdr3", "cdr3_alpha")
    missing = [c for c in needed if c not in library.columns]
    if missing:
        return pd.DataFrame(columns=list(RECEPTOR_COLUMNS))

    kept = library[_usable(library, needed)].copy()
    if kept.empty:
        return kept.reindex(columns=list(RECEPTOR_COLUMNS))

    subset = [c for c in ("cdr3", "cdr3_alpha", "peptide", "mhc_allele")
              if c in kept.columns]
    return kept.drop_duplicates(subset=subset).reset_index(drop=True)


def attach_alpha(frame, library, on="cdr3"):
    """
    Add the α chain observed for each β in `frame`, plus where it came from.

    Adds `cdr3_alpha`, `v_alpha`, `j_alpha` and `alpha_source`. A β with no
    single-cell record gets empty chains and `alpha_source` "unknown" — not the
    α of a similar clone, which the module docstring explains is noise.

    Where one β has been sequenced with more than one α (0.9% of them) the most
    frequently recorded pairing wins, and `n_alpha_observed` reports how many
    there were so the choice is visible rather than implicit.
    """
    out = frame.copy()
    added = ["cdr3_alpha", "v_alpha", "j_alpha"]

    receptors = paired_receptors(library, require_genes=False)
    if receptors.empty:
        for column in added:
            out[column] = pd.NA
        out["n_alpha_observed"] = 0
        out["alpha_source"] = UNKNOWN
        return out

    counts = (receptors.groupby(["cdr3", "cdr3_alpha"]).size()
              .rename("n").reset_index()
              .sort_values("n", ascending=False, kind="stable"))
    best = counts.drop_duplicates(subset="cdr3", keep="first")
    n_alpha = counts.groupby("cdr3").size().rename("n_alpha_observed")

    genes = [c for c in ("v_alpha", "j_alpha") if c in receptors.columns]
    gene_map = receptors.drop_duplicates(subset=["cdr3", "cdr3_alpha"])[
        ["cdr3", "cdr3_alpha"] + genes]
    best = best.merge(gene_map, on=["cdr3", "cdr3_alpha"], how="left")
    best = best.merge(n_alpha, left_on="cdr3", right_index=True, how="left")

    columns = ["cdr3", "cdr3_alpha"] + genes + ["n_alpha_observed"]
    out = out.merge(best[columns], left_on=on, right_on="cdr3",
                    how="left", suffixes=("", "_paired"))
    if on != "cdr3":
        out = out.drop(columns=["cdr3_paired"], errors="ignore")

    for column in added:
        if column not in out.columns:
            out[column] = pd.NA
    out["n_alpha_observed"] = out["n_alpha_observed"].fillna(0).astype(int)
    out["alpha_source"] = out["cdr3_alpha"].notna().map(
        {True: OBSERVED, False: UNKNOWN})
    return out


def receptors_for_pmhc(library, peptide=None, hla=None, limit=None,
                       known_share=0.25):
    """
    Candidate receptors to score against a pMHC, with what the library already
    knows about each.

    Everything in the library is a binder of *something*, so a receptor
    recorded against the requested peptide is a known binder and scoring it is
    recall, not prediction. `known_binder` marks those, so a results table
    cannot present memorised training rows as discoveries.
    """
    receptors = paired_receptors(library, require_genes=False)
    if receptors.empty:
        return receptors

    known = pd.Series(False, index=receptors.index)
    if peptide and "peptide" in receptors.columns:
        known = receptors["peptide"].astype(str) == str(peptide)
        if hla and "mhc_allele" in receptors.columns:
            known &= receptors["mhc_allele"].astype(str) == str(hla)
    receptors = receptors.assign(known_binder=known.to_numpy())

    # One row per receptor: the same clonotype is deposited against several
    # epitopes, and scoring it repeatedly would fill the table with one TCR.
    receptors = receptors.sort_values(
        "known_binder", ascending=False, kind="stable")
    receptors = receptors.drop_duplicates(subset=["cdr3", "cdr3_alpha"])

    if limit is not None and len(receptors) > limit:
        # Known binders are the sanity check on the score — if they do not rank
        # highly, the model is not working — but a pool made only of them turns
        # the whole exercise into recall of the training set. Reserve a slice
        # for them and spend the rest on receptors whose answer is not known.
        known_rows = receptors[receptors["known_binder"]]
        other_rows = receptors[~receptors["known_binder"]]
        n_known = min(len(known_rows), max(1, int(limit * known_share)))
        n_other = min(len(other_rows), limit - n_known)
        # Nothing else to score: fall back to filling with known binders so the
        # request returns a ranking rather than a near-empty table.
        n_known = min(len(known_rows), limit - n_other)
        receptors = pd.concat([known_rows.head(n_known),
                               other_rows.head(n_other)])

    return receptors.reset_index(drop=True)
