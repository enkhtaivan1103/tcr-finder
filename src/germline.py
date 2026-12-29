"""Germline CDR1 and CDR2 loops for a TCR V gene.

CDR3 is what the databases record and what every model here has read so far.
It is one loop of six. CDR1 and CDR2 sit over the MHC helices and contribute
real specificity, and unlike CDR3 they are germline-encoded: they follow from
the V gene, which the local library records for 99.5% of its beta chains and
98% of its paired receptors. That makes them nearly free to add.

Nearly, not entirely, and the exception is the whole reason this module returns
a provenance flag beside the sequence rather than just the sequence.

**An engineered receptor's CDR1/CDR2 are not its germline's.** DMF5 and both of
its affinity-matured variants carry TRAV12-2*01, yet the maturation is D26Y in
CDR1 and Y50A in CDR2:

    3QDJ  DMF5 wild-type            CDR1 DRGSQS   CDR2 IYSNGD
    6D78  DMF5 aD26Y/bL98W          CDR1 YRGSQS   CDR2 IYSNGD
    6DKP  DMF5 aD26Y/aY50A/bL98W    CDR1 YRGSQS   CDR2 IASNGD

Looked up by gene name all three return DRGSQS/IYSNGD, because that is what
TRAV12-2*01 encodes. So a germline lookup is the right answer for a clone whose
only record is a V gene call — which is nearly every row of a public database —
and the wrong answer for exactly the receptors this project wants to rank. Where
a full V-domain sequence exists, the observed loops are read from it instead
(scripts/fetch_structures.py does this with ANARCI) and passed in directly.

`resolve_loops` therefore reports which of the two it gave you. Nothing here
substitutes one for the other silently.

The loops come from ANARCI's bundled germline tables, which are IMGT-numbered
strings — position i of the string is IMGT position i+1 — so the loops are read
by slicing rather than by aligning anything. That table is a plain dict, so this
module works without HMMER; only numbering a novel sequence needs it.

One simplification is deliberate: the loops are returned ungapped. The IMGT
alignment's internal gaps are dropped, and the featurizer's split padding then
pins both ends of each loop. CDR1 and CDR2 vary by only a residue or two in
length, so little is lost; CDR3, where length varies a lot, is why that padding
scheme exists in the first place.
"""

from functools import lru_cache

# IMGT spans, inclusive, matching src/interface_analysis.py's IMGT_REGIONS.
IMGT_CDR1 = (27, 38)
IMGT_CDR2 = (56, 65)

# Longest span each region can occupy, which is what a fixed-width feature
# block has to allow for.
CDR1_WIDTH = IMGT_CDR1[1] - IMGT_CDR1[0] + 1
CDR2_WIDTH = IMGT_CDR2[1] - IMGT_CDR2[0] + 1

_CHAIN_BY_PREFIX = {"TRAV": "A", "TRBV": "B", "TRGV": "G", "TRDV": "D"}


class UnknownVGeneError(ValueError):
    """Raised when a V gene has no germline entry and strict lookup was asked."""


@lru_cache(maxsize=1)
def _germline_table():
    """ANARCI's V germlines, keyed by chain type then allele."""
    from anarci.germlines import all_germlines
    return all_germlines["V"]


def chain_of(v_gene):
    """'A' or 'B' from a gene name, or None if it is not a TCR V gene."""
    if not v_gene:
        return None
    return _CHAIN_BY_PREFIX.get(str(v_gene).strip().upper()[:4])


def normalise_gene(v_gene):
    """
    Canonicalise a V gene call, or None if it cannot be pinned to one allele.

    Two cases are refused rather than resolved. A call naming several candidate
    genes ("TRBV12-3*01,TRBV12-4*01" — VDJdb records these) is ambiguous, and
    picking one would put a different loop on the receptor than it has. A name
    with no allele suffix falls back to *01, which is the common allele and the
    one IMGT lists first; that is a documented assumption rather than a guess,
    because alleles of one gene differ in the framework far more often than in
    the loops.
    """
    if v_gene is None:
        return None
    text = str(v_gene).strip().upper()
    if not text or text in {"NAN", "NONE", "NA", "-"}:
        return None
    if "," in text or "/" in text or " OR " in text:
        return None
    if "*" not in text:
        text = f"{text}*01"
    return text


@lru_cache(maxsize=4096)
def germline_loops(v_gene, species="human", strict=False):
    """
    (CDR1, CDR2) encoded by a V gene, or None when it is not on record.

    Mirrors src/hla_data.get_pseudo_sequence: an unrecognised gene returns None
    under the default, and raises under `strict`. It never falls back to a
    related gene — a neighbouring TRBV encodes a different loop, and a receptor
    scored with the wrong CDR1 is wrong in a way nothing downstream detects.
    """
    name = normalise_gene(v_gene)
    chain = chain_of(name)
    if name is None or chain is None:
        if strict:
            raise UnknownVGeneError(
                f"{v_gene!r} is not a single unambiguous TCR V gene call.")
        return None

    alleles = _germline_table().get(chain, {}).get(species, {})
    numbered = alleles.get(name)
    if numbered is None:
        # An allele the table does not carry, but whose gene it does: *01 is
        # the reference allele and the loops are identical across most alleles.
        stem = name.split("*")[0]
        numbered = alleles.get(f"{stem}*01")
    if numbered is None:
        if strict:
            raise UnknownVGeneError(
                f"No {species} germline for V gene {v_gene!r}.")
        return None

    def span(start, end):
        return "".join(numbered[start - 1:end]).replace("-", "").replace(".", "")

    return span(*IMGT_CDR1), span(*IMGT_CDR2)


def resolve_loops(v_gene=None, cdr1=None, cdr2=None, species="human"):
    """
    Best available (CDR1, CDR2, source) for one chain.

    `source` is "observed" when both loops were supplied — read off a real
    V-domain sequence — "germline" when they were derived from the gene name,
    and None when neither was possible. The caller is expected to keep that
    flag: a germline loop on an engineered receptor is the failure mode this
    whole module is arranged around, and it is invisible in the sequence alone.
    """
    given1 = _clean(cdr1)
    given2 = _clean(cdr2)
    if given1 and given2:
        return given1, given2, "observed"

    loops = germline_loops(v_gene, species=species)
    if loops is None:
        return None, None, None
    return loops[0], loops[1], "germline"


def _clean(value):
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "NA", "-"}:
        return None
    return text


def resolve_frame_loops(df, v_column, cdr1_column=None, cdr2_column=None,
                        species="human"):
    """
    Resolve loops for every row of a library.

    Returns (cdr1s, cdr2s, sources) as plain lists aligned to `df`, so a caller
    can build a keep-mask from the Nones the same way it does for an HLA with no
    pseudo-sequence.
    """
    n = len(df)
    genes = df[v_column] if v_column in df.columns else [None] * n
    obs1 = df[cdr1_column] if cdr1_column and cdr1_column in df.columns else [None] * n
    obs2 = df[cdr2_column] if cdr2_column and cdr2_column in df.columns else [None] * n

    cdr1s, cdr2s, sources = [], [], []
    for gene, c1, c2 in zip(list(genes), list(obs1), list(obs2)):
        a, b, source = resolve_loops(gene, c1, c2, species=species)
        cdr1s.append(a)
        cdr2s.append(b)
        sources.append(source)
    return cdr1s, cdr2s, sources
