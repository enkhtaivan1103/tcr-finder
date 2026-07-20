"""HLA class I pseudo-sequence lookup.

The 34-residue pseudo-sequence is the set of MHC groove residues within 4 A of
a bound peptide (NetMHCpan definition). Sequences in the accompanying TSV are
derived from the IPD-IMGT/HLA protein alignments, not hand-transcribed; see
`src/resources/hla_pseudosequences.tsv` for provenance.
"""
import os
import re

_RESOURCE = os.path.join(os.path.dirname(__file__), "resources",
                         "hla_pseudosequences.tsv")

PSEUDO_LENGTH = 34


class UnknownAlleleError(KeyError):
    """Raised when an allele has no class I pseudo-sequence available."""


def _load():
    table = {}
    with open(_RESOURCE) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2 or parts[0] == "allele":
                continue
            table[parts[0]] = parts[1]
    if not table:
        raise RuntimeError(f"No pseudo-sequences loaded from {_RESOURCE}")
    return table


HLA_PSEUDO_SEQUENCES = _load()

# Alleles offered in the UI: common class I types with good population coverage.
COMMON_ALLELES = [a for a in [
    "HLA-A*01:01", "HLA-A*02:01", "HLA-A*02:03", "HLA-A*02:06", "HLA-A*03:01",
    "HLA-A*11:01", "HLA-A*23:01", "HLA-A*24:02", "HLA-A*26:01", "HLA-A*29:02",
    "HLA-A*30:01", "HLA-A*31:01", "HLA-A*32:01", "HLA-A*33:03", "HLA-A*68:01",
    "HLA-B*07:02", "HLA-B*08:01", "HLA-B*13:02", "HLA-B*14:02", "HLA-B*15:01",
    "HLA-B*18:01", "HLA-B*27:05", "HLA-B*35:01", "HLA-B*38:01", "HLA-B*39:01",
    "HLA-B*40:01", "HLA-B*44:02", "HLA-B*44:03", "HLA-B*51:01", "HLA-B*57:01",
    "HLA-C*01:02", "HLA-C*03:04", "HLA-C*04:01", "HLA-C*05:01", "HLA-C*06:02",
    "HLA-C*07:01", "HLA-C*07:02", "HLA-C*08:02", "HLA-C*12:03", "HLA-C*15:02",
] if a in HLA_PSEUDO_SEQUENCES]

_CLASS_II_PREFIX = re.compile(r"^(HLA-)?(DR|DQ|DP)", re.I)
_ALLELE_RE = re.compile(r"^(?:HLA-)?([ABC])\*?(\d{2,3}):?(\d{2,3})", re.I)


def is_class_ii(allele):
    """True for class II alleles, which have no class I pseudo-sequence."""
    return bool(_CLASS_II_PREFIX.match(str(allele).strip()))


def normalize_allele(allele):
    """
    Normalise common spellings to `HLA-A*02:01` form.

    Handles `A*02:01`, `HLA-A0201`, `HLA-A*02:01:01:01`, and lowercase input.
    Returns None if the string is not a recognisable class I allele.
    """
    if allele is None:
        return None
    s = str(allele).strip()
    if not s or s.lower() in ("nan", "none", "unknown", ""):
        return None

    # VDJdb sometimes stores several alleles in one field
    s = s.split(",")[0].split(";")[0].split("/")[0].strip()

    m = _ALLELE_RE.match(s)
    if not m:
        return None
    locus, field1, field2 = m.group(1).upper(), m.group(2), m.group(3)
    return f"HLA-{locus}*{field1}:{field2}"


def get_pseudo_sequence(allele, strict=True):
    """
    Return the 34-residue pseudo-sequence for a class I allele.

    Raises UnknownAlleleError when the allele is unrecognised, class II, or
    absent from the table. Pass strict=False to get None instead.

    There is deliberately no fallback to a default allele: substituting one
    HLA's groove for another silently corrupts the affinity features, which is
    exactly the failure this lookup exists to prevent.
    """
    norm = normalize_allele(allele)
    if norm is not None:
        seq = HLA_PSEUDO_SEQUENCES.get(norm)
        if seq is not None:
            return seq

    if not strict:
        return None

    if is_class_ii(allele):
        raise UnknownAlleleError(
            f"'{allele}' is an MHC class II allele; only class I "
            f"pseudo-sequences are available."
        )
    raise UnknownAlleleError(
        f"No class I pseudo-sequence for allele '{allele}'"
        + (f" (normalised to '{norm}')" if norm else " (unrecognised format)")
        + f". {len(HLA_PSEUDO_SEQUENCES)} alleles are available."
    )


def available_alleles():
    return sorted(HLA_PSEUDO_SEQUENCES)


if __name__ == "__main__":
    print(f"Loaded {len(HLA_PSEUDO_SEQUENCES)} pseudo-sequences "
          f"({len(set(HLA_PSEUDO_SEQUENCES.values()))} unique).")
    for a in ["HLA-A*02:01", "A*02:01", "HLA-A0201", "HLA-A*02:01:01:01"]:
        print(f"  {a:22s} -> {get_pseudo_sequence(a)}")
    for bad in ["HLA-DQA1*05:01", "garbage"]:
        try:
            get_pseudo_sequence(bad)
        except UnknownAlleleError as e:
            print(f"  {bad:22s} -> rejected: {str(e)[:70]}")
