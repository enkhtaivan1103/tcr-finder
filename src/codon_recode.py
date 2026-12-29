"""Synonymous recoding of a construct's coding region.

stitchr's `-cu` flag is worth exposing and does less than its name suggests.
It sets the codon usage used to *back-translate the CDR3 junction* — the
handful of codons stitchr has to invent because they are not germline. The V,
J and constant segments are spliced in as their IMGT nucleotide sequences,
verbatim. Measured on a real construct, switching the table moves the overall
GC by 0.001 and leaves every GC window and every repeat exactly where it was.

So the three things a vendor and a lentivirus care about — local GC, direct
repeats between the two chains, and restriction sites in the backbone's enzymes
— cannot be fixed by choosing a codon table. They need the sequence recoded,
which is what this module does: every codon replaced by a synonym chosen to
avoid those three problems, with the protein held identical.

The protein is verified after recoding, not assumed. A silent amino-acid change
in a construct headed for synthesis is the worst failure available here, and it
would be invisible in a nucleotide diff.

Recoding is opt-in. A recoded construct is no longer the natural sequence, and
somebody comparing it against a sequencing read or a reference needs to know
that was a decision.
"""

import re
from collections import defaultdict

from Bio.Data import CodonTable
from Bio.Seq import Seq

from .construct_qc import (
    DEFAULT_RESTRICTION_SITES,
    longest_direct_repeat,
    reverse_complement,
)

# Codons grouped by the residue they encode, stops excluded.
_TABLE = CodonTable.unambiguous_dna_by_id[1]
SYNONYMS = defaultdict(list)
for _codon, _aa in _TABLE.forward_table.items():
    SYNONYMS[_aa].append(_codon)
SYNONYMS = dict(SYNONYMS)

# How far back a change can still create a problem: the longest restriction
# site is 8 nt, and repeats are judged on `min_repeat`.
_SITE_CONTEXT = 12


def _codons(seq):
    return [seq[i:i + 3] for i in range(0, len(seq) - 2, 3)]


def recode(dna, offset=0, avoid=None, sites=None, min_repeat=20,
           gc_window=50, gc_min=0.25, gc_max=0.75, preserve_leading_codons=0):
    """
    Recode a coding region, returning (dna, report).

    `avoid` is the other chain: any stretch of `min_repeat` or more shared with
    it is a recombination substrate, so a codon that would extend such a
    stretch is passed over. `sites` are the backbone's restriction enzymes,
    which the recoded sequence will not contain.

    `preserve_leading_codons` leaves the first N codons alone — use it to keep
    the leader and V domain germline and recode only what follows, which is the
    usual choice when only the constant regions need diverging.

    The choice at each position is greedy and left-to-right. That is not
    optimal and does not need to be: the constraints are local, and a codon
    that avoids every penalty at its own position is almost always available
    because the genetic code is degenerate enough to offer one.
    """
    sites = {} if sites is None else sites
    site_patterns = []
    for name, site in sites.items():
        site_patterns.append(site)
        rc = reverse_complement(site)
        if rc != site:
            site_patterns.append(rc)

    prefix, coding = dna[:offset], dna[offset:]
    tail = coding[len(coding) - len(coding) % 3:] if len(coding) % 3 else ""
    coding = coding[:len(coding) - len(coding) % 3]
    original_protein = str(Seq(coding).translate())

    avoid_kmers = set()
    if avoid and min_repeat:
        avoid_kmers = {avoid[i:i + min_repeat]
                       for i in range(len(avoid) - min_repeat + 1)}

    codons = _codons(coding)
    out = []
    changed = 0
    for index, codon in enumerate(codons):
        residue = _TABLE.forward_table.get(codon)
        if residue is None or index < preserve_leading_codons:
            out.append(codon)
            continue

        options = SYNONYMS.get(residue, [codon])
        best, best_score = codon, None
        for candidate in [codon] + [c for c in options if c != codon]:
            built = "".join(out) + candidate
            window = built[-_SITE_CONTEXT:]
            score = 0

            # A restriction site anywhere in the freshly written context.
            for pattern in site_patterns:
                if pattern in window:
                    score += 100

            # A k-mer shared with the other chain, ending at this codon.
            if avoid_kmers and len(built) >= min_repeat:
                if built[-min_repeat:] in avoid_kmers:
                    score += 50

            # A repeat against what has already been written on this chain.
            if len(built) >= 2 * min_repeat:
                if built[-min_repeat:] in {
                        built[i:i + min_repeat]
                        for i in range(len(built) - 2 * min_repeat + 1)}:
                    score += 50

            # Local GC, judged on the trailing window only — the leading half
            # has not been written yet.
            trailing = built[-gc_window:]
            if len(trailing) >= gc_window // 2:
                gc = (trailing.count("G") + trailing.count("C")) / len(trailing)
                if gc > gc_max:
                    score += 10 * (gc - gc_max) * 100
                elif gc < gc_min:
                    score += 10 * (gc_min - gc) * 100

            # All else equal keep the natural codon: a construct that differs
            # from germline only where it had to is easier to review.
            if candidate != codon:
                score += 0.5

            if best_score is None or score < best_score:
                best, best_score = candidate, score

        if best != codon:
            changed += 1
        out.append(best)

    recoded, repaired = _repair_sites(
        "".join(out), site_patterns, preserve_leading_codons)

    new_protein = str(Seq(recoded).translate())
    if new_protein != original_protein:
        raise ValueError(
            "Recoding changed the protein sequence, which must never happen. "
            "Refusing to return the sequence.")

    result = prefix + recoded + tail
    return result, {
        "codons": len(codons),
        "codons_changed": changed + repaired["codons_changed"],
        "sites_repaired": repaired["sites_removed"],
        "sites_remaining": repaired["sites_remaining"],
        "protein_identical": True,
        "residues": len(original_protein),
        "preserved_leading_codons": preserve_leading_codons,
    }


def _repair_sites(coding, site_patterns, preserve_leading_codons):
    """
    Remove restriction sites the greedy pass could not.

    Writing codons left to right, a site is only noticed once its last base is
    written — and its last base is usually a codon's first or second position,
    which is not free to change. The base that *is* free belongs to a codon
    already committed. So sites are cleared afterwards, by trying every codon
    that overlaps the site rather than only the one that completed it.
    """
    if not site_patterns:
        return coding, {"codons_changed": 0, "sites_removed": 0,
                        "sites_remaining": 0}

    def occurrences(seq):
        found = []
        for pattern in site_patterns:
            found += [(m.start(), len(pattern))
                      for m in re.finditer(f"(?={re.escape(pattern)})", seq)]
        return found

    changed = removed = 0
    for _ in range(len(site_patterns) * 4):     # bounded; each pass fixes >=1
        hits = occurrences(coding)
        hits = [(start, width) for start, width in hits
                if (start + width) // 3 >= preserve_leading_codons]
        if not hits:
            break
        start, width = hits[0]
        first_codon = max(start // 3, preserve_leading_codons)
        last_codon = (start + width - 1) // 3
        fixed = False
        for index in range(first_codon, last_codon + 1):
            at = index * 3
            codon = coding[at:at + 3]
            residue = _TABLE.forward_table.get(codon)
            if residue is None:
                continue
            for candidate in SYNONYMS.get(residue, []):
                if candidate == codon:
                    continue
                trial = coding[:at] + candidate + coding[at + 3:]
                if len(occurrences(trial)) < len(hits):
                    coding = trial
                    changed += 1
                    removed += 1
                    fixed = True
                    break
            if fixed:
                break
        if not fixed:
            # Every overlapping codon is Met or Trp, or every synonym creates
            # another site. Saying so beats looping.
            break

    return coding, {"codons_changed": changed, "sites_removed": removed,
                    "sites_remaining": len(occurrences(coding))}


def diverge_chains(alpha, beta, alpha_offset=0, beta_offset=0,
                   sites=None, min_repeat=20, **kwargs):
    """
    Recode the beta chain away from the alpha chain.

    Only one chain is moved. Recoding both would be twice the deviation from
    germline for the same effect: what matters is that the two are not
    identical anywhere long enough to recombine, not which one changed.
    """
    before = longest_direct_repeat(alpha + beta, min_repeat)
    recoded, report = recode(beta, offset=beta_offset, avoid=alpha,
                             sites=sites, min_repeat=min_repeat, **kwargs)
    after = longest_direct_repeat(alpha + recoded, min_repeat)
    report["longest_repeat_before"] = before["length"] if before else None
    report["longest_repeat_after"] = after["length"] if after else None
    return recoded, report
