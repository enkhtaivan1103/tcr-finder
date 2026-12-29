"""Synthesis-vendor checks for an assembled construct.

`TCRAssembler.check_construct` answers whether a sequence would *translate*:
frame, internal stops, a start codon, global GC. Those are necessary and they
are not what a synthesis vendor rejects on. A construct can be a flawless open
reading frame and still come back as "not manufacturable", or be manufactured
and then recombine in the vector.

Four checks separate the two, and all four are reported with the offending
position so a failure can be acted on rather than merely known about:

* **Windowed GC.** A construct can sit at a comfortable 55% overall while
  carrying a 50 bp stretch at 80%. Assembly happens on oligos, so the local
  figure is what fails, and vendors quote their limits per window.
* **Homopolymer runs.** Long single-base runs cause polymerase slippage during
  oligo synthesis and again during sequencing verification. G and C runs get a
  slightly tighter limit than A and T, which are more tolerated.
* **G-quadruplexes**, checked as the motif that actually forms one — four G
  tracts separated by short loops — not as a single run of Gs. Every natural
  coding sequence contains GGGG somewhere; flagging that is noise, and noise
  in a QC block is worse than an absent check because it trains the reader to
  scroll past.
* **Direct repeats.** Two identical stretches in one construct are a
  recombination substrate — in the vector, in the packaging cell line, and in
  a lentivirus, where the reverse transcriptase template-switches between them
  and deletes what lies in between. A bicistronic TCR is the shape most at
  risk: two chains of the same fold, joined by a 2A, and if both are coded
  from the same codon table their shared stretches line up.
* **Restriction sites.** Whichever enzymes the destination vector uses have to
  be absent from the insert. Which those are is a property of the backbone, not
  of the TCR, so passing no list *reports* what was found without calling any
  of it a problem — a 1.8 kb natural sequence contains several common sites and
  none of them matter until a vector is chosen. Name the enzymes and they
  become failures. Asymmetric type IIS sites are searched on both strands.

Nothing here rewrites the sequence. A silent fix would change a construct after
the point at which it was reviewed.
"""

import re

# Enzymes common to TCR expression backbones, plus the type IIS enzymes used
# for Golden Gate. Recognition sites only; overhangs do not matter for a
# presence check. Palindromic sites match their own reverse complement, so
# searching one strand finds them; the type IIS sites do not, and are searched
# on both.
DEFAULT_RESTRICTION_SITES = {
    "EcoRI": "GAATTC",
    "BamHI": "GGATCC",
    "XhoI": "CTCGAG",
    "SalI": "GTCGAC",
    "HindIII": "AAGCTT",
    "XbaI": "TCTAGA",
    "NheI": "GCTAGC",
    "AgeI": "ACCGGT",
    "MluI": "ACGCGT",
    "NotI": "GCGGCCGC",
    "AscI": "GGCGCGCC",
    "PmeI": "GTTTAAAC",
    "BsaI": "GGTCTC",
    "BsmBI": "CGTCTC",
    "SapI": "GCTCTTC",
}

_COMPLEMENT = str.maketrans("ACGT", "TGCA")

# Vendor-ish defaults. Every one is a keyword argument because the real limit
# belongs to whoever is quoting the order.
GC_WINDOWS = (50, 100)
GC_MIN, GC_MAX = 0.25, 0.75
MAX_HOMOPOLYMER = 9
MAX_G_RUN = 6
MIN_REPORTED_REPEAT = 20

# Four G tracts of three or more, separated by loops of one to seven bases.
# This is the arrangement that stacks into a quadruplex; an isolated GGGG is
# not, and appears in essentially every gene.
G_QUADRUPLEX = re.compile(r"(?=(G{3,}[ACGT]{1,7}){3,}G{3,})")


def reverse_complement(seq):
    return seq.translate(_COMPLEMENT)[::-1]


def gc_fraction(seq):
    if not seq:
        return 0.0
    return (seq.count("G") + seq.count("C")) / len(seq)


def windowed_gc(seq, window=50, gc_min=GC_MIN, gc_max=GC_MAX):
    """
    Worst GC window, and every window outside the band.

    Uses a rolling count rather than re-summing each window: a construct is a
    few kilobases and this runs on every assembly.
    """
    if len(seq) < window:
        return {"window": window, "n_windows": 0, "violations": [],
                "min": None, "max": None}

    count = sum(1 for base in seq[:window] if base in "GC")
    best = worst = count
    best_at = worst_at = 0
    violations = []
    for start in range(1, len(seq) - window + 1):
        if seq[start - 1] in "GC":
            count -= 1
        if seq[start + window - 1] in "GC":
            count += 1
        if count < worst:
            worst, worst_at = count, start
        if count > best:
            best, best_at = count, start

    # Report maximal runs of offending windows rather than every offset, so a
    # single bad stretch is one finding and not two hundred.
    # Windows overlap by all but one base, so one bad stretch trips dozens of
    # them at slightly different offsets. Mark the nucleotides any bad window
    # covers and report the maximal covered runs, which turns that back into
    # one finding per region.
    covered = bytearray(len(seq))
    count = sum(1 for base in seq[:window] if base in "GC")
    for start in range(0, len(seq) - window + 1):
        if start:
            if seq[start - 1] in "GC":
                count -= 1
            if seq[start + window - 1] in "GC":
                count += 1
        fraction = count / window
        if fraction < gc_min or fraction > gc_max:
            for i in range(start, start + window):
                covered[i] = 1

    run_start = None
    for i, flag in enumerate(covered):
        if flag and run_start is None:
            run_start = i
        elif not flag and run_start is not None:
            violations.append((run_start, i))
            run_start = None
    if run_start is not None:
        violations.append((run_start, len(seq)))

    return {
        "window": window,
        "n_windows": len(seq) - window + 1,
        "min": round(worst / window, 4), "min_at": worst_at,
        "max": round(best / window, 4), "max_at": best_at,
        "violations": violations,
    }


def g_quadruplexes(seq):
    """Positions of G-quadruplex-forming motifs, on both strands."""
    found = [{"strand": "+", "start": m.start()}
             for m in G_QUADRUPLEX.finditer(seq)]
    rc = reverse_complement(seq)
    found += [{"strand": "-", "start": len(seq) - m.start()}
              for m in G_QUADRUPLEX.finditer(rc)]
    return found


def homopolymer_runs(seq, max_run=MAX_HOMOPOLYMER, max_g_run=MAX_G_RUN):
    """
    Single-base runs at or over the limit, as (base, start, length).

    G and C are held to `max_g_run`, which is tighter than A and T but not so
    tight that ordinary coding sequence trips it.
    """
    findings = []
    for match in re.finditer(r"(A+|C+|G+|T+)", seq):
        base = match.group()[0]
        length = len(match.group())
        limit = max_g_run if base in "GC" else max_run
        if length >= limit:
            findings.append({"base": base, "start": match.start(),
                             "length": length, "limit": limit})
    return findings


def longest_direct_repeat(seq, minimum=MIN_REPORTED_REPEAT):
    """
    The longest sequence occurring more than once, and where it occurs.

    Binary search on length over a k-mer set: O(n log n) rather than the O(n^2)
    of comparing every pair, which matters because this runs on every assembly
    and a TCR construct is ~1.7 kb.

    Only exact repeats are found. An inexact repeat also recombines, and a
    homology-aware search is a different tool; what is reported here is a floor
    on the problem, not a clearance.
    """
    def repeat_of_length(k):
        if k <= 0 or k > len(seq):
            return None
        seen = {}
        for i in range(len(seq) - k + 1):
            kmer = seq[i:i + k]
            if kmer in seen:
                return kmer, seen[kmer], i
            seen[kmer] = i
        return None

    low, high, found = minimum, len(seq) // 2, None
    while low <= high:
        mid = (low + high) // 2
        hit = repeat_of_length(mid)
        if hit:
            found, low = hit, mid + 1
        else:
            high = mid - 1

    if not found:
        return None
    kmer, first, second = found
    return {"sequence": kmer, "length": len(kmer),
            "first_at": first, "second_at": second}


def restriction_sites(seq, sites=None):
    """Which of `sites` appear, with positions. Both strands, deduplicated."""
    sites = DEFAULT_RESTRICTION_SITES if sites is None else sites
    found = {}
    for name, site in sites.items():
        positions = [m.start() for m in re.finditer(f"(?={site})", seq)]
        rc = reverse_complement(site)
        if rc != site:
            positions += [m.start() for m in re.finditer(f"(?={rc})", seq)]
        if positions:
            found[name] = {"site": site, "positions": sorted(set(positions)),
                           "count": len(set(positions))}
    return found


def vendor_checks(seq, sites=None, gc_windows=GC_WINDOWS,
                  gc_min=GC_MIN, gc_max=GC_MAX,
                  max_homopolymer=MAX_HOMOPOLYMER, max_g_run=MAX_G_RUN,
                  min_repeat=MIN_REPORTED_REPEAT):
    """
    Run every manufacturability check and return findings plus prose issues.

    `passed` here means "no vendor-facing objection found", which is narrower
    than "will be accepted": vendors apply their own thresholds and some apply
    checks not modelled here.
    """
    seq = (seq or "").upper()
    issues = []

    gc_by_window = {}
    for window in gc_windows:
        result = windowed_gc(seq, window, gc_min, gc_max)
        gc_by_window[window] = result
        for start, end in result["violations"]:
            fraction = gc_fraction(seq[start:end])
            issues.append(
                f"GC is {fraction:.0%} over nt {start}-{end} "
                f"({window} bp windows outside {gc_min:.0%}-{gc_max:.0%}); "
                f"vendors assemble from oligos, so a local extreme fails even "
                f"when the overall figure is fine.")

    runs = homopolymer_runs(seq, max_homopolymer, max_g_run)
    for run in runs:
        issues.append(
            f"{run['length']}x{run['base']} homopolymer at nt {run['start']} "
            f"(limit {run['limit']} for {run['base']}) — risks polymerase "
            f"slippage during oligo synthesis and during sequence "
            f"verification.")

    quadruplexes = g_quadruplexes(seq)
    for hit in quadruplexes:
        issues.append(
            f"G-quadruplex motif at nt {hit['start']} on the {hit['strand']} "
            f"strand — four G tracts with short loops, which can stall both "
            f"synthesis and transcription.")

    repeat = longest_direct_repeat(seq, min_repeat)
    if repeat:
        issues.append(
            f"{repeat['length']} nt direct repeat at nt {repeat['first_at']} "
            f"and {repeat['second_at']}. Identical stretches recombine, and in "
            f"a lentivirus everything between them can be deleted. Coding the "
            f"two chains from different codon tables breaks them up.")

    # With no enzyme list the backbone is unknown, so sites are reported and
    # not judged. Naming enzymes is the statement that they matter.
    enzymes = restriction_sites(seq, sites)
    if sites is not None:
        for name, hit in enzymes.items():
            issues.append(
                f"{name} site ({hit['site']}) present {hit['count']}x at "
                f"{hit['positions'][:5]} — the chosen backbone uses {name}, so "
                f"this has to be recoded out.")

    return {
        "passed": not issues,
        "issues": issues,
        "length": len(seq),
        "gc_content": round(gc_fraction(seq), 4),
        "gc_windows": gc_by_window,
        "homopolymers": runs,
        "g_quadruplexes": quadruplexes,
        "longest_repeat": repeat,
        "restriction_sites": enzymes,
        "restriction_sites_enforced": sites is not None,
    }
