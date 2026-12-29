"""Vendor-facing checks: what a synthesis house rejects, not what translates."""

from src.construct_qc import (
    DEFAULT_RESTRICTION_SITES,
    g_quadruplexes,
    homopolymer_runs,
    longest_direct_repeat,
    restriction_sites,
    reverse_complement,
    vendor_checks,
    windowed_gc,
)

def _clean_sequence(length=900, seed=7):
    """
    Balanced-GC sequence with no repeat, homopolymer or site by construction.

    Built rather than written out: a hand-typed "clean" sequence is easy to get
    wrong — the first attempt here was a motif repeated three times, which is
    precisely what longest_direct_repeat exists to find.
    """
    import random
    rng = random.Random(seed)
    seq = []
    while len(seq) < length:
        base = rng.choice("ACGT")
        if len(seq) >= 3 and all(b == base for b in seq[-3:]):
            continue
        seq.append(base)
    return "".join(seq)


CLEAN = _clean_sequence()


def test_windowed_gc_catches_a_local_extreme_a_global_figure_hides():
    seq = CLEAN[:400] + "GC" * 40 + CLEAN[400:800]
    overall = (seq.count("G") + seq.count("C")) / len(seq)
    assert 0.25 < overall < 0.75, "the overall figure should look fine"
    result = windowed_gc(seq, window=50)
    assert result["max"] > 0.75
    assert result["violations"], "a 80 bp GC block should trip a 50 bp window"


def test_overlapping_bad_windows_merge_into_one_finding():
    """
    Windows overlap by all but one base, so one bad stretch trips dozens of
    them. Reporting each offset separately buries the finding.
    """
    seq = CLEAN[:300] + "GC" * 60 + CLEAN[300:600]
    result = windowed_gc(seq, window=50)
    assert len(result["violations"]) == 1


def test_short_sequence_yields_no_windows_rather_than_an_error():
    assert windowed_gc("ACGT" * 5, window=50)["n_windows"] == 0


def test_homopolymer_limits_do_not_fire_on_ordinary_sequence():
    assert homopolymer_runs(CLEAN) == []


def test_homopolymer_runs_are_found_with_their_position():
    hits = homopolymer_runs("CGTC" + "A" * 12 + "CGTC")
    assert len(hits) == 1
    assert hits[0]["base"] == "A" and hits[0]["length"] == 12
    assert hits[0]["start"] == 4


def test_gc_runs_are_held_to_a_tighter_limit_than_at():
    assert homopolymer_runs("ACAT" + "G" * 7 + "ACAT")
    assert not homopolymer_runs("ACGA" + "T" * 7 + "AGCA")


def test_a_single_gggg_is_not_a_quadruplex():
    """Every natural coding sequence contains GGGG; flagging it is noise."""
    assert g_quadruplexes("ACGT" + "GGGG" + "ACGTACGT") == []


def test_four_g_tracts_with_short_loops_are_a_quadruplex():
    assert g_quadruplexes("AA" + "GGGA" * 3 + "GGG" + "AA")


def test_longest_direct_repeat_finds_the_repeat_and_both_positions():
    unit = CLEAN[:24]
    hit = longest_direct_repeat(CLEAN[100:200] + unit + CLEAN[300:400] + unit,
                                minimum=20)
    assert hit is not None
    assert hit["length"] >= len(unit)
    assert hit["first_at"] < hit["second_at"]


def test_no_repeat_reported_below_the_threshold():
    assert longest_direct_repeat(CLEAN[:200], minimum=40) is None


def test_restriction_sites_are_found_on_both_strands():
    """Type IIS enzymes are asymmetric and cut whichever way round they sit."""
    forward = CLEAN[:40] + DEFAULT_RESTRICTION_SITES["BsaI"] + CLEAN[40:80]
    reverse = CLEAN[:40] + reverse_complement(
        DEFAULT_RESTRICTION_SITES["BsaI"]) + CLEAN[40:80]
    assert "BsaI" in restriction_sites(forward)
    assert "BsaI" in restriction_sites(reverse)


def test_sites_are_reported_but_not_judged_when_no_backbone_is_named():
    seq = "ATG" + DEFAULT_RESTRICTION_SITES["EcoRI"] + CLEAN
    result = vendor_checks(seq)  # no backbone named
    assert "EcoRI" in result["restriction_sites"]
    assert result["restriction_sites_enforced"] is False
    assert not any("EcoRI" in issue for issue in result["issues"])


def test_naming_the_backbone_turns_a_site_into_a_failure():
    seq = "ATG" + DEFAULT_RESTRICTION_SITES["EcoRI"] + CLEAN
    result = vendor_checks(seq, sites={"EcoRI": "GAATTC"})
    assert result["restriction_sites_enforced"] is True
    assert any("EcoRI" in issue for issue in result["issues"])
    assert not result["passed"]


def test_a_clean_sequence_passes():
    result = vendor_checks(CLEAN)
    assert result["passed"], result["issues"]
