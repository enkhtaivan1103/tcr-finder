from src.sequence_grouping import (
    cluster_by_edit_distance,
    dominant_family_fraction,
    grouping_summary,
    make_groups,
)


def test_identical_sequences_group_together():
    labels = cluster_by_edit_distance(["CASSLGETQYF", "CASSLGETQYF"])
    assert labels[0] == labels[1]


def test_substitution_and_indel_neighbours_group_together():
    seqs = [
        "CASSLGETQYF",   # reference
        "CASSLGETQYW",   # substitution
        "CASSLGETQY",    # deletion
        "CASSLGETQYFF",  # insertion
    ]
    labels = cluster_by_edit_distance(seqs)
    assert len(set(labels)) == 1


def test_distant_sequences_stay_separate():
    labels = cluster_by_edit_distance(["CASSLGETQYF", "CAWWWWWWWWF", "CQQQQQQQQQF"])
    assert len(set(labels)) == 3


def test_empty_input():
    assert cluster_by_edit_distance([]) == []


def test_cdr3_mode_groups_exact_duplicates_only():
    seqs = ["AAAAAAAA", "AAAAAAAA", "AAAAAAAB"]
    labels, info = make_groups(seqs, mode="cdr3")
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
    assert info["mode"] == "cdr3"
    assert info["fell_back"] is False


def test_similarity_mode_falls_back_when_one_cluster_dominates():
    """Single-linkage chaining can absorb a whole repertoire into one
    component, which cannot be split; that must degrade to CDR3 grouping
    rather than produce an unusable split."""
    chain = ["A" * 10]
    for i in range(30):
        s = list("A" * 10)
        s[i % 10] = "C"
        chain.append("".join(s))

    labels, info = make_groups(chain, mode="similarity")
    assert info["fell_back"] is True
    assert info["mode"] == "cdr3"
    assert "note" in info
    assert len(set(labels)) == len(set(chain))


def test_similarity_mode_kept_when_clusters_are_balanced():
    seqs = ["AAAAAAAA", "AAAAAAAC", "GGGGGGGG", "GGGGGGGC",
            "TTTTTTTT", "TTTTTTTC", "WWWWWWWW", "WWWWWWWC"]
    labels, info = make_groups(seqs, mode="similarity")
    assert info["fell_back"] is False
    assert info["mode"] == "similarity"
    assert len(set(labels)) == 4


def test_summary_counts():
    s = grouping_summary([0, 0, 1, 2])
    assert s["n_sequences"] == 4
    assert s["n_clusters"] == 3
    assert s["largest_cluster"] == 2
    assert s["singletons"] == 2


def test_mutational_scan_is_reported_as_one_family():
    """A library built by substituting one position of a single receptor is
    what makes a binder/non-binder model separable on sequence alone."""
    scan = ["CASSLGETQYF"[:i] + aa + "CASSLGETQYF"[i + 1:]
            for i in range(1, 10) for aa in "ACDEFGHIKLMNPQRSTVWY"]
    assert dominant_family_fraction(scan) > 0.9


def test_unrelated_sequences_have_no_dominant_family():
    seqs = ["CASSLGETQYF", "CAVMDSNYQLIW", "CASSYSLGYTF", "CAWGQGTLVTVSS",
            "CASSLAPGTTNEKLFF", "CAASGGSYIPTF"]
    assert dominant_family_fraction(seqs) < 0.5


def test_empty_input_has_no_fraction():
    assert dominant_family_fraction([]) is None
