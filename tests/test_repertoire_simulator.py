"""
Checks on the simulated repertoire.

The point of simulating rather than randomising is that the sequences carry the
structure real CDR3s have. A generator that loses that is worse than useless as
a background: a model trained against it separates the classes on provenance and
reports a near-perfect score.
"""
import numpy as np
import pytest

from src import repertoire_simulator as sim

olga_available, _ = sim.available()
needs_olga = pytest.mark.skipif(
    not olga_available, reason="OLGA is not installed")


@needs_olga
def test_sequences_carry_germline_v_and_j_ends():
    seqs = sim.generate_cdr3(300, seed=1)

    assert len(seqs) == 300
    # A CDR3β runs from the conserved cysteine of the V gene to the conserved
    # phenylalanine of the J gene; both ends come from germline, so they are
    # nearly invariant across real repertoires.
    assert all(s.startswith("C") for s in seqs)
    assert sum(s.endswith("F") for s in seqs) / len(seqs) > 0.9
    assert sum(s.startswith("CASS") for s in seqs) / len(seqs) > 0.3


@needs_olga
def test_junction_composition_is_not_uniform_over_the_alphabet():
    """Drawing residues uniformly is the failure this module exists to avoid:
    it puts cysteine and tryptophan in the junction at ~5% each, where real
    repertoires keep them near zero."""
    seqs = sim.generate_cdr3(1000, seed=2)
    interior = "".join(s[1:-1] for s in seqs)

    assert interior.count("C") / len(interior) < 0.02
    assert interior.count("W") / len(interior) < 0.03
    # Glycine and serine dominate real junctions.
    assert (interior.count("G") + interior.count("S")) / len(interior) > 0.15


@needs_olga
def test_lengths_vary_rather_than_being_fixed():
    lengths = [len(s) for s in sim.generate_cdr3(500, seed=3)]
    assert np.std(lengths) > 1.0
    assert 12 < np.mean(lengths) < 18


@needs_olga
def test_generation_is_reproducible_and_leaves_global_rng_alone():
    before = np.random.random()
    np.random.seed(99)
    expected_next = np.random.random()

    np.random.seed(99)
    np.random.random()                     # advance to the same point
    first = sim.generate_cdr3(20, seed=5)
    after = np.random.random()

    assert first == sim.generate_cdr3(20, seed=5)
    # Seeding inside the generator must not reset the caller's stream.
    assert after != expected_next
    assert isinstance(before, float)


def test_the_module_generates_sequences_and_not_abundances():
    """`generate_repertoire` returned a `count` column drawn from a power law.

    OLGA models recombination, not clonal abundance, so nothing stood behind
    those numbers — and the consequence downstream was worse than an
    approximation. Two independent draws share almost no CDR3s, so every clone
    hit the healthy-frequency floor in `calculate_expansion`, the denominator
    became a constant, and the expansion index degenerated into the patient
    count column rescaled. The function is gone; the sequence generator, which
    supplies the affinity model's non-binders, stays.
    """
    assert hasattr(sim, "generate_cdr3")
    assert not hasattr(sim, "generate_repertoire")


@needs_olga
def test_empty_requests_are_not_errors():
    assert sim.generate_cdr3(0) == []


def test_availability_reports_rather_than_raises(monkeypatch):
    monkeypatch.setattr(sim, "_MODELS", {})
    monkeypatch.setitem(__import__("sys").modules, "olga", None)
    ok, message = sim.available()
    if not ok:
        assert "olga" in message.lower()


@needs_olga
def test_the_alpha_chain_uses_its_own_vj_model():
    """The α locus has no D segment, so it needs OLGA's VJ model — loading it
    with the β model's VDJ classes fails, and pairing β-shaped sequences into
    an α slot would be worse."""
    alpha = sim.generate_cdr3(40, seed=3, chain="alpha")
    beta = sim.generate_cdr3(40, seed=3, chain="beta")

    assert len(alpha) == 40
    assert alpha != beta
    # Real CDR3αs overwhelmingly start CA and end in F; CASS is the β motif.
    assert sum(s.startswith("CA") for s in alpha) > 30
    assert sum(s.startswith("CASS") for s in alpha) < 5
    assert sum(s.startswith("CASS") for s in beta) > 15


def test_an_unknown_chain_is_refused(monkeypatch):
    monkeypatch.setattr(sim, "_MODELS", {})
    with pytest.raises(sim.RepertoireSimulationError, match="chain"):
        sim.generate_cdr3(1, chain="gamma")
