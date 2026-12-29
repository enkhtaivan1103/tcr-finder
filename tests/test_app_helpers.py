import pandas as pd
import pytest

from src.app_helpers import DataBundle, load_data

SMALL = dict(n_synth=200)


def _write_repertoire(path, sequences):
    pd.DataFrame({"cdr3": sequences,
                  "count": range(1, len(sequences) + 1)}).to_csv(path, index=False)
    return str(path)


def test_synthetic_mode_trains_but_never_ranks():
    """Synthetic mode used to ship a matching patient and healthy repertoire so
    the ranking had something to find. What it found was what the generator had
    planted, so both repertoires are gone: the library trains, and candidate
    ranking is off."""
    bundle = load_data(library_source="synthetic")
    assert bundle.can_train
    assert bundle.is_synthetic_library
    assert bundle.patient is None
    assert bundle.healthy is None
    assert not bundle.can_rank_candidates
    assert any("Candidate ranking is off" in w for w in bundle.warnings)


def test_large_synthetic_library_scales_with_the_requested_size():
    bundle = load_data(library_source="synthetic", large_synthetic=True, **SMALL)
    assert len(bundle.library) >= 200
    assert bundle.is_synthetic_library


def test_real_library_without_repertoires_yields_none_not_substitutes():
    """
    The failure this guards against: quietly generating synthetic repertoires
    for a real library produces a full, plausible candidate table built on
    invented clones.
    """
    bundle = load_data(library_source="real", repertoire_source="upload")
    assert bundle.patient is None
    assert bundle.healthy is None
    assert not bundle.can_rank_candidates
    assert any("Upload both" in w for w in bundle.warnings)


def test_real_library_is_not_reported_as_synthetic():
    bundle = load_data(library_source="real", repertoire_source="upload")
    if bundle.can_train:
        assert not bundle.is_synthetic_library
        assert "Local database" in bundle.library_origin


@pytest.mark.parametrize("removed", ["synthetic", "simulated"])
def test_generated_repertoire_sources_are_refused_outright(removed):
    """Both stand-ins were removed rather than deprecated. Asking for one has
    to raise: silently falling back to `upload` would leave a caller that
    expected a repertoire holding None and calling it a user error."""
    with pytest.raises(ValueError, match="repertoire_source"):
        load_data(library_source="real", repertoire_source=removed)


def test_uploaded_repertoires_are_used_as_given(tmp_path):
    patient = _write_repertoire(tmp_path / "p.csv", ["CASSLGETQYF", "CASSAAAAF"])
    healthy = _write_repertoire(tmp_path / "h.csv", ["CASSLGETQYF"])

    bundle = load_data(library_source="real", repertoire_source="upload",
                       patient_file=patient, healthy_file=healthy)
    assert bundle.can_rank_candidates
    assert list(bundle.patient["cdr3"]) == ["CASSLGETQYF", "CASSAAAAF"]
    assert bundle.repertoire_origin.startswith("Uploaded")
    assert not any("Upload both" in w for w in bundle.warnings)


def test_one_uploaded_repertoire_is_not_enough(tmp_path):
    """Expansion is a patient-vs-healthy comparison; one side alone cannot be
    silently paired with a generated partner."""
    patient = _write_repertoire(tmp_path / "p.csv", ["CASSLGETQYF"])
    bundle = load_data(library_source="real", repertoire_source="upload",
                       patient_file=patient, healthy_file=None)
    assert not bundle.can_rank_candidates


def _write_library(path, rows=3, columns=("cdr3", "epitope", "peptide",
                                          "mhc_allele")):
    frame = pd.DataFrame({
        "cdr3": [f"CASSLGETQ{i}F" for i in range(rows)],
        "epitope": ["NY-ESO-1"] * rows,
        "peptide": ["SLLMWITQC"] * rows,
        "mhc_allele": ["HLA-A*02:01"] * rows,
    })[list(columns)]
    frame.to_csv(path, index=False)
    return str(path)


def test_custom_upload_without_a_file_does_not_fall_back_to_the_local_database():
    """Selecting upload and choosing nothing must not silently train on the
    local database — the user would never know which set they used."""
    bundle = load_data(library_source="upload", repertoire_source="upload")
    assert bundle.library is None
    assert not bundle.can_train
    assert any("Choose a library CSV" in w for w in bundle.warnings)


def test_custom_upload_is_read_and_labelled_as_custom(tmp_path):
    path = _write_library(tmp_path / "lib.csv", rows=5)
    bundle = load_data(library_source="upload", repertoire_source="upload",
                       library_file=path)
    assert bundle.can_train
    assert len(bundle.library) == 5
    assert "Custom upload" in bundle.library_origin
    assert not bundle.is_synthetic_library


def test_custom_upload_missing_a_required_column_is_rejected_by_name(tmp_path):
    path = _write_library(tmp_path / "lib.csv", columns=("cdr3", "peptide"))
    bundle = load_data(library_source="upload", repertoire_source="upload",
                       library_file=path)
    assert bundle.library is None
    assert any("epitope" in w for w in bundle.warnings)


def test_custom_upload_without_pmhc_columns_still_trains_specificity(tmp_path):
    path = _write_library(tmp_path / "lib.csv", columns=("cdr3", "epitope"))
    bundle = load_data(library_source="upload", repertoire_source="upload",
                       library_file=path)
    assert bundle.can_train
    assert any("affinity model cannot" in w for w in bundle.warnings)


def test_local_database_ignores_a_stray_library_file(tmp_path):
    """`real` means the local build; a leftover upload must not override it."""
    path = _write_library(tmp_path / "other.csv", rows=2)
    bundle = load_data(library_source="real", repertoire_source="upload",
                       library_file=path)
    if bundle.can_train:
        assert "Local database" in bundle.library_origin
        assert len(bundle.library) != 2


def test_unknown_sources_are_rejected():
    with pytest.raises(ValueError):
        load_data(library_source="whatever")
    with pytest.raises(ValueError):
        load_data(library_source="real", repertoire_source="whatever")


def test_missing_local_database_explains_how_to_build_one(monkeypatch):
    monkeypatch.setattr("src.app_helpers.REAL_LIBRARY_PATH",
                        "data/does_not_exist.csv")
    bundle = load_data(library_source="real", repertoire_source="upload")
    assert bundle.library is None
    assert not bundle.can_train
    assert any("src.data_loader" in w for w in bundle.warnings)


def test_bundle_reports_what_it_can_do():
    empty = DataBundle(library=None, patient=None, healthy=None,
                       library_origin="Real — unavailable",
                       repertoire_origin="Not supplied")
    assert not empty.can_train
    assert not empty.can_rank_candidates
    assert empty.warnings == []


def test_no_library_source_ever_produces_a_repertoire_on_its_own():
    """The single invariant left after the stand-ins were removed: a repertoire
    exists only if the user supplied the file. Nothing the app can generate —
    random strings, OLGA sequences, the five-row demo — puts a clone count in
    front of the ranking."""
    for library_source in ("synthetic", "real", "upload"):
        bundle = load_data(library_source=library_source)
        assert bundle.patient is None, library_source
        assert bundle.healthy is None, library_source
        assert not bundle.can_rank_candidates, library_source


def test_the_simulator_no_longer_offers_clone_counts():
    """OLGA keeps the job it can do honestly — non-binder sequences — and loses
    the one it could not: abundances. `generate_repertoire` fabricated counts
    from a power law, and at zero overlap between two draws the expansion index
    it fed collapsed to the patient count column rescaled."""
    from src import repertoire_simulator as sim

    assert hasattr(sim, "generate_cdr3")
    assert not hasattr(sim, "generate_repertoire")


@pytest.mark.parametrize("large", [False, True])
def test_synthetic_antigens_carry_their_real_restricting_allele(large):
    """
    Each synthetic antigen must present one peptide on one allele.

    Drawing the allele independently of the antigen paired real epitopes with
    whatever allele came up — MAGE-A4's GVYDGREHTV was offered on HLA-C*03:04 —
    and the affinity tab reported that as the antigen's cognate allele.
    """
    from src.app_helpers import ANTIGEN_PMHC

    bundle = load_data(library_source="synthetic", large_synthetic=large,
                       **SMALL)
    lib = bundle.library[~bundle.library.get(
        "is_control", pd.Series(False, index=bundle.library.index)).fillna(False)]

    for antigen, (peptide, allele) in ANTIGEN_PMHC.items():
        rows = lib[lib["epitope"] == antigen]
        if rows.empty:
            continue
        assert set(rows["peptide"]) == {peptide}, antigen
        assert set(rows["mhc_allele"]) == {allele}, antigen


def test_synthetic_alleles_are_featurisable_class_i():
    """A peptide-allele pair the affinity model cannot featurise trains on nothing."""
    from src.hla_data import get_pseudo_sequence
    from src.app_helpers import ANTIGEN_PMHC

    for antigen, (_, allele) in ANTIGEN_PMHC.items():
        assert get_pseudo_sequence(allele), antigen


# --- Chain pairing --------------------------------------------------------
#
# The alpha chain used to be supplied by a hardcoded default whenever the
# library did not carry one, so a ranked beta clone was folded and synthesised
# against an unrelated alpha. These tests pin the refusal.

def _library(**overrides):
    row = {"cdr3": "CASSYSLGYTF", "v_beta": "TRBV19*01", "j_beta": "TRBJ1-1*01",
           "cdr3_alpha": "CAVMDSNYQLIW", "v_alpha": "TRAV12-1*01",
           "j_alpha": "TRAJ33*01"}
    row.update(overrides)
    return pd.DataFrame([row])


def test_lookup_returns_the_paired_chains_of_a_known_clone():
    from src.app_helpers import lookup_clonotype

    clonotype, problem = lookup_clonotype(_library(), "CASSYSLGYTF")
    assert problem is None
    assert clonotype["cdr3_alpha"] == "CAVMDSNYQLIW"
    assert clonotype["cdr3_beta"] == "CASSYSLGYTF"


def test_lookup_refuses_a_beta_only_clone_rather_than_defaulting():
    from src.app_helpers import lookup_clonotype

    clonotype, problem = lookup_clonotype(
        _library(cdr3_alpha=None, v_alpha=None, j_alpha=None), "CASSYSLGYTF")
    assert clonotype is None
    assert "β-only" in problem


def test_lookup_refuses_a_clone_that_is_not_in_the_library():
    from src.app_helpers import lookup_clonotype

    clonotype, problem = lookup_clonotype(_library(), "CASSLGETQYF")
    assert clonotype is None
    assert "not in the training library" in problem


def test_lookup_prefers_a_complete_row_over_a_partial_one():
    """A clone deposited twice, once with both chains: the usable record wins
    rather than the first one encountered."""
    from src.app_helpers import lookup_clonotype

    library = pd.concat([
        _library(cdr3_alpha=None, v_alpha=None, j_alpha=None),
        _library(),
    ], ignore_index=True)
    clonotype, problem = lookup_clonotype(library, "CASSYSLGYTF")
    assert problem is None
    assert clonotype["cdr3_alpha"] == "CAVMDSNYQLIW"


def test_lookup_says_so_when_the_library_has_no_chain_columns():
    from src.app_helpers import lookup_clonotype

    clonotype, problem = lookup_clonotype(
        pd.DataFrame({"cdr3": ["CASSYSLGYTF"]}), "CASSYSLGYTF")
    assert clonotype is None
    assert "cdr3_alpha" in problem


def test_clinical_controls_are_receptors_not_loose_chains():
    """An alpha CDR3 in the `cdr3` column is trained on as a beta sequence and
    inflates the library's apparent clone count."""
    from src.app_helpers import CLINICAL_CONTROLS

    assert (CLINICAL_CONTROLS["cdr3"] != CLINICAL_CONTROLS["cdr3_alpha"]).all()
    assert CLINICAL_CONTROLS["cdr3"].str.startswith("CAS").all(), (
        "every control's `cdr3` must be the beta chain")
    assert not CLINICAL_CONTROLS["reference"].str.contains("Alpha").any()


def test_the_controls_are_in_the_synthetic_library():
    """The clinical controls used to be spiked into a synthetic patient
    repertoire at counts high enough to head the ranking. That repertoire is
    gone; the controls remain part of the library so the benchmark table can
    still find them."""
    from src.app_helpers import CLINICAL_CONTROLS, generate_synthetic_data

    lib = generate_synthetic_data(n_lib=50)
    assert set(CLINICAL_CONTROLS["cdr3"]) <= set(lib["cdr3"])


def test_the_synthetic_generator_returns_a_library_and_nothing_else():
    """It used to return (library, patient, healthy, planted) — three of which
    were a ranking that arranged its own answer. Only the library survives."""
    from src.app_helpers import generate_synthetic_data

    result = generate_synthetic_data(n_lib=200)
    assert isinstance(result, pd.DataFrame)
    assert "count" not in result.columns, (
        "a clone count here is the abundance the app must not invent")


def test_synthetic_mode_still_carries_its_caveat_to_every_tab():
    """The caveat used to reach only the overview tab, not the tab showing the
    results. It travels as a warning so it lands wherever the numbers do."""
    for large in (False, True):
        bundle = load_data(library_source="synthetic", large_synthetic=large,
                           **SMALL)
        assert any("Synthetic CDR3s are random" in w for w in bundle.warnings)


def test_a_beta_only_row_survives_json_encoding():
    """The alpha columns are empty for most of a real library. httpx encodes
    the training payload with allow_nan=False, so a NaN there aborts the
    request before it is sent and the app reports an unreachable backend."""
    import json

    from src.app_helpers import records_for_json

    library = pd.concat([_library(), _library(
        cdr3="CASSLGETQYF", cdr3_alpha=None, v_alpha=None, j_alpha=None)],
        ignore_index=True)
    records = records_for_json(library)

    encoded = json.dumps(records, allow_nan=False)
    assert '"cdr3_alpha": null' in encoded or '"cdr3_alpha":null' in encoded
    assert records[0]["cdr3_alpha"] == "CAVMDSNYQLIW"


def test_synthetic_sequences_open_with_germline_like_prefixes():
    """Real CDR3s open with germline residues from the V segment: 87.7% of
    CDR3β with CAS, 85.1% of CDR3α with CA — most often CAV, CAA or CAL. The
    generator reproduces those first residues so the demo data is recognisable
    as CDR3s at a glance."""
    from src.app_helpers import (
        ALPHA_PREFIXES, BETA_PREFIX, generate_synthetic_data)

    lib = generate_synthetic_data(n_lib=600)
    generated = lib[~lib["is_control"]]

    assert generated["cdr3"].str.startswith(BETA_PREFIX).all()
    assert generated["cdr3_alpha"].str[:3].isin(ALPHA_PREFIXES).all()

    # All three alpha prefixes must actually appear, or the weighting is broken
    # and every alpha chain opens the same way.
    assert set(generated["cdr3_alpha"].str[:3]) == set(ALPHA_PREFIXES)


def test_the_antigen_motif_survives_and_stays_out_of_the_prefix():
    """The motif is the only signal the specificity model can learn. Writing it
    over the germline prefix would trade one for the other."""
    from src.app_helpers import BETA_PREFIX, generate_synthetic_data

    lib = generate_synthetic_data(n_lib=800)
    mage = lib[(lib["epitope"] == "MAGE-A4") & (~lib["is_control"])]["cdr3"]

    assert mage.str.contains("LGET").any(), "the motif must still be inserted"
    assert not mage.str[:len(BETA_PREFIX)].str.contains("LGET").any()


def test_the_caveat_says_the_data_now_looks_more_real_than_it_is():
    """The prefix makes synthetic sequences pass a glance. That raises the cost
    of mistaking them for data, so the warning has to name it rather than
    describing sequences that no longer look the way it says."""
    from src.app_helpers import SYNTHETIC_CAVEAT

    assert "harder, not easier" in SYNTHETIC_CAVEAT
    assert "fixed length" in SYNTHETIC_CAVEAT


# --- Paired α/β counting -------------------------------------------------
#
# The banner used to call a real library's row count a count of "pairs". Two
# thirds of VDJdb and McPAS is bulk sequencing, one chain per cell, so that
# overstated the paired data threefold — and the paired subset is the only part
# that trains an α/β model or folds into a receptor.

ALPHA_SENTINELS = ["", "   ", "nan", "NaN", "NONE", "na", None, float("nan")]


def _alpha_library(alphas, antigens=None):
    n = len(alphas)
    return pd.DataFrame({
        "cdr3": [f"CASS{i}F" for i in range(n)],
        "epitope": antigens or ["pp65"] * n,
        "cdr3_alpha": alphas,
    })


def test_library_size_counts_records_and_pairs_apart():
    from src.app_helpers import describe_library_size

    described = describe_library_size(
        _alpha_library(["CAVRF", None, "CAVQF", "nan"]))

    assert "4 records" in described
    assert "2 with a paired α chain" in described
    assert "pairs" not in described, "a row count is not a count of pairs"


def test_a_beta_only_library_says_so_rather_than_reporting_zero_pairs():
    """No α column and no paired rows are different answers: a β-only library
    cannot say how many of its clones were sequenced as pairs."""
    from src.app_helpers import describe_library_size, n_paired_alpha

    beta_only = pd.DataFrame({"cdr3": ["CASSF"], "epitope": ["pp65"]})

    assert n_paired_alpha(beta_only) is None
    assert "β-only" in describe_library_size(beta_only)


def test_the_paired_count_matches_the_rows_the_affinity_model_keeps():
    """The number next to the picker is a promise about how much data a paired
    model will see. If the two definitions of a usable α chain drift apart, the
    promise is wrong in whichever direction the drift went."""
    from src.affinity_predictor import TCRAffinityPredictor
    from src.app_helpers import n_paired_alpha

    lib = _alpha_library(ALPHA_SENTINELS + ["CAVRF", "cavqf", " CAVSF "])
    kept = sum(1 for a in lib["cdr3_alpha"]
               if TCRAffinityPredictor._usable_alpha(a) is not None)

    assert n_paired_alpha(lib) == kept == 3


def test_per_antigen_counts_separate_rows_from_receptors():
    """NY-ESO-1's ~30,000 records hold ~40 pairs. One antigen can therefore
    dominate the picker while contributing almost nothing paired, which is only
    visible if the two are counted per antigen."""
    from src.app_helpers import paired_counts_by_antigen

    lib = _alpha_library(
        ["CAVRF", None, None, None, "CAVQF", "CAVSF"],
        antigens=["NY-ESO-1"] * 4 + ["pp65"] * 2)

    counts = paired_counts_by_antigen(lib).set_index("antigen")

    assert counts.loc["NY-ESO-1", "records"] == 4
    assert counts.loc["NY-ESO-1", "paired_alpha"] == 1
    assert counts.loc["pp65", "paired_alpha"] == 2
    # Largest first: the picker's own ordering, so the two read together.
    assert list(counts.index) == ["NY-ESO-1", "pp65"]


def test_per_antigen_counts_can_be_limited_to_a_selection():
    from src.app_helpers import paired_counts_by_antigen

    lib = _alpha_library(["CAVRF", "CAVQF"], antigens=["NY-ESO-1", "pp65"])

    counts = paired_counts_by_antigen(lib, ["pp65"])

    assert list(counts["antigen"]) == ["pp65"]
