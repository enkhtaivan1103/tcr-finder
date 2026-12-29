"""End-to-end checks that run the real Streamlit script.

These catch what unit tests cannot: the app is one long script whose tabs share
a module-level namespace, so a name assigned inside one tab can shadow a value
another tab depends on. That failure only appears once the shadowing branch has
actually executed.
"""
import os

import httpx
import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "app.py")
API_URL = os.getenv("TCR_API_URL", "http://127.0.0.1:8000")


def _backend_online():
    try:
        return httpx.get(API_URL, timeout=2.0).status_code == 200
    except Exception:
        return False


needs_backend = pytest.mark.skipif(
    not _backend_online(), reason=f"no FastAPI backend at {API_URL}")


def _messages(app):
    return " ".join([w.value for w in app.warning] + [i.value for i in app.info])


def _radio(app, label):
    """Look radios up by label; their order shifts as options reveal others."""
    found = [r for r in app.radio if r.label == label]
    assert found, f"no radio labelled {label!r} (have {[r.label for r in app.radio]})"
    return found[0]


def _run(library_label=None, timeout=600):
    app = AppTest.from_file(APP, default_timeout=timeout)
    app.run()
    if library_label:
        _radio(app, "Training library").set_value(library_label).run()
    return app


def test_app_renders_with_the_synthetic_library():
    app = _run()
    assert not app.exception
    assert "Synthetic CDR3s are random" in _messages(app)


def test_real_library_without_uploads_disables_ranking_and_says_so():
    app = _run("Real database (VDJdb + McPAS)")
    assert not app.exception
    messages = _messages(app)
    assert "Upload both" in messages
    assert "Candidate ranking compares" in messages
    # The synthetic caveat must not fire for a real library; that mislabelling
    # is what previously let synthetic repertoires pass unnoticed.
    assert "Synthetic CDR3s are random" not in messages


def test_real_database_defaults_to_the_local_build_with_no_uploader():
    """The local database is the default; the library uploader should only
    appear for someone who asks for it."""
    app = _run("Real database (VDJdb + McPAS)")
    assert not app.exception

    assert _radio(app, "Database").value == "Local database"
    assert not any("Library CSV" in u.label for u in app.file_uploader)
    assert any("Local database" in c.value for c in app.caption
               if "Training library:" in c.value)


def test_choosing_a_custom_database_reveals_the_uploader():
    app = _run("Real database (VDJdb + McPAS)")
    _radio(app, "Database").set_value("Upload custom CSV").run()

    assert not app.exception
    assert any("Library CSV" in u.label for u in app.file_uploader)
    # Nothing uploaded yet, so it must ask rather than quietly using the local
    # database under a "custom" label.
    assert "Choose a library CSV" in _messages(app)


def test_there_is_no_way_to_pick_a_generated_repertoire():
    """The sidebar used to offer a synthetic placeholder and an OLGA-simulated
    repertoire beside the uploader. Both planted the clones the ranking then
    surfaced, so the control is gone rather than merely discouraged: the only
    remaining path to a repertoire is a file the user supplies."""
    app = _run("Real database (VDJdb + McPAS)")
    assert not app.exception

    assert not [r for r in app.radio if r.label == "Source"], (
        "a repertoire-source radio means a generated repertoire is reachable")
    uploaders = {u.label for u in app.file_uploader}
    assert any("Patient repertoire" in label for label in uploaders)
    assert any("Healthy repertoire" in label for label in uploaders)


@needs_backend
def test_candidates_tab_survives_a_training_run():
    """
    Regression test.

    Training assigns `data = resp.json()` inside the training tab. When the
    data bundle was also called `data`, the candidates tab then read attributes
    off a plain dict and the whole script died with
    `'dict' object has no attribute 'library_origin'` — but only after the
    Start Training button had been pressed.
    """
    app = AppTest.from_file(APP, default_timeout=900)
    app.run()

    for box in app.checkbox:
        if "Large Synthetic" in box.label:
            box.set_value(True).run()
            break

    train = [b for b in app.button if "Start Training" in b.label]
    assert train, "Start Training button not found"
    train[0].click().run()

    assert not app.exception, f"script crashed after training: {app.exception}"
    assert app.session_state["model_trained"] is True
    assert any("Repertoires:" in c.value for c in app.caption)


def test_missing_repertoires_explain_why_and_offer_scoring_instead():
    """A real library carries no clone counts, so ranking is impossible by
    construction. The tab has to say that and still offer something the
    trained model can do."""
    app = _run("Real database (VDJdb + McPAS)")
    assert not app.exception

    messages = _messages(app)
    assert "VDJdb and McPAS carry neither" in messages
    # And it must say why no stand-in is offered, or the absence reads as a
    # missing feature rather than a deliberate refusal.
    assert "no generated stand-in" in messages
    assert any("Score TCR sequences" in h.value for h in app.subheader)


@needs_backend
def test_sequences_can_be_scored_without_any_repertoire():
    app = AppTest.from_file(APP, default_timeout=1800)
    app.run()
    _radio(app, "Training library").set_value(
        "Real database (VDJdb + McPAS)").run()
    # Nothing uploaded, and there is no generated repertoire to fall back to.
    assert not [r for r in app.radio if r.label == "Source"]

    app.multiselect[0].set_value(["MLANA", "BZLF1"]).run()
    [b for b in app.button if b.label == "Start Training"][0].click().run()
    assert not app.exception
    assert app.session_state["model_trained"] is True

    score = [b for b in app.button if b.label == "Score sequences"]
    assert score, "scoring is the one result available without repertoires"
    score[0].click().run()

    assert not app.exception
    scored = app.session_state["specificity_scores"]["scored"]
    assert scored
    assert {"cdr3", "best_antigen", "best_probability"} <= set(scored[0])
    assert all(0.0 <= row["best_probability"] <= 1.0 for row in scored)


@needs_backend
def test_a_one_antigen_model_refuses_to_score_specificity():
    app = AppTest.from_file(APP, default_timeout=1800)
    app.run()
    _radio(app, "Training library").set_value(
        "Real database (VDJdb + McPAS)").run()
    app.multiselect[0].set_value(["MLANA"]).run()
    [b for b in app.button if b.label == "Start Training"][0].click().run()

    assert not app.exception
    assert not [b for b in app.button if b.label == "Score sequences"]
    assert "nothing to compare" in _messages(app)


def _simulator_ready():
    from src import repertoire_simulator as sim
    return sim.available()[0]


needs_olga = pytest.mark.skipif(
    not _simulator_ready(), reason="OLGA is not installed")


@needs_olga
def test_simulated_sequences_are_still_preferred_as_affinity_negatives():
    """OLGA lost the repertoire job and kept this one. Random strings are
    separable on sight and the library's other antigens are TCRs selected for
    binding something else, so a recombination model still beats both as a
    source of non-binders — that is sequences, which it models, rather than
    clone counts, which it does not."""
    app = _run("Real database (VDJdb + McPAS)")
    assert not app.exception

    note = [c.value for c in app.caption if "non-binders" in c.value]
    assert note, "the negatives' source must be stated before training"
    assert "OLGA" in note[0]


def test_documented_parameters_match_the_actual_controls():
    """Documentation drifts silently. Every parameter the docs explain must
    still be a control that exists, under the same name."""
    app = _run()
    assert not app.exception

    documented = {"RF Estimators", "Test Split Size", "Featurization Method",
                  "Train/test grouping"}
    controls = {w.label for w in app.slider} | {w.label for w in app.selectbox}
    assert documented <= controls, f"documented but missing: {documented - controls}"

    # Collapsed, so an assertion cannot fail merely because prose rewrapped.
    docs = " ".join(" ".join(m.value for m in app.markdown).split())
    for name in documented:
        assert name in docs, f"{name} is a control but is undocumented"
    # The split trains a throwaway estimate and the served model sees all rows;
    # anyone tuning this slider needs to know that.
    assert "refitted on 100% of the data" in docs


@needs_olga
def test_synthetic_library_says_its_affinity_model_cannot_be_meaningful():
    """
    Synthetic CDR3s are random strings, so any background is a different
    population and the affinity model separates the classes from the TCR alone.
    Said before training rather than only in the post-hoc metrics warning, where
    it reads as a surprise about the run.
    """
    app = _run()
    assert not app.exception

    messages = _messages(app)
    assert "random strings" in messages
    assert "without learning anything about binding" in messages


@needs_backend
def test_the_alpha_chain_comes_from_the_library_never_from_a_default():
    """
    Regression test.

    The α fields used to carry fixed defaults (CAVMDSNYQLIW / TRAV12-1 /
    TRAJ33), so pressing Predict Structure on any β clone folded that β against
    a reference α — a receptor that was never sequenced, displayed as a model of
    the entered one. CDR3α sits in the peptide interface being shown, so this is
    not an approximation.
    """
    app = AppTest.from_file(APP, default_timeout=1800)
    app.run()
    _radio(app, "Training library").set_value(
        "Real database (VDJdb + McPAS)").run()
    app.multiselect[0].set_value(["MLANA", "BZLF1"]).run()
    [b for b in app.button if b.label == "Start Training"][0].click().run()
    assert not app.exception
    assert app.session_state["model_trained"] is True

    def field(label):
        found = [t for t in app.text_input if t.label == label]
        assert found, f"no text input labelled {label!r}"
        return found[0]

    # The default β is in VDJdb as a paired clonotype, so its own α is known.
    assert field("CDR3 α").value
    assert field("CDR3 α").value != "CAVMDSNYQLIW", "that is the old default"
    assert field("V α").value.startswith("TRAV")

    # A β nobody has sequenced as a pair has no α to offer, and the button must
    # not be pressable rather than falling back to the previous clone's α.
    field("CDR3 β").set_value("CASSWWWWWWQYF").run()
    assert not app.exception
    assert field("CDR3 α").value == ""
    predict = [b for b in app.button if b.label == "Predict Structure"]
    assert predict and predict[0].disabled
    assert "does not exist" in _messages(app)


@needs_backend
def test_the_alpha_chain_routes_scoring_to_the_paired_model():
    """
    The two affinity models answer different questions, so the UI has to make
    clear which one produced a number. Supplying the α chain routes the request
    to the paired model; clearing it falls back to β-only and says so, rather
    than leaving the previous model's label under a new score.
    """
    app = AppTest.from_file(APP, default_timeout=2400)
    app.run()
    _radio(app, "Training library").set_value(
        "Real database (VDJdb + McPAS)").run()
    app.multiselect[0].set_value(["MLANA", "BZLF1"]).run()
    [b for b in app.button if b.label == "Start Training"][0].click().run()
    assert not app.exception
    assert app.session_state["model_trained"] is True

    headings = " ".join(m.value for m in app.markdown)
    assert "Affinity Model — CDR3β only" in headings
    assert "Affinity Model — paired α/β" in headings

    def alpha_field():
        found = [t for t in app.text_input
                 if t.label == "CDR3 α sequence (optional)"]
        assert found, "the affinity tab must offer an optional α chain"
        return found[0]

    # Prefilled from the library, so the α scored with a β is the one actually
    # sequenced beside it rather than one the user had to invent.
    assert alpha_field().value

    predict = lambda: [b for b in app.button
                       if b.label == "Predict Binding Affinity"][0].click().run()
    predict()
    assert not app.exception
    paired_ctx = app.session_state["current_aff_context"]
    assert paired_ctx["chains"] == "paired α/β"
    assert paired_ctx["alpha"]

    alpha_field().set_value("").run()
    predict()
    beta_ctx = app.session_state["current_aff_context"]
    assert beta_ctx["chains"] == "β only"
    assert beta_ctx["alpha"] is None
    assert "α/β model" in beta_ctx["note"]


@needs_backend
def test_receptor_prediction_returns_whole_tcrs_with_both_chains():
    """
    The tab answers "which TCRs bind this pMHC" with a receptor, not a β. Each
    candidate's α was sequenced beside its β in one cell — no α is derived from
    a β, because near-identical β sequences share an α 0.04% of the time.
    """
    app = AppTest.from_file(APP, default_timeout=2400)
    app.run()
    _radio(app, "Training library").set_value(
        "Real database (VDJdb + McPAS)").run()
    app.multiselect[0].set_value(["MLANA", "BZLF1"]).run()
    [b for b in app.button if b.label == "Start Training"][0].click().run()
    assert app.session_state["model_trained"] is True

    predict = [b for b in app.button if b.label == "Predict receptors"]
    assert predict, "the affinity tab must offer whole-receptor prediction"
    predict[0].click().run()
    assert not app.exception

    result = app.session_state["receptor_predictions"]
    assert result["chains"] == "paired α/β"
    assert result["receptors"]
    for row in result["receptors"]:
        assert row["cdr3"] and row["cdr3_alpha"], "both chains, every row"

    probabilities = [r["binding_probability"] for r in result["receptors"]]
    assert probabilities == sorted(probabilities, reverse=True)

    # Receptors already recorded against this pMHC were in the training set.
    # Presenting them unmarked would read as discovery.
    if result["n_known_binders_in_pool"]:
        assert "known binders" in _messages(app)


@needs_backend
def test_synthetic_mode_offers_no_ranking_at_all():
    """
    Regression test, inverted.

    The synthetic generator used to spike library clones into a patient
    repertoire at counts that guaranteed they topped the ranking, and the
    classifier then scored them from memory. That was first disclosed as a
    positive control and is now simply gone: with no repertoires there is
    nothing to run, so the Results tab must not offer the button rather than
    offering it beside a disclaimer.
    """
    app = AppTest.from_file(APP, default_timeout=2400)
    app.run()
    for box in app.checkbox:
        if "Large Synthetic" in box.label:
            box.set_value(True).run()
            break

    [b for b in app.button if b.label == "Start Training"][0].click().run()
    assert not app.exception

    assert not [b for b in app.button if b.label == "Run Analysis"], (
        "synthetic mode has no counted clones, so it must not rank")
    assert "Candidate ranking is off" in _messages(app)

    # The caveat has to reach the tab holding the numbers, not only the overview.
    assert sum("Synthetic CDR3s are random" in w.value for w in app.warning) >= 2


def test_public_databases_can_be_chosen_and_missing_ones_are_named():
    """The library can be assembled from named public datasets. A source whose
    file is not on disk is reported as absent, with the instructions for
    getting it, rather than being dropped from a merge that then looks
    complete.

    Which sources are on disk depends on what has been fetched, so the test
    asks rather than assumes — hardcoding a source as missing only pins
    whichever files the machine happened to lack when it was written.
    """
    from src.library_sources import SOURCES, source_status

    app = _run("Real database (VDJdb + McPAS)")
    _radio(app, "Database").set_value("Public databases (choose sources)").run()
    assert not app.exception

    picker = [m for m in app.multiselect if m.label == "Public databases"]
    assert picker, "choosing sources must offer the source list"
    assert "VDJdb" in picker[0].options[0]
    assert picker[0].value, "at least the downloadable source is preselected"

    absent = [s for s in SOURCES if not source_status(s)[0]]
    assert absent, ("this test needs a source that is not on disk; every "
                    "declared source has been fetched")

    picker[0].set_value([s.key for s in SOURCES]).run()
    assert not app.exception

    messages = _messages(app)
    for source in absent:
        assert f"{source.label} was not loaded" in messages, (
            f"{source.label} has no file but the merge did not say so")
    # The instructions have to travel with the failure, not live in the README.
    assert all(s.filename in messages for s in absent)

    origins = [c.value for c in app.caption if "Training library:" in c.value]
    assert any("Public databases" in o for o in origins)


def test_the_local_database_is_still_the_default_and_is_read_as_built():
    """Choosing sources re-merges them; the default must stay the prebuilt
    file, or every rerun re-parses 35 MB of VDJdb."""
    app = _run("Real database (VDJdb + McPAS)")
    assert _radio(app, "Database").value == "Local database"
    assert not [m for m in app.multiselect if m.label == "Public databases"]
