import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import time
import httpx
import streamlit.components.v1 as components

# --- Configuration ---
API_URL = os.getenv("TCR_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="TCR Sequence Finder",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Backend Health Check ---
# Cached so the probe does not run again on every widget interaction, which
# would add its timeout to each rerun while the backend is down.
@st.cache_data(ttl=15, show_spinner=False)
def check_backend(url):
    try:
        resp = httpx.get(url, timeout=2.0)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, {}


backend_online, backend_info = check_backend(API_URL)

# OLGA supplies the affinity model's non-binder background — not repertoires,
# which now only ever come from uploaded donor data. Settled up front because
# the training tab reports which background it got.
from src.repertoire_simulator import available as simulator_available

simulator_ready, simulator_message = simulator_available()


# Clustering a whole antigen takes long enough to be felt on every widget
# interaction, and the answer only changes when the library does.
@st.cache_data(ttl=60, show_spinner=False)
def presentation_status(url):
    try:
        r = httpx.get(f"{url}/api/v1/presentation/status", timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        return {"available": False, "message": f"Backend unreachable: {e}"}
    return {"available": False, "message": "Backend did not answer."}


@st.cache_data(ttl=600, show_spinner=False)
def predict_presentation(url, peptides, alleles):
    """
    Presentation scores for peptide/allele pairs, cached on the pair list.

    Returns (DataFrame, summary, error). Cached because the same library slice
    is re-scored on every Streamlit rerun and the prediction is the slowest
    thing on the page.
    """
    try:
        r = httpx.post(f"{url}/api/v1/presentation",
                       json={"peptides": list(peptides),
                             "alleles": list(alleles)}, timeout=180)
    except Exception as e:
        return None, None, f"Backend unreachable: {e}"
    if r.status_code != 200:
        try:
            return None, None, r.json().get("detail", r.text)
        except Exception:
            return None, None, r.text
    payload = r.json()
    return pd.DataFrame(payload["results"]), payload["summary"], None


def presentation_verdict(row):
    """One line describing what a presentation result means for a target."""
    if row is None or row.get("problem"):
        return "warning", (row or {}).get("problem", "not scored")
    label = row["binder_class"]
    text = (f"{row['affinity_nm']:,.0f} nM · rank "
            f"{row['affinity_percentile']:.2f}% · presentation "
            f"{row['presentation_score']:.3f}")
    if label == "strong":
        return "success", f"Presented — {text}"
    if label == "weak":
        return "info", f"Weakly presented — {text}"
    return "error", f"Not presented — {text}"


@st.cache_data(ttl=300, show_spinner=False)
def fetch_assembly_options(url):
    """
    Constant-region presets, codon tables and enzyme sites, from the backend.

    Fetched rather than hardcoded so the panel cannot drift from what the
    assembler will actually accept. If the backend cannot be reached the panel
    falls back to the one preset that needs no reference data beyond the
    default, and says nothing it cannot deliver.
    """
    try:
        response = httpx.get(f"{url}/api/v1/assemble/options", timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return {"constant_presets": {}, "codon_usage_tables": {},
            "restriction_sites": {}, "linkers": ["T2A", "P2A"]}


@st.cache_data(show_spinner=False)
def simulated_background(n):
    """Non-binders drawn from the V(D)J recombination model, cached by size."""
    from src.repertoire_simulator import generate_cdr3

    return generate_cdr3(n, seed=21)


@st.cache_data(show_spinner=False)
def simulated_background_alpha(n):
    """
    α chains for those non-binders, so the paired model has whole receptors to
    train against. Drawn from OLGA's α model, independently of the β chains —
    which is not how a cell pairs them, and is why the paired model's TCR-only
    diagnostic is worth reading before its AUC.
    """
    from src.repertoire_simulator import generate_cdr3

    return generate_cdr3(n, seed=22, chain="alpha")


def render_affinity_metrics(am):
    """Render one affinity model's numbers. Used for both β-only and α/β."""
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC",
              f"{am['roc_auc']:.3f}" if am.get("roc_auc") is not None else "n/a")
    c2.metric("Avg precision",
              f"{am['average_precision']:.3f}"
              if am.get("average_precision") is not None else "n/a")
    c3.metric("Positives / negatives",
              f"{am.get('n_positive', 0):,} / {am.get('n_negative', 0):,}")
    # Each diagnostic is dropped individually when it could not be computed;
    # the whole caption used to vanish with any one of them missing.
    bits = [
        f"Negatives from {am.get('negative_source')}",
        f"{am.get('n_dropped_unusable_hla', 0)} rows dropped for unusable HLA",
    ]
    if am.get("peptide_shortcut_auc") is not None:
        bits.append(f"peptide-only AUC {am['peptide_shortcut_auc']:.3f}")
    if am.get("tcr_only_auc") is not None:
        bits.append(f"TCR-only AUC {am['tcr_only_auc']:.3f}")
    # The headline minus the TCR-only probe: what knowing the peptide and HLA
    # was worth. Shown next to the probe because neither number means much
    # alone — a probe at 0.80 is fine under a headline of 0.95 and damning
    # under a headline of 0.81.
    if am.get("context_gain") is not None:
        bits.append(f"peptide/HLA worth {am['context_gain']:+.3f}")
    if am.get("positive_family_fraction") is not None:
        bits.append(f"largest binder family "
                    f"{am['positive_family_fraction']:.0%} of distinct CDR3s")
    st.caption(" · ".join(bits))
    if am.get("warning"):
        st.warning(f"⚠️ {am['warning']}")


@st.cache_data(show_spinner=False)
def antigen_family_share(_library, library_origin, antigen):
    """
    Share of an antigen's distinct CDR3s in one edit-distance-1 cluster, or
    None when the antigen is too small for the number to mean anything.
    """
    from src.sequence_grouping import dominant_family_fraction

    seqs = _library.loc[_library["epitope"] == antigen, "cdr3"].dropna()
    if len(seqs.drop_duplicates()) < 200:
        return None
    return dominant_family_fraction(seqs)

if not backend_online:
    st.error(
        "⚠️ **FastAPI backend is offline.** Start it in a terminal with:\n\n"
        "`uvicorn main_api:app --host 127.0.0.1 --port 8000 --reload`"
    )
elif not backend_info.get("stitchr_available", True):
    st.warning(
        f"⚠️ **DNA assembly unavailable:** {backend_info.get('stitchr_message', '')}\n\n"
        "Training and scoring still work; only construct assembly is affected."
    )

# --- Custom CSS, in whichever appearance the viewer is using ---------------
# Streamlit themes its own widgets from .streamlit/config.toml, which carries a
# [theme.light] and a [theme.dark] section; the viewer picks between them from
# the ⋮ menu (System follows the OS). What Streamlit does not theme is the app's
# own CSS and the 3Dmol canvas, so src/theme.py supplies those.
#
# The stylesheet carries both appearances and switches in the browser, because
# changing appearance does not rerun this script. THEME is what the script last
# saw, and is only right for server-rendered colour — the 3D scene and its
# legend, which are redrawn on the next rerun anyway.
from src.theme import active_theme, css

THEME = active_theme()

st.markdown(css(THEME), unsafe_allow_html=True)

st.title("🧬 TCR Sequence Finder")
st.markdown("""
Identify cancer-specific TCR sequences with high expansion and specificity scores. 
This tool uses a decoupled **FastAPI backend** and machine learning to rank TCR clones.
""")

# --- 3Dmol visualization ---
from src.structure_view import (
    CHAIN_MHC, CHAIN_PEPTIDE,
    STRUCTURE_PARTS, STRUCTURE_STYLES, SURFACE_TARGETS, ZOOM_TARGETS,
    CONTACT_TARGETS, CONTACT_VIEWS, MAX_CONTACT_LINES, MAX_KEY_INTERACTIONS,
    MAX_KEY_LABELS,
    footprint_colors, interaction_label, interface_loop_rows,
    key_interaction_note, key_interaction_rows, legend_html,
    peptide_footprint_rows, refined_pose_rows, viewer_html)
from src.interface_analysis import (
    CONTACT_CUTOFF, HBOND_CUTOFF, key_interactions)


@st.cache_data(show_spinner=False)
def interface_contacts(pdb_data, with_mhc=False):
    """
    The contacting atom pairs of a complex, for drawing on the model.

    Computed here rather than fetched, because the API returns the interface as
    tallies and the pairs themselves are only wanted when someone asks to see
    them. Cached on the coordinates, so toggling which contacts are drawn does
    not re-measure the interface every time.

    A failure returns nothing rather than raising: the contacts are an overlay,
    and a model that cannot be measured should still be a model you can look
    at.
    """
    from io import StringIO

    from Bio.PDB import PDBParser

    from src.interface_analysis import contact_pairs

    partners = (CHAIN_PEPTIDE, CHAIN_MHC) if with_mhc else (CHAIN_PEPTIDE,)
    try:
        model = next(iter(PDBParser(QUIET=True).get_structure(
            "complex", StringIO(pdb_data))))
        return contact_pairs(model, partner_chains=partners)
    except Exception:
        return []


def render_3d_complex(pdb_data, height=440, **view):
    """Draw a TCR, or a TCR sitting on a peptide-MHC, with 3Dmol."""
    components.html(viewer_html(pdb_data, height=height, theme=THEME, **view),
                    height=height + 20)


def structure_legend(show_cdrs, with_pmhc):
    st.markdown(legend_html(show_cdrs, with_pmhc, theme=THEME),
                unsafe_allow_html=True)


def structure_view_controls(key_prefix, with_pmhc, pdb_data=None):
    """
    The viewer's display options, returned as kwargs for render_3d_complex.

    Kept next to the viewer rather than in the sidebar: they change nothing
    about the model, only how it is drawn, and mixing them in with the
    parameters that do affect results invites reading them as such.
    """
    c1, c2, c3 = st.columns([1.1, 1, 1])
    style = c1.selectbox("Representation", STRUCTURE_STYLES,
                         key=f"{key_prefix}_style")
    show_cdrs = c2.checkbox("Highlight CDR loops", value=True,
                            key=f"{key_prefix}_cdrs",
                            help="Colour CDR1/2/3 of each chain separately "
                                 "from the framework, using IMGT numbering.")
    spin = c3.checkbox("Spin", value=False, key=f"{key_prefix}_spin")

    surface_of, surface_opacity = "Peptide–MHC", 0.7
    if style in ("Surface", "Cartoon + surface"):
        s1, s2 = st.columns([1, 1.4])
        surface_of = s1.selectbox(
            "Surface on", SURFACE_TARGETS if with_pmhc else ("TCR",),
            key=f"{key_prefix}_surface_of")
        surface_opacity = s2.slider(
            "Surface opacity", 0.1, 1.0, 0.7, 0.05,
            key=f"{key_prefix}_surface_opacity")

    zoom = "Whole complex"
    hidden = []
    if with_pmhc:
        z1, z2 = st.columns([1, 1.6])
        zoom = z1.selectbox("Zoom", ZOOM_TARGETS, key=f"{key_prefix}_zoom")
        shown = z2.multiselect(
            "Show", list(STRUCTURE_PARTS), default=list(STRUCTURE_PARTS),
            key=f"{key_prefix}_parts",
            help="Hide a component to see what it was covering.")
        hidden = [c for name, c in STRUCTURE_PARTS.items() if name not in shown]

    contacts, contact_views = [], []
    if with_pmhc and pdb_data:
        contact_views = st.multiselect(
            "Show interface contacts", list(CONTACT_VIEWS),
            default=[], key=f"{key_prefix}_contacts",
            help="Draw the interface on the model itself. These are the same "
                 "four quantities the table under the viewer reports.")
        if contact_views:
            target = st.radio(
                "Contacts with", list(CONTACT_TARGETS), horizontal=True,
                key=f"{key_prefix}_contact_target",
                help="CDR3 reaches the peptide; CDR1 and CDR2 mostly sit over "
                     "the MHC helices, so they only appear once the MHC is "
                     "included.")
            contacts = interface_contacts(
                pdb_data, with_mhc=target == "Peptide + MHC")
            st.caption(
                f"Contacts are heavy-atom pairs within {CONTACT_CUTOFF} Å, "
                f"coloured by the CDR loop the TCR atom belongs to. **Every "
                f"one is drawn as a dashed line**, because none of them is a "
                f"bond — each is a distance between two atoms that are not "
                f"bonded to each other, and a solid stick is how a viewer "
                f"draws one that is. The layers differ in weight instead: "
                f"fine dashes are atom contacts, medium ones potential "
                f"hydrogen bonds — donor–acceptor heavy atoms within "
                f"{HBOND_CUTOFF} Å, with no angular criterion, which is why "
                f"they stay \"potential\" — and the heaviest, longest dashes "
                f"are the key interactions. **Key interactions** groups the "
                f"atom pairs by the two residues they join and draws the "
                f"strongest {MAX_KEY_INTERACTIONS}; the {MAX_KEY_LABELS} "
                f"strongest are labelled — more than that and the labels land "
                f"on top of each other — and all {MAX_KEY_INTERACTIONS} are "
                f"named in the table below the model. "
                + (f"{len(contacts)} pairs found"
                   + (f"; the closest {MAX_CONTACT_LINES} are drawn."
                      if len(contacts) > MAX_CONTACT_LINES else ".")
                   if contacts else
                   "No contacts could be measured on this model."))

    return dict(style=style, show_cdrs=show_cdrs, surface_of=surface_of,
                surface_opacity=surface_opacity, hidden_chains=hidden,
                spin=spin, zoom=zoom, contacts=contacts,
                contact_views=contact_views)


def render_key_interactions(cx, dock=None, interface=None):
    """
    The residue pairs that carry the interface, ranked and named.

    The panels around this one answer "which loop" and "where along the
    peptide". This answers "which residue against which residue", which is the
    form the question usually arrives in and the only one that names something
    a person could go and mutate.

    Computed from the coordinates on screen rather than from the API's tallies,
    so these rows and the lines the viewer draws under "Key interactions" are
    one ranking seen twice rather than two that happen to agree.
    """
    pdb_data = (dock or {}).get("refined_pdb") or cx.get("pdb_content")
    if not pdb_data:
        return

    st.markdown("#### The interactions carrying this interface")
    with_mhc = st.checkbox(
        "Include contacts with the MHC helices", value=False,
        key="key_interactions_mhc",
        help="CDR1 and CDR2 mostly read the MHC rather than the peptide, so "
             "they barely appear until this is on. Both sides of those "
             "contacts come from the template, though — the MHC coordinates "
             "and the pose that puts the loops there — so they say less about "
             "this receptor than the peptide contacts do.")
    pairs = interface_contacts(pdb_data, with_mhc=with_mhc)
    if not pairs:
        st.caption("No contacts could be measured on this model.")
        return

    # The API hands back JSON, so the burial map arrives keyed by strings.
    burial = {int(k): v for k, v
              in ((interface or {}).get("peptide_residue_burial") or {}).items()}
    ranked = key_interactions(pairs, burial=burial, limit=MAX_KEY_INTERACTIONS)
    if not ranked:
        return

    st.markdown(f"**Strongest: {interaction_label(ranked[0])}**")
    st.dataframe(pd.DataFrame(key_interaction_rows(ranked)),
                 hide_index=True, use_container_width=True)
    st.caption(key_interaction_note())
    st.warning(
        f"⚠️ **Named residue pairs are the least transferable thing on this "
        f"page.** Which chain leads survives a borrowed pose about eight times "
        f"in ten; *which residues* does not. Rebuilding the project's solved "
        f"complexes on an unrelated template recovers on average 1.2 of the "
        f"crystal structure's top five pairs, and none at all in 7 of 18 "
        f"trials"
        + (f" — and the pose here comes from a receptor "
           f"{cx['template_tcr_identity']}% identical to this one, which is "
           f"that regime."
           if cx.get("template_tcr_identity", 100) < 70 else
           ". Read the rows as what this model does, and check any residue "
           "that matters against a solved structure before acting on it."))
    if not (interface or {}).get("peptide_side_chains_modelled", True) \
            and not with_mhc:
        st.caption(
            "Every row here is a backbone contact: this peptide was threaded "
            "onto a template backbone with no side chains, and side chains are "
            "where hydrogen bonds and salt bridges to a peptide almost always "
            "come from. The ranking is of what could be measured, not of what "
            "the interface would look like with the peptide fully built.")


def render_interface_comparison(cx, dock=None):
    """
    How much of the peptide each chain touches in the assembled complex.

    The measurements are geometric — contacts, buried surface area, distances —
    and are presented as such. See src/interface_analysis.py.

    Whether an energy can accompany them depends on `dock`. On the rigid
    superposition alone it cannot: the two halves were never minimised
    together, so a force field evaluated on that geometry is dominated by
    overlaps that are an artefact of the placement. Once the pose has been
    refined those overlaps are gone, and the interaction energy the refinement
    scored with is reported instead of the note explaining its absence.
    """
    refined = bool(dock)
    interface = (dock or {}).get("interface") if refined else None
    interface = interface or cx.get("interface") or {}
    if interface.get("error"):
        st.caption(f"The TCR–peptide interface could not be measured: "
                   f"{interface['error']}")
        return
    chains = interface.get("chains") or {}
    if not chains:
        return

    st.markdown("#### How each chain reads the peptide")
    st.caption(
        ("Measured on the **refined** pose: heavy-atom contacts within "
         if refined else
         "Measured on the model above: heavy-atom contacts within ")
        + f"{interface['contact_cutoff']} Å of the peptide, and the peptide "
        + ("surface each chain buries. The side chains have been packed "
           "against each other, so these counts are of a settled interface "
           "rather than of a rigid superposition."
           if refined else
           "surface each chain buries. These are geometry, not energy — see "
           "the note below.")
    )

    alpha, beta = chains.get("alpha", {}), chains.get("beta", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Peptide buried by CDR α", f"{alpha.get('buried_peptide_area', 0)} Å²",
              f"{alpha.get('atom_contacts', 0)} atom contacts", delta_color="off")
    c2.metric("Peptide buried by CDR β", f"{beta.get('buried_peptide_area', 0)} Å²",
              f"{beta.get('atom_contacts', 0)} atom contacts", delta_color="off")
    c3.metric("Buried in total",
              f"{interface['buried_peptide_area'].get('total', 0)} Å²",
              "of "
              f"{interface['buried_peptide_area'].get('peptide_free_area', 0)} Å²"
              " exposed", delta_color="off")

    if interface.get("dominant_chain"):
        symbol = "α" if interface["dominant_chain"] == "alpha" else "β"
        st.markdown(
            f"**CDR {symbol} dominates this interface** — it leads on both "
            f"buried area and contact count.")
    else:
        st.markdown(
            f"**Neither chain dominates clearly.** Buried area favours "
            f"{interface.get('dominant_chain_by_area') or 'neither'} while "
            f"contact count favours "
            f"{interface.get('dominant_chain_by_contacts') or 'neither'}. The "
            f"two measures disagree for 4 of the project's 18 solved template "
            f"complexes, so a split verdict is reported rather than resolved.")

    footprint = peptide_footprint_rows(interface)
    if footprint:
        st.markdown("**Contacts per peptide position**")
        st.bar_chart(pd.DataFrame(footprint).set_index("Peptide residue"),
                     color=footprint_colors(THEME), height=240)
        st.caption(
            "TCRs dock diagonally across the groove, so the α chain usually "
            "sits over the peptide's N-terminal half and β over its "
            "C-terminal half. Positions with no bars are buried in the MHC "
            "groove or point away from the receptor.")

    if interface.get("loops_available"):
        st.markdown("**Contacts by CDR loop**")
        st.dataframe(pd.DataFrame(interface_loop_rows(interface)),
                     hide_index=True, use_container_width=True)
        st.caption(
            "Hydrogen bonds are counted as donor–acceptor heavy atoms within "
            "3.5 Å and salt bridges as opposite charges within 4 Å. Both are "
            "**potential**: no angular criterion is applied, because "
            + ("the refined model is written without hydrogens — refinement "
               "placed them and minimised with them, but the geometry read "
               "here is heavy atoms only."
               if refined else
               "the interface carries no usable hydrogens and is not "
               "minimised."))
    elif interface.get("loops_unavailable_reason"):
        st.caption(interface["loops_unavailable_reason"])

    render_key_interactions(cx, dock, interface)

    if refined and dock.get("peptide_side_chains") == "rebuilt":
        st.warning(
            f"⚠️ **The peptide's side chains were rebuilt here, not observed.** "
            f"{cx['requested_peptide']} was threaded onto the "
            f"{cx['template_pdb_id']} backbone with no side chains; refinement "
            f"built them and minimised them into place. They are a plausible "
            f"packing, not a measured one, and the contacts they make are the "
            f"least trustworthy numbers on this page."
        )
    elif not interface.get("peptide_side_chains_modelled"):
        st.warning(
            f"⚠️ **The peptide here has no side chains.** "
            f"{cx['requested_peptide']} was threaded onto the "
            f"{cx['template_pdb_id']} backbone, so only backbone atoms are "
            f"present — side chains are most of a peptide's exposed surface, "
            f"and every number above is measured without them. The α/β split "
            f"is a backbone-only comparison."
        )
    if cx.get("template_tcr_identity", 100) < 70:
        st.warning(
            f"⚠️ The pose comes from a receptor only "
            f"{cx['template_tcr_identity']}% identical to this one. Rebuilding "
            f"the project's solved complexes on an unrelated template recovers "
            f"which chain dominates about 8 times in 10, but the areas and "
            f"counts themselves are badly off — often less than half the true "
            f"value, occasionally zero. Read the ranking, not the magnitudes."
        )

    if refined:
        return

    with st.expander("Why there is no binding energy here"):
        st.markdown(
            "Asking for an interaction force or a ΔG is the natural next "
            "question, and it is the one thing this model cannot answer.\n\n"
            "The TCR and the pMHC are placed rigidly by superposition and are "
            "never minimised against each other, so the interface keeps atom "
            f"pairs closer than van der Waals contact — "
            f"**{cx.get('steric_clashes', 0)} of them here, under 2 Å**. A "
            "Lennard-Jones or Poisson–Boltzmann term evaluated on that "
            "geometry is dominated by those overlaps: it would swing by "
            "hundreds of kcal/mol on collisions that are an artefact of the "
            "placement, and would rank receptors by how badly the rigid "
            "superposition happened to clash rather than by how well they "
            "bind.\n\n"
            "Contact counts and buried area degrade gracefully where an energy "
            "does not — a clashing pair is still a contact — which is why the "
            "numbers above stop there. For a binding estimate, use the "
            "affinity score at the top of this tab, which is trained on "
            "measured binders rather than read off this geometry.\n\n"
            "**Refine the pose** before predicting to remove that objection: "
            "relaxing the two halves against a force field clears the "
            "overlaps and yields an interaction energy that is a property of "
            "the model rather than of the superposition."
        )


def render_pose_refinement(cx, dock):
    """
    What the refinement did to the copied pose, and what its score is worth.

    Three things have to come across here, in this order. The energy, because
    it is what was asked for. How far the receptor had to move to earn it,
    because a pose that travels a long way from the template placement is
    telling you the copied geometry did not suit this receptor. And the spread
    across poses — which is an error bar on the energy, not a leaderboard. The
    perturbations are about an angstrom and the score cannot separate poses
    that close together, so nothing here says the winning pose is better
    placed, and the panel is written not to imply it.
    """
    st.markdown("#### Refined pose")
    terms = dock["interaction_energy_terms"]
    before = dock.get("before_refinement") or {}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Interaction energy", f"{dock['interaction_energy']} kcal/mol",
              (f"\u00b1{dock['energy_spread']} across poses"
               if dock.get("energy_spread") is not None
               else "MM-GBSA, not a \u0394G"), delta_color="off")
    m2.metric("Vacuum / desolvation",
              f"{terms['gas']:.0f} / +{terms['solvation']:.0f}",
              "kcal/mol", delta_color="off")
    m3.metric("TCR moved", f"{dock['tcr_displacement']} \u00c5",
              "from the copied pose", delta_color="off")
    m4.metric("Steric clashes",
              f"{before.get('steric_clashes', '?')} \u2192 {dock['steric_clashes']}",
              "before \u2192 after", delta_color="off")

    st.caption(
        f"{dock['n_poses']} poses were refined on the {dock['platform']} "
        f"platform: the copied template placement itself, plus "
        f"{dock['n_poses'] - 1} rigid-body perturbations of it "
        f"(\u03c3 \u2248 {dock['settings']['translation_sigma_A']} \u00c5, "
        f"{dock['settings']['rotation_sigma_deg']}\u00b0). The MHC and \u03b22m were "
        f"held rigid, so their experimental coordinates are untouched and "
        f"every distance above is measured in their frame; the TCR and the "
        f"peptide were free to relax."
    )

    poses = dock.get("poses") or []
    if len(poses) > 1:
        st.dataframe(pd.DataFrame(refined_pose_rows(dock)), hide_index=True,
                     use_container_width=True)

        if dock["relaxed_poses"] < dock["n_poses"]:
            st.caption(
                f"{dock['n_poses'] - dock['relaxed_poses']} of "
                f"{dock['n_poses']} poses still had heavy atoms on top of each "
                f"other when minimisation stopped. Their energies are shown "
                f"but take no part in choosing the winner \u2014 residual overlap "
                f"moves the number by hundreds of kcal/mol in either "
                f"direction, so it says more about the minimiser than about "
                f"the interface."
            )

        spread = dock.get("energy_spread")
        margin = abs(dock["interaction_energy"] - dock["template_pose_energy"])
        if not dock["template_pose_relaxed"]:
            st.markdown(
                "**The copied template pose did not settle**, so there is "
                "nothing to compare the perturbed poses against. That the "
                "starting placement could not be relaxed is itself worth "
                "noting \u2014 it usually means the template's geometry sits "
                "badly on this receptor."
            )
        elif spread is None:
            st.markdown(
                "**Only one pose settled**, so there is nothing to compare it "
                "against and no spread to read as an error bar on the energy. "
                "Refining more poses is what gives that."
            )
        else:
            winner = ("a perturbed pose" if dock["improved_on_template_pose"]
                      else "the copied template pose")
            st.markdown(
                f"**Read the spread, not the winner.** {winner.capitalize()} "
                f"came out ahead, by {margin:.1f} kcal/mol over a spread of "
                f"{spread} across all {dock['n_poses']} poses \u2014 but "
                f"calibrated against a solved complex this score cannot "
                f"separate poses within a couple of \u00c5ngstroms of each other, "
                f"and the perturbations here are about 1 \u00c5. So no pose in "
                f"this table is meaningfully better placed than any other. "
                f"What the ensemble does buy is the \u00b1{spread} on the energy "
                f"above: a tight spread means the number is stable, a wide one "
                f"usually means a perturbation fell out of the local optimum."
            )

    if not dock["relaxed"]:
        st.error(
            "\u26a0\ufe0f **No pose settled.** Every pose still carries heavy atoms "
            "closer than 2 \u00c5 across the interface, so the energy above is not "
            "a reading of the interface \u2014 it is dominated by that overlap. "
            "The pose shown is the least bad of the set. Refining more poses, "
            "or a receptor whose template is a closer relative, is what "
            "usually fixes this."
        )

    if dock["tcr_displacement"] > 2.0:
        st.warning(
            f"\u26a0\ufe0f The receptor moved {dock['tcr_displacement']} \u00c5 from the "
            f"copied placement. Refinement is a *local* search, so a move this "
            f"large means the template pose sat badly on this receptor \u2014 the "
            f"refined geometry is no longer the template's docking angle, and "
            f"nothing here searched for what the right one would be."
        )

    with st.expander("What this energy is, and what it is not"):
        st.markdown(
            "The number is a **single-trajectory MM-GBSA interaction "
            "energy**: the complex, the TCR alone and the pMHC alone are all "
            "evaluated at the bound coordinates, and the two halves are "
            "subtracted from the whole. Every bonded term cancels exactly, "
            "leaving the van der Waals and electrostatic energy across the "
            "interface (the vacuum term, always favourable) against the cost "
            "of desolvating it (always unfavourable). Their balance is the "
            "number above.\n\n"
            "**It is not a binding free energy.** There is no entropy term, "
            "no explicit water, and no reorganisation term for the "
            "conformational change each partner undergoes on binding. "
            "Single-trajectory MM-GBSA is known to rank poses of one complex "
            "far better than it separates binders from non-binders.\n\n"
            "**A favourable score is not evidence of binding.** The search is "
            "local \u2014 it refines the pose copied from the template and never "
            "looks anywhere else \u2014 so a receptor that does not recognise this "
            "peptide at all still relaxes into a settled interface and still "
            "scores negative, because two proteins pressed together always "
            "find some favourable contacts. What this does establish is that "
            "the copied pose is *physically viable* for this receptor, and "
            "how far it had to move to become so.\n\n"
            "For whether the receptor binds, use the affinity score at the "
            "top of this tab; for whether the allele even displays the "
            "peptide, the pMHC Presentation tab."
        )


with st.sidebar:
    st.header("⚙️ Configuration")
    st.caption("Appearance follows the ⋮ menu, top right: System, Light or "
               "Dark.")
    from src.app_helpers import real_library_available

    real_ready = real_library_available()
    library_choice = st.radio(
        "Training library",
        ["Synthetic (demo)", "Real database (VDJdb + McPAS)"],
        help="What the specificity model is trained on. The real library is "
             "built by `python -m src.data_loader`.",
    )
    library_source = "real" if library_choice.startswith("Real") else "synthetic"

    use_large_mock = False
    library_file = patient_file = healthy_file = None
    database_keys = None
    repertoire_source = "upload"
    n_synth = 1000

    if library_source == "synthetic":
        use_large_mock = st.checkbox("Use Large Synthetic Dataset (1,000+ seqs)", value=False)
        if use_large_mock:
            st.subheader("Synthetic Dataset Scaling")
            n_synth = st.select_slider("Library Scale", options=[1000, 5000, 10000, 50000, 100000], value=10000)
        st.caption(
            "Synthetic mode trains and scores but does not rank candidates: "
            "expansion needs counted clones, and there are none here.")
    else:
        # The local build is the default; the uploader only appears for someone
        # who explicitly wants a different library.
        db_choice = st.radio(
            "Database",
            ["Local database", "Public databases (choose sources)",
             "Upload custom CSV"],
            help="The local database is the merged file built by "
                 "`python -m src.data_loader`. Choosing sources instead "
                 "re-merges them now, so a dataset you have just downloaded "
                 "takes effect without rebuilding. Or upload your own CSV.",
        )
        if db_choice == "Upload custom CSV":
            library_source = "upload"
            library_file = st.file_uploader(
                "Library CSV (cdr3, epitope, peptide, mhc_allele)",
                type="csv", key="library_csv")
        elif db_choice.startswith("Public databases"):
            # Which public datasets make up the library. VDJdb is the only one
            # with a machine-readable release; the rest sit behind a Shiny app,
            # a registration form or a licence click, so they are listed with
            # what to fetch and where rather than quietly omitted.
            from src.library_sources import (
                DEFAULT_SOURCES, SOURCES, source_status)

            statuses = {s.key: source_status(s) for s in SOURCES}
            ready = [s.key for s in SOURCES if statuses[s.key][0]]
            labels = {
                s.key: f"{s.label}{'' if statuses[s.key][0] else '  ⚠ not on disk'}"
                for s in SOURCES}

            chosen = st.multiselect(
                "Public databases",
                options=[s.key for s in SOURCES],
                default=[k for k in DEFAULT_SOURCES if k in ready] or ready,
                format_func=lambda k: labels[k],
                help="Datasets merged into the training library. A dataset "
                     "already merged into the local build needs no selection; "
                     "choosing sources here re-merges them from their own "
                     "files, so an added dataset takes effect without "
                     "rebuilding.",
            )
            database_keys = chosen or None

            with st.expander("Where these come from"):
                for s in SOURCES:
                    ok, message = statuses[s.key]
                    st.markdown(
                        f"{'✅' if ok else '⬇️'} **{s.label}** — {s.description}\n\n"
                        f"{message}")

            missing = [s for s in SOURCES
                       if s.key in chosen and not statuses[s.key][0]]
            if missing:
                st.warning(
                    "Selected but not on disk: "
                    + ", ".join(s.label for s in missing)
                    + ". They will be reported as skipped rather than "
                      "silently dropped.")
            if not chosen:
                st.error(
                    "No source selected, so there is nothing to train on. "
                    "Pick at least one, or switch to the local database.")
        elif not real_ready:
            st.error(
                "No local database found. Run `python -m src.data_loader` to "
                "download and merge VDJdb, choose public databases to merge "
                "them now, or upload your own CSV.")

        # A real library carries no clone counts, so the repertoires that
        # candidate ranking needs have to be uploaded. There is no generated
        # alternative: the two that existed — random strings, and OLGA
        # sequences with power-law counts — planted the clones the ranking then
        # "found", which made the candidate table a readout of its own answer
        # key rather than a weak result.
        st.subheader("Patient / healthy repertoires")
        st.caption(
            "Sequenced donor data only. Both files are CSVs with `cdr3` and "
            "`count` columns; bulk TCRseq works, and single-cell data with a "
            "`cdr3_alpha` column additionally gives observed α chains.")
        patient_file = st.file_uploader(
            "Patient repertoire (cdr3, count)", type="csv", key="patient_csv")
        healthy_file = st.file_uploader(
            "Healthy repertoire (cdr3, count)", type="csv", key="healthy_csv")


    st.divider()
    st.subheader("Model Parameters")
    n_estimators = st.slider("RF Estimators", 50, 500, 100)
    test_size = st.slider("Test Split Size", 0.1, 0.4, 0.2)
    feat_method = st.selectbox("Featurization Method", ["blosum62", "esm2", "physicochemical", "one-hot"])
    group_mode = st.selectbox(
        "Train/test grouping", ["cdr3", "similarity"],
        help="How rows are grouped so that related sequences cannot land in "
             "both train and test. 'cdr3' keeps identical sequences together; "
             "'similarity' also keeps sequences within one edit together, which "
             "is stricter but can collapse a repertoire into one component.",
    )

    st.divider()
    st.info(f"API Backend URL: {API_URL}")

# --- Load Data Helpers ---
from src.app_helpers import (
    CLINICAL_CONTROLS, SYNTHETIC_CAVEAT, load_data, lookup_clonotype,
    paired_counts_by_antigen, records_for_json)
from src.chain_pairing import NEIGHBOUR_ALPHA_AGREEMENT
from src.hla_data import COMMON_ALLELES, HLA_PSEUDO_SEQUENCES, normalize_allele
from src.structure_sequences import tcr_fasta_from_structure

data_sources = load_data(
    library_source=library_source,
    repertoire_source=repertoire_source,
    large_synthetic=use_large_mock,
    n_synth=n_synth,
    library_file=library_file,
    patient_file=patient_file,
    healthy_file=healthy_file,
    database_keys=database_keys,
)
lib, pat, hel = data_sources.library, data_sources.patient, data_sources.healthy

# --- Tabs ---
tab1, tab2, tab3, tab4, tab6, tab5 = st.tabs(
    ["📊 Overview", "🧠 Training", "🎯 Results", "🔗 Affinity Prediction",
     "🧷 pMHC Presentation", "📖 Documentation"])

with tab1:
    st.subheader("Data Overview")

    src1, src2 = st.columns(2)
    src1.markdown(f"**Training library**  \n{data_sources.library_origin}")
    src2.markdown(f"**Repertoires**  \n{data_sources.repertoire_origin}")

    # The synthetic caveat travels in warnings, so it reaches the Results tab
    # as well as this one rather than being stated only where the data is
    # described and not where it is read.
    for message in data_sources.warnings:
        st.warning(message)

    if lib is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Library Size", f"{len(lib):,}")
        with col2:
            st.metric("Patient Repertoire",
                      f"{len(pat):,}" if pat is not None else "—")
        with col3:
            st.metric("Healthy Repertoire",
                      f"{len(hel):,}" if hel is not None else "—")

        st.markdown("### Preview: TCR Library")
        st.dataframe(lib.head(), use_container_width=True)
        fig_lib = px.pie(lib, names='epitope', title='Antigen Distribution in Library')
        st.plotly_chart(fig_lib, use_container_width=True)

with tab2:
    st.subheader("Model Training")
    if lib is not None:
        st.caption(f"Training library: {data_sources.library_origin}")

        # Real libraries carry hundreds of antigens with a long tail of
        # singletons. Selecting all of them builds a several-hundred-class
        # problem in which most classes have one example, which trains slowly
        # and scores meaninglessly, so the well-populated ones are offered as
        # the default and the counts are shown in the picker.
        antigen_counts = lib['epitope'].value_counts()
        available_antigens = antigen_counts.index.tolist()
        MIN_PER_ANTIGEN = 50
        MAX_DEFAULT_ANTIGENS = 10
        well_populated = [a for a in available_antigens
                          if antigen_counts[a] >= MIN_PER_ANTIGEN]

        if len(available_antigens) <= MAX_DEFAULT_ANTIGENS:
            default_antigens = available_antigens
        else:
            default_antigens = (well_populated or available_antigens)[
                :MAX_DEFAULT_ANTIGENS]

        selected_antigens = st.multiselect(
            "Select Target Antigens for Training",
            available_antigens,
            default=default_antigens,
            format_func=lambda a: f"{a} ({antigen_counts[a]:,})",
        )

        thin = [a for a in selected_antigens
                if antigen_counts[a] < MIN_PER_ANTIGEN]
        if thin:
            st.warning(
                f"{len(thin)} selected antigen(s) have fewer than "
                f"{MIN_PER_ANTIGEN} sequences "
                f"({', '.join(thin[:5])}{'…' if len(thin) > 5 else ''}). "
                f"Classes that thin cannot be scored reliably and drag the "
                f"macro F1 down regardless of how well the common antigens "
                f"are learnt."
            )
        if len(available_antigens) > len(selected_antigens):
            st.caption(
                f"{len(selected_antigens)} of {len(available_antigens)} "
                f"antigens selected · "
                f"{lib[lib['epitope'].isin(selected_antigens)].shape[0]:,} "
                f"sequences will be sent for training.")

        # The picker counts rows, and rows are mostly β-only. An α/β affinity
        # model trains on the paired subset alone, which for some antigens is
        # three orders of magnitude smaller — NY-ESO-1 carries ~30,000 records
        # and ~40 pairs. Shown next to the picker because that is where the
        # misleading number is, rather than left to the README.
        if selected_antigens:
            breakdown = paired_counts_by_antigen(lib, selected_antigens)
            st.caption(
                "Rows are not receptors: most public records are β-only. "
                "The paired column is what an α/β model, a predicted "
                "structure or a synthesised construct can use.")
            st.dataframe(
                breakdown.rename(columns={
                    "antigen": "Antigen", "records": "Records",
                    "distinct_beta": "Distinct β",
                    "paired_alpha": "Paired α/β"}),
                use_container_width=True, hide_index=True)

            if breakdown["paired_alpha"].isna().all():
                st.info(
                    "This library has no `cdr3_alpha` column, so none of these "
                    "clones can train a paired model or be folded. Rebuild "
                    "with `python -m src.data_loader` to carry the α chain "
                    "across where the source recorded one.")
            else:
                MIN_PAIRED = 50
                thin_paired = breakdown[
                    breakdown["paired_alpha"].fillna(0) < MIN_PAIRED]
                if len(thin_paired):
                    named = ", ".join(
                        f"{r.antigen} ({int(r.paired_alpha):,} of "
                        f"{int(r.records):,})"
                        for r in thin_paired.head(5).itertuples())
                    st.warning(
                        f"Fewer than {MIN_PAIRED} paired α/β receptors for: "
                        f"{named}"
                        f"{'…' if len(thin_paired) > 5 else ''}. The β-only "
                        f"model still trains on every row, but a paired model "
                        f"sees only those few, and any structure or construct "
                        f"for the rest needs an α chain entered by hand.")

        # A row asserting that a TCR binds peptide X on allele Y, where Y is
        # not predicted to present X, is more likely a mis-annotation than a
        # discovery. Offered as an audit rather than run automatically: it is a
        # neural network call per allele, and it is a judgement about the data
        # rather than a step in training.
        if selected_antigens:
            with st.expander("Audit: are these antigens' peptides presented?"):
                pres_status = presentation_status(API_URL)
                if not pres_status.get("available"):
                    st.caption(
                        f"Unavailable. {pres_status.get('message', '')}")
                else:
                    st.caption(
                        "Scores the distinct peptide–HLA pairs behind the "
                        "selected antigens. Pairs the allele is not predicted "
                        "to present are usually annotation errors, and they "
                        "train the model on complexes that do not occur.")
                    subset = lib[lib["epitope"].isin(selected_antigens)]
                    if {"peptide", "mhc_allele"} <= set(subset.columns):
                        counted = (subset.groupby(["peptide", "mhc_allele"])
                                   .size().sort_values(ascending=False)
                                   .reset_index(name="rows").head(150))
                        if st.button("Run presentation audit"):
                            with st.spinner(
                                    f"Scoring {len(counted)} pair(s)…"):
                                frame, summary, error = predict_presentation(
                                    API_URL,
                                    tuple(counted["peptide"].astype(str)),
                                    tuple(counted["mhc_allele"].astype(str)))
                            if error:
                                st.error(error)
                            else:
                                merged = counted.join(
                                    frame[["affinity_nm",
                                           "affinity_percentile",
                                           "presentation_score",
                                           "binder_class", "problem"]])
                                a, b, c = st.columns(3)
                                a.metric("Strong", summary["strong"])
                                b.metric("Weak", summary["weak"])
                                c.metric("Not presented",
                                         summary["non_binder"])
                                suspect = merged[
                                    merged["binder_class"] == "non-binder"]
                                if len(suspect):
                                    st.warning(
                                        f"{len(suspect)} pair(s) covering "
                                        f"{int(suspect['rows'].sum()):,} "
                                        f"library rows are not predicted to be "
                                        f"presented. Worth checking the allele "
                                        f"annotation before training on them.")
                                st.dataframe(
                                    merged.round(3), use_container_width=True,
                                    hide_index=True)
                                st.caption(
                                    "This is a data-quality check, not a "
                                    "training input. The presentation score is "
                                    "constant per peptide–HLA pair, so feeding "
                                    "it to the affinity model could only help "
                                    "the model identify the epitope — the "
                                    "shortcut `peptide_shortcut_auc` exists to "
                                    "catch.")
                    else:
                        st.caption(
                            "This library has no `peptide`/`mhc_allele` "
                            "columns to audit.")

        # Said before training rather than after: with one antigen the
        # specificity half of the run cannot produce anything, and finding that
        # out from an unevaluated model afterwards reads like a failure.
        if len(selected_antigens) == 1:
            st.warning(
                f"Only **{selected_antigens[0]}** is selected. A specificity "
                f"model tells antigens apart, so a one-antigen model has "
                f"nothing to tell apart — it returns probability 1.0 for every "
                f"sequence, cannot be evaluated, and candidate ranking in the "
                f"Results tab stays unavailable. Add a second antigen for that. "
                f"The affinity model does train on one antigen: it learns "
                f"binder versus non-binder for this peptide."
            )

        # Binders that are variations on one receptor make every binder /
        # non-binder split trivial, so the affinity model scores near-perfectly
        # while having learned only which study a sequence came from. Cheap
        # enough to check here, where the antigen can still be changed.
        low_diversity = []
        for antigen in selected_antigens:
            share = antigen_family_share(
                lib, data_sources.library_origin, antigen)
            if share is not None and share > 0.5:
                low_diversity.append((antigen, share))
        for antigen, share in low_diversity:
            st.warning(
                f"**{antigen}**: {share:.0%} of its distinct CDR3s lie within "
                f"one substitution of each other — a mutational scan of a "
                f"single receptor rather than TCRs collected from donors. Both "
                f"models will separate these sequences from anything else "
                f"almost perfectly without learning about binding. Treat any "
                f"score involving this antigen as uninformative."
            )


        # Non-binders for the affinity model, best source first. Sequenced
        # donor CDR3s win when there are any, and `hel` is now always
        # sequenced — the generated repertoires that used to have to be
        # excluded here no longer exist. Otherwise a V(D)J recombination model
        # beats both remaining options: it is unlimited, so the negatives need
        # not be recycled, and unlike the library's other antigens it is not a
        # pile of TCRs selected for binding something else.
        n_training_rows = int(
            lib["epitope"].isin(selected_antigens).sum()) if selected_antigens else 0
        background_cdr3 = None
        background_alpha_cdr3 = None
        background_note = None
        if hel is not None:
            background_cdr3 = hel["cdr3"].dropna().astype(str).tolist()
            background_note = (
                f"{len(set(background_cdr3)):,} CDR3s from the uploaded healthy "
                f"repertoire")
            # An uploaded repertoire is bulk-sequenced unless it says otherwise,
            # so it carries no α chains; the paired model then falls back to
            # shuffling receptors from within the library.
            if "cdr3_alpha" in hel.columns:
                paired_bg = hel.dropna(subset=["cdr3", "cdr3_alpha"])
                if len(paired_bg):
                    background_cdr3 = paired_bg["cdr3"].astype(str).tolist()
                    background_alpha_cdr3 = (
                        paired_bg["cdr3_alpha"].astype(str).tolist())
                    background_note = (
                        f"{len(paired_bg):,} paired α/β receptors from the "
                        f"uploaded healthy repertoire")
        elif simulator_ready and n_training_rows:
            # Matched to the positives so every negative is a distinct sequence
            # rather than the same few resampled.
            n_background = min(max(n_training_rows, 2000), 50000)
            background_cdr3 = simulated_background(n_background)
            background_alpha_cdr3 = simulated_background_alpha(n_background)
            background_note = (
                f"{len(background_cdr3):,} CDR3s simulated with OLGA's V(D)J "
                f"recombination model, with α chains for the paired model")
        if background_cdr3 is None:
            others = lib.loc[~lib["epitope"].isin(selected_antigens), "cdr3"]
            others = others.dropna().astype(str).drop_duplicates()
            if len(others):
                background_cdr3 = others.tolist()
                background_note = (
                    f"{len(others):,} CDR3s from the library's other "
                    f"{lib.loc[~lib['epitope'].isin(selected_antigens), 'epitope'].nunique():,} "
                    f"antigens")

        if background_note:
            st.caption(f"Affinity-model non-binders: {background_note}.")
            # Synthetic CDR3s are random strings, so any background at all is a
            # different population and the affinity model separates the two on
            # sequence alone. The post-training warning is then guaranteed —
            # cheaper to say why here than after the run.
            if data_sources.is_synthetic_library:
                st.warning(
                    "The library's CDR3s are random strings, so these "
                    "non-binders are a visibly different population and the "
                    "affinity model will separate the two classes from the TCR "
                    "alone, without learning anything about binding. Training "
                    "will report that. Only a real library gives the affinity "
                    "model a meaningful test."
                )
        else:
            st.caption(
                "Affinity-model non-binders: none available — every antigen in "
                "the library is selected and no healthy repertoire is uploaded, "
                "so negatives have to be shuffled from within the library.")

        # The same sequences serve as the specificity model's rejection class,
        # which is what stops its probabilities from having to add up to 1
        # across the trained antigens — without it every clone scored, binder
        # or not, comes back with a confident best antigen. One difference:
        # a sequence trained as background is memorised as background, so the
        # patient's own clones are withheld. They are the clones being scored,
        # and a candidate that happens to also sit in the healthy repertoire
        # would otherwise be rejected by recall rather than by inference.
        background_cdr3_specificity = background_cdr3
        if background_cdr3 is not None and pat is not None:
            patient_clones = set(pat["cdr3"].dropna().astype(str))
            background_cdr3_specificity = [
                c for c in background_cdr3 if str(c) not in patient_clones]
            n_withheld = len(background_cdr3) - len(background_cdr3_specificity)
        else:
            n_withheld = 0

        if background_cdr3_specificity:
            st.caption(
                f"Specificity-model rejection class: "
                f"{len(set(background_cdr3_specificity)):,} CDR3s"
                + (f", after withholding {n_withheld:,} that are also in the "
                   f"patient repertoire" if n_withheld else "")
                + ". Specificity scores will be open-set — a clone can score "
                  "low on every antigen."
            )
        else:
            st.warning(
                "No rejection class available, so the specificity model is "
                "closed-set: its probabilities add up to 1 across the selected "
                "antigens, and **every** clone scored — including one that "
                "binds nothing — gets a confident best antigen. Read the "
                "specificity score as *which of these antigens, assuming one "
                "of them*, not as evidence that the clone binds. Upload a "
                "healthy repertoire, install OLGA, or leave an antigen "
                "unselected to supply one."
            )

        if st.button("Start Training"):
            if not selected_antigens:
                st.error("Please select at least one antigen for training.")
            else:
                with st.spinner("Training models on FastAPI backend..."):
                    try:
                        # The backend filters to target_antigens anyway, so
                        # only the selected rows are worth serialising — the
                        # whole library is ~12 MB of JSON for a real dataset.
                        training_rows = lib[lib["epitope"].isin(selected_antigens)]
                        payload = {
                            "library_data": records_for_json(training_rows),
                            "target_antigens": selected_antigens,
                            "n_estimators": n_estimators,
                            "test_size": test_size,
                            "feat_method": feat_method,
                            "group_mode": group_mode,
                            "background_cdr3": background_cdr3,
                            "background_alpha_cdr3": background_alpha_cdr3,
                            "background_cdr3_specificity":
                                background_cdr3_specificity,
                        }
                        resp = httpx.post(f"{API_URL}/api/v1/train", json=payload, timeout=None)
                        if resp.status_code == 200:
                            data = resp.json()
                            st.session_state.model_trained = True
                            st.session_state.metrics = data["metrics"]
                            st.session_state.affinity_metrics = data.get("affinity_metrics")
                            st.session_state.affinity_error = data.get("affinity_error")
                            st.session_state.paired_affinity_metrics = data.get(
                                "paired_affinity_metrics")
                            st.session_state.paired_affinity_error = data.get(
                                "paired_affinity_error")
                            st.session_state.antigens = data["antigens"]
                            # Anything scored by the previous model describes
                            # antigens this one may not even have, so drop it
                            # rather than leave a stale table under new metrics.
                            st.session_state.pop("results", None)
                            st.session_state.pop("specificity_scores", None)
                            st.success("Models trained on backend server.")
                        else:
                            st.error(f"Backend failed: {resp.text}")
                    except Exception as e:
                        st.error(f"Failed to communicate with API backend: {e}")

        if st.session_state.get("model_trained", False):
            m = st.session_state.metrics

            st.markdown("### Specificity Model")
            if m.get("accuracy") is None:
                st.warning(f"Not evaluated — {m.get('evaluation')}")
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{m['accuracy']:.2%}")
                baseline = m.get("majority_class_baseline")
                c2.metric(
                    "Majority baseline",
                    f"{baseline:.2%}" if baseline is not None else "n/a",
                    delta=f"{(m['accuracy'] - baseline):+.2%}" if baseline is not None else None,
                    help="Accuracy of always predicting the most common antigen. "
                         "Accuracy is only meaningful relative to this.",
                )
                c3.metric(
                    "Macro F1", f"{m['macro_f1']:.3f}",
                    help="Averaged equally over antigens, so rare antigens count "
                         "as much as common ones. Usually the honest headline "
                         "number on imbalanced repertoire data.",
                )
                c4.metric(
                    "ROC-AUC", f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "n/a")

                if baseline is not None and m["accuracy"] - baseline < 0.01:
                    st.warning(
                        f"Accuracy is within one point of the majority-class "
                        f"baseline ({baseline:.1%}). The model is barely "
                        f"outperforming always guessing the most common antigen "
                        f"— read Macro F1 instead."
                    )

                if m.get("open_set"):
                    b1, b2, b3 = st.columns(3)
                    b1.metric(
                        "Background rows", f"{m.get('n_background', 0):,}",
                        help="Rejection-class training rows. Probability mass "
                             "can leave the antigens, so the specificity score "
                             "is the model's answer to 'does this clone bind "
                             "this antigen at all'.",
                    )
                    br = m.get("background_recall")
                    b2.metric(
                        "Background caught",
                        f"{br:.1%}" if br is not None else "n/a",
                        help="Share of held-out background CDR3s the model "
                             "rejects. Low means non-binders still slip "
                             "through with a confident antigen.",
                    )
                    rr = m.get("antigen_reject_rate")
                    b3.metric(
                        "Real binders rejected",
                        f"{rr:.1%}" if rr is not None else "n/a",
                        help="Share of held-out *binders* thrown away as "
                             "background — candidates the triage loses. The "
                             "cost of the rejection class, against the "
                             "false positives it removes.",
                    )
                    af1 = m.get("antigen_macro_f1")
                    if af1 is not None:
                        st.caption(
                            f"Macro F1 over the antigens alone, excluding the "
                            f"rejection class: **{af1:.3f}**. Binder-vs-"
                            f"background is usually the easiest class in the "
                            f"problem, so it lifts the headline Macro F1 "
                            f"without saying anything about telling the "
                            f"antigens apart."
                        )
                else:
                    st.warning(
                        "Closed-set model — no rejection class was supplied, so "
                        "these probabilities add up to 1 across the antigens. "
                        "The specificity score is conditional on the clone "
                        "binding one of them; it cannot say that it binds none."
                    )

                g = m.get("grouping", {})
                st.caption(
                    f"{m.get('evaluation')} · {m.get('n_train')} train / "
                    f"{m.get('n_test')} test · {g.get('n_clusters')} groups from "
                    f"{g.get('n_sequences')} sequences"
                )
                if g.get("fell_back"):
                    st.info(f"Grouping note: {g.get('note')}")

            st.markdown("### Affinity Model — CDR3β only")
            am = st.session_state.get("affinity_metrics")
            if st.session_state.get("affinity_error"):
                st.error(f"Affinity model failed to train: {st.session_state.affinity_error}")
            elif am:
                st.caption(
                    "Trained on every row of the selected antigens. Sees "
                    "`[CDR3β | peptide | HLA]` — not the α chain, which "
                    "contacts roughly half the peptide.")
                render_affinity_metrics(am)

            # Reported separately rather than merged: the paired model trains
            # on a smaller, differently selected set of rows, so its AUC is not
            # comparable with the one above and averaging or replacing them
            # would hide which clones each number can actually describe.
            st.markdown("### Affinity Model — paired α/β")
            pm = st.session_state.get("paired_affinity_metrics")
            paired_error = st.session_state.get("paired_affinity_error")
            if pm:
                st.caption(
                    f"Trained on the {pm.get('n_rows_paired', 0):,} rows "
                    f"carrying a paired α chain, of "
                    f"{pm.get('n_rows_available', 0):,} for these antigens. "
                    f"Sees `[CDR3β | CDR3α | peptide | HLA]`. Only clones whose "
                    f"α chain is known can be scored by it, so its AUC is not "
                    f"comparable with the β-only model's above — different "
                    f"rows, different question.")
                render_affinity_metrics(pm)
            elif paired_error:
                st.info(f"No paired α/β model: {paired_error}")

            st.info(f"Target antigens: {', '.join(st.session_state.antigens)}")

with tab3:
    st.subheader("Active TCR Candidates")
    st.caption(
        f"Library: {data_sources.library_origin} · Repertoires: {data_sources.repertoire_origin}")

    # Ranking is only as meaningful as the repertoires it runs on, so the
    # provenance warnings belong here rather than only on the overview.
    for message in data_sources.warnings:
        st.warning(message)

    if not data_sources.can_rank_candidates:
        st.info(
            "Candidate ranking compares how often a clone occurs in a patient "
            "against a healthy donor, so it needs both repertoires as CSVs "
            "with `cdr3` and `count` columns — VDJdb and McPAS carry neither, "
            "which is why a real library alone cannot produce this ranking. "
            "Upload both in the sidebar. There is deliberately no generated "
            "stand-in: a repertoire the app invents plants the clones the "
            "ranking then finds, so the table would be reporting its own "
            "answer key. **Scoring sequences against the trained antigens "
            "works without them** — see below."
        )
    elif not st.session_state.get("model_trained", False):
        st.info("Train the model in the 'Training' tab to rank candidates.")

    single_class = bool(
        (st.session_state.get("metrics") or {}).get("single_class"))
    if single_class and st.session_state.get("model_trained", False):
        st.warning(
            f"The model was trained on one antigen "
            f"(**{', '.join(st.session_state.antigens)}**) and no background, "
            f"so it has no specificity to predict — it would score every clone "
            f"1.00. Clones below are ranked by expansion alone and the "
            f"specificity and effectiveness columns are left empty. Retrain "
            f"with at least two antigens, or with a rejection class, to rank "
            f"on both."
        )

    if st.session_state.get("model_trained", False) and pat is not None and hel is not None:
        target_antigen = st.selectbox("Select Target Antigen for Scoring", ["None"] + list(st.session_state.antigens))

        stat_col1, stat_col2 = st.columns(2)
        min_count = stat_col1.number_input(
            "Minimum patient reads to test", min_value=1, max_value=1000,
            value=2, step=1,
            help="An expansion index is a ratio of two sampled frequencies, so "
                 "each clone is also tested (one-sided Fisher exact on the read "
                 "counts, Benjamini-Hochberg corrected). A clone seen this few "
                 "times cannot reach significance at any depth, so it is "
                 "reported untested rather than spending FDR power.")
        fdr_alpha = stat_col2.number_input(
            "FDR level", min_value=0.001, max_value=0.5, value=0.05,
            step=0.01, format="%.3f",
            help="Benjamini-Hochberg false-discovery rate across the tested "
                 "clones.")

        if st.button("Run Analysis"):
            with st.spinner("Analyzing repertoires and scoring clones on backend..."):
                try:
                    payload = {
                        "patient_data": pat.to_dict(orient="records"),
                        "healthy_data": hel.to_dict(orient="records"),
                        "target_antigen": None if target_antigen == "None" else target_antigen,
                        "min_count": int(min_count),
                        "fdr_alpha": float(fdr_alpha),
                    }
                    resp = httpx.post(f"{API_URL}/api/v1/analyze", json=payload, timeout=None)
                    if resp.status_code == 200:
                        st.session_state.results = pd.DataFrame(resp.json())
                        st.success("Analysis complete!")
                    else:
                        st.error(f"Backend failed: {resp.text}")
                except Exception as e:
                    st.error(f"API Error: {e}")
            
        if st.session_state.get("results", None) is not None:
            res = st.session_state.results
            st.dataframe(res.head(20), use_container_width=True)

            # What the ranking is and is not. Both halves of the score are
            # relative — a percentile within this run — and the expansion half
            # has a test behind it that most clones in a shallow repertoire
            # will not pass.
            if "expansion_significant" in res.columns:
                n_tested = int(res["expansion_tested"].sum())
                n_sig = int(res["expansion_significant"].sum())
                st.caption(
                    f"{n_tested:,} of {len(res):,} clones had enough reads to "
                    f"test; **{n_sig:,}** are expanded above the baseline at "
                    f"FDR {fdr_alpha:g} (`expansion_q`). `effectiveness_score` "
                    f"is the geometric mean of the expansion-evidence and "
                    f"specificity percentiles — an ordering within this run, "
                    f"not a quantity, and not comparable to another run."
                )
                if n_tested and not n_sig:
                    st.warning(
                        "No clone's expansion survives multiple-testing "
                        "correction. At this sequencing depth the ratios in "
                        "`expansion_index` are consistent with sampling noise, "
                        "so the ordering below is a ranking of unsupported "
                        "differences. A deeper baseline is what changes this."
                    )

            if "p_background" in res.columns and res["p_background"].notna().any():
                st.caption(
                    "`p_background` is the probability the specificity model "
                    "put on *none of the trained antigens*. A clone with a high "
                    "value is one the model declined to assign, however high "
                    "its best antigen score looks."
                )
            elif "specificity_score" in res.columns:
                st.caption(
                    "⚠️ Closed-set specificity: the model had no rejection "
                    "class, so `specificity_score` is conditional on the clone "
                    "binding one of the trained antigens. It is not evidence "
                    "that it binds any of them."
                )

            # Ranking runs on beta, so the table is a list of half-receptors
            # unless the alpha is shown beside it. The count says how many of
            # the top clones could actually be built.
            if "alpha_source" in res.columns:
                top = res.head(20)
                n_paired = int((top["alpha_source"] == "observed").sum())
                st.caption(
                    f"{n_paired} of the top {len(top)} clones have their α "
                    f"chain on record (`alpha_source` = observed) and can be "
                    f"folded or synthesised as a receptor. The rest were "
                    f"sequenced β-only; their α is left blank rather than "
                    f"filled from a similar clone, which would be noise — "
                    f"β sequences within one edit of each other share an α "
                    f"{NEIGHBOUR_ALPHA_AGREEMENT:.2%} of the time."
                )

            # --- Clinical Benchmarking ---
            st.divider()
            st.subheader("🏆 Clinical Benchmarking")
            st.markdown("Comparing newly identified candidates with clinically established gold-standard TCRs (e.g. 1G4, DMF5).")
            
            benchmark_results = res.merge(
                CLINICAL_CONTROLS[['cdr3', 'reference']], 
                on='cdr3', 
                how='inner'
            )
            
            if not benchmark_results.empty:
                rank_col = "expansion_index" if single_class else "effectiveness_score"
                st.dataframe(
                    benchmark_results[['reference', 'cdr3', 'specificity_score', 'expansion_index', 'effectiveness_score']].sort_values(rank_col, ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
                top_benchmark_score = benchmark_results[rank_col].max()
                new_clones = res[~res['cdr3'].isin(CLINICAL_CONTROLS['cdr3'].tolist())]
                outperformers = new_clones[new_clones[rank_col] > top_benchmark_score]

                if not outperformers.empty:
                    st.info(
                        f"{len(outperformers)} candidates score above the highest "
                        f"clinical control on this heuristic. "
                        + ("Ranking here is expansion only — no specificity was "
                           "predicted — so this says the clone is more expanded "
                           "in the patient, nothing about what it binds. "
                           if single_class else
                           "The effectiveness score is a percentile ordering "
                           "within this run — expansion evidence and predicted "
                           "specificity — so scoring above a control means "
                           "ranking above it here, not binding better; ")
                        + "It is a triage ranking for wet-lab follow-up, not "
                          "evidence of greater clinical efficacy than the "
                          "validated TCRs it is being compared against."
                    )
            else:
                st.info(
                    "ℹ️ Clinical controls not detected in this analysis. They "
                    "are part of the synthetic set — select the synthetic "
                    "training library to see them.")

            st.divider()
            st.subheader("Visual Analysis")
            
            # 1. Bubble Chart: expansion against specificity, where there is a
            # specificity to plot — a one-antigen model leaves that axis empty,
            # so show the expansion it does have rather than a blank panel.
            if single_class:
                fig_bubble = px.scatter(
                    res,
                    x="expansion_index",
                    y="frequency_patient",
                    size="count_patient",
                    hover_name="cdr3",
                    log_x=True,
                    log_y=True,
                    title="TCR Expansion vs. Patient Frequency (no specificity predicted)",
                    labels={"expansion_index": "Expansion Index (log)",
                            "frequency_patient": "Patient frequency (log)"}
                )
            else:
                fig_bubble = px.scatter(
                    res,
                    x="expansion_index",
                    y="specificity_score",
                    size="count_patient",
                    color="effectiveness_score",
                    hover_name="cdr3",
                    log_x=True,
                    title="TCR Expansion vs. Predicted Specificity",
                    labels={"expansion_index": "Expansion Index (log)", "specificity_score": "Specificity Score"}
                )
            st.plotly_chart(fig_bubble, use_container_width=True)

            # 2. Top Clones Comparison
            top_n = res.head(10)
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(name='Patient Freq', x=top_n['cdr3'], y=top_n['frequency_patient']))
            fig_bar.add_trace(go.Bar(name='Healthy Freq', x=top_n['cdr3'], y=top_n['frequency_healthy']))
            fig_bar.update_layout(
                barmode='group',
                title=("Top 10 Most Expanded Clones: Repertoire Comparison"
                       if single_class else
                       "Top 10 High-Effectiveness Clones: Repertoire Comparison"))
            st.plotly_chart(fig_bar, use_container_width=True)
            
            # Synthesis section
            st.divider()
            st.subheader("🧬 DNA Synthesis Construct Assembly")
            st.caption(
                "Builds a bicistronic alpha-2A-beta construct from germline "
                "IMGT V/J/C sequences via stitchr. V, J and constant regions are "
                "germline nucleotide sequence; only the CDR3 junction is "
                "back-translated, using human codon usage."
            )

            selected_tcr = st.selectbox(
                "Select Candidate for DNA Assembly", res.head(5)['cdr3'].tolist())

            # Both chains have to come from the same cell. The ranking is done
            # on β alone, so a highly ranked clone may simply have no α on
            # record — in which case there is no construct to build, and the
            # section says so rather than stitching the β to a stand-in α.
            clonotype, clonotype_problem = lookup_clonotype(lib, selected_tcr)
            if clonotype_problem:
                st.info(
                    f"No construct can be assembled for this candidate. "
                    f"{clonotype_problem}")
            else:
                st.caption(
                    f"Paired chains from the library — "
                    f"β `{clonotype['cdr3_beta']}` "
                    f"({clonotype['v_beta']}/{clonotype['j_beta']}) · "
                    f"α `{clonotype['cdr3_alpha']}` "
                    f"({clonotype['v_alpha']}/{clonotype['j_alpha']})."
                )
                if data_sources.is_synthetic_library:
                    st.warning(
                        "This library is synthetic: its α and β chains were "
                        "drawn independently, so the construct below is a "
                        "demonstration of the assembly step and not a sequence "
                        "to order."
                    )
                options = fetch_assembly_options(API_URL)
                presets = options.get("constant_presets", {})
                tables = options.get("codon_usage_tables", {})
                all_sites = options.get("restriction_sites", {})

                c1, c2, c3 = st.columns(3)
                linker = c1.selectbox("2A linker", ["T2A", "P2A", "E2A", "F2A"])
                add_kozak = c2.checkbox("Add Kozak (5')", value=True)
                add_stop = c3.checkbox("Add stop codon (3')", value=True)

                # Constant regions decide whether the construct pairs with
                # itself or with the recipient cell's own TCR, so this is the
                # consequential choice on this panel, not the 2A linker.
                preset_keys = list(presets) or ["human"]
                constant_preset = st.selectbox(
                    "Constant regions",
                    preset_keys,
                    format_func=lambda k: presets.get(k, {}).get("label", k),
                    help=("Wild-type human constants mispair with the "
                          "endogenous TCR of the cell you transduce. The other "
                          "options suppress that, each with its own cost."),
                )
                if constant_preset in presets:
                    st.caption(
                        f"{presets[constant_preset]['note']} "
                        f"α: `{presets[constant_preset]['alpha']}` · "
                        f"β: `{presets[constant_preset]['beta']}`")

                with st.expander("Codon usage, recoding and vector context"):
                    st.caption(
                        "The codon tables below set how the CDR3 junction is "
                        "back-translated. They do **not** recode the germline "
                        "V, J and constant segments — measured on a real "
                        "construct, switching tables moves overall GC by 0.001 "
                        "and changes no GC window and no repeat. Use recoding "
                        "for that.")
                    table_names = ["(stitchr default)"] + sorted(tables)
                    cu1, cu2 = st.columns(2)
                    cu_alpha = cu1.selectbox("α junction codon usage", table_names)
                    cu_beta = cu2.selectbox("β junction codon usage", table_names)

                    backbone_sites = st.multiselect(
                        "Restriction enzymes the backbone uses",
                        sorted(all_sites),
                        help=("Sites are always reported. Naming the enzymes "
                              "your vector uses is what turns a found site "
                              "into a QC failure — and lets recoding remove "
                              "it."),
                    )
                    recode = st.checkbox(
                        "Recode synonymously (fix local GC, break direct "
                        "repeats, clear the sites above)",
                        value=False,
                        help=("Rewrites codons without changing the protein. "
                              "Off by default because the result is no longer "
                              "the germline sequence, which matters when "
                              "comparing against a reference or a read."),
                    )
                    preserve = st.number_input(
                        "Leave the first N codons untouched", min_value=0,
                        max_value=400, value=0, step=10,
                        help=("Keeps the leader and V domain germline and "
                              "recodes only what follows."),
                        disabled=not recode,
                    )

                if st.button("Generate Full-Length DNA"):
                    with st.spinner("Stitching construct via stitchr..."):
                        try:
                            payload = {
                                "v_alpha": clonotype['v_alpha'],
                                "j_alpha": clonotype['j_alpha'],
                                "cdr3_alpha": clonotype['cdr3_alpha'],
                                "v_beta": clonotype['v_beta'],
                                "j_beta": clonotype['j_beta'],
                                "cdr3_beta": clonotype['cdr3_beta'],
                                "linker": linker,
                                "add_kozak": add_kozak,
                                "add_stop": add_stop,
                                "constant_preset": constant_preset,
                                "codon_usage_alpha": tables.get(cu_alpha),
                                "codon_usage_beta": tables.get(cu_beta),
                                "restriction_sites": {
                                    name: all_sites[name]
                                    for name in backbone_sites
                                } or None,
                                "recode": recode,
                                "preserve_leading_codons": int(preserve),
                            }
                            resp = httpx.post(
                                f"{API_URL}/api/v1/assemble", json=payload, timeout=120)
                            if resp.status_code == 200:
                                data = resp.json()
                                qc = data["qc"]
                                if qc["passed"]:
                                    st.success(
                                        f"Construct assembled: {data['length']:,} nt, "
                                        f"in frame, no internal stop codons, "
                                        f"GC {qc['gc_content']:.1%}.")
                                elif not qc.get("reading_frame_ok", True):
                                    st.error(
                                        "Construct assembled but the reading "
                                        "frame is broken — it would not "
                                        "translate. Do not order this:")
                                    for issue in qc.get("reading_frame_issues",
                                                        qc["issues"]):
                                        st.write(f"- {issue}")
                                else:
                                    # A frame-clean construct that a vendor
                                    # would reject is a different finding from
                                    # one that would not translate, and it is
                                    # usually fixable by recoding rather than
                                    # by picking another clone.
                                    st.warning(
                                        "The construct translates, but a "
                                        "synthesis vendor is likely to reject "
                                        "it as written:")
                                    for issue in qc.get("vendor_issues", []):
                                        st.write(f"- {issue}")
                                    if not data.get("recoded"):
                                        st.caption(
                                            "Most of these clear with "
                                            "**Recode synonymously** above.")

                                st.caption(
                                    f"Constant regions: {data['constant_label']} "
                                    f"(α `{data['constant_alpha']}`, "
                                    f"β `{data['constant_beta']}`)")
                                for note in data.get("modifications", []):
                                    st.caption(f"Modification — {note}")
                                for note in data.get("leader", []):
                                    st.caption(f"Signal peptide — {note}")
                                if data.get("recoding"):
                                    r = data["recoding"]
                                    st.caption(
                                        f"Recoded {r['codons_changed']} of "
                                        f"{r['codons']} codons; protein "
                                        f"unchanged. Restriction sites "
                                        f"removed: {r.get('sites_repaired', 0)}."
                                    )
                                found = qc.get("restriction_sites") or {}
                                if found and not qc.get(
                                        "restriction_sites_enforced", False):
                                    st.caption(
                                        "Restriction sites present (not "
                                        "judged — no backbone chosen): "
                                        + ", ".join(sorted(found)))
                                for w in data.get("warnings", []):
                                    st.warning(w)
                                st.code(data["full_dna"], language="text")
                                st.download_button(
                                    "Download FASTA",
                                    data=f">{selected_tcr}_{linker}_construct\n"
                                         f"{data['full_dna']}\n",
                                    file_name=f"{selected_tcr}_construct.fasta",
                                    mime="text/plain",
                                )
                            else:
                                st.error(
                                    f"Assembly failed "
                                    f"({resp.status_code}): "
                                    f"{resp.json().get('detail', resp.text)}")
                        except Exception as e:
                            st.error(f"API Error: {e}")

    # --- Scoring sequences, which needs no repertoires -----------------------
    # The ranking above is unavailable to anyone without clone counts, and the
    # public libraries have none. This asks what the trained model can answer
    # by itself, so a real library still produces a result.
    st.divider()
    st.subheader("🔎 Score TCR sequences against the trained antigens")

    if not st.session_state.get("model_trained", False):
        st.info("Train a model in the 'Training' tab to score sequences.")
    elif single_class:
        st.warning(
            f"Trained on one antigen "
            f"(**{', '.join(st.session_state.antigens)}**), so every sequence "
            f"scores 1.00 and there is nothing to compare. Retrain on at least "
            f"two antigens to score specificity. To ask whether one TCR binds "
            f"this antigen's peptide, use the **Affinity Prediction** tab, "
            f"which is the question a one-antigen model can answer."
        )
    else:
        st.markdown(
            f"Paste CDR3β sequences, one per line, or upload a CSV with a "
            f"`cdr3` column. Each is scored against "
            f"**{', '.join(st.session_state.antigens)}** — the antigens this "
            f"model was trained on. A probability says which of those the "
            f"sequence most resembles, not whether it binds anything: a TCR "
            f"specific for something else entirely still gets its highest score "
            f"here."
        )

        sc1, sc2 = st.columns([2, 1])
        pasted = sc1.text_area(
            "CDR3β sequences",
            value="\n".join(CLINICAL_CONTROLS["cdr3"].tolist()),
            height=150,
            help="Prefilled with the clinical control TCRs (1G4, DMF5).",
        )
        scored_file = sc2.file_uploader(
            "…or a CSV with a `cdr3` column", type="csv", key="score_csv")

        to_score = [s.strip() for s in pasted.splitlines() if s.strip()]
        if scored_file is not None:
            try:
                up = pd.read_csv(scored_file)
                if "cdr3" not in up.columns:
                    st.error(
                        f"The uploaded CSV has no `cdr3` column. Found: "
                        f"{', '.join(map(str, up.columns[:8]))}.")
                    to_score = []
                else:
                    to_score = up["cdr3"].dropna().astype(str).tolist()
                    st.caption(f"{len(to_score):,} sequences read from the CSV.")
            except Exception as e:
                st.error(f"Could not read the CSV: {e}")
                to_score = []

        if st.button("Score sequences", disabled=not to_score):
            st.session_state.pop("specificity_scores", None)
            with st.spinner("Scoring on backend..."):
                try:
                    resp = httpx.post(
                        f"{API_URL}/api/v1/predict/specificity",
                        json={"cdr3": to_score}, timeout=300)
                    if resp.status_code == 200:
                        st.session_state.specificity_scores = resp.json()
                    else:
                        st.error(
                            f"Scoring failed: "
                            f"{resp.json().get('detail', resp.text)}")
                except Exception as e:
                    st.error(f"API Error: {e}")

        scores = st.session_state.get("specificity_scores")
        if scores:
            scored = pd.DataFrame(scores["scored"])
            if scores.get("n_rejected"):
                st.warning(
                    f"{scores['n_rejected']} of {scores['n_supplied']} "
                    f"sequences were not scored: a CDR3 must be 8-25 residues "
                    f"of the 20 standard amino acids.")
            lead = ["cdr3", "best_antigen", "best_probability"]
            st.dataframe(
                scored[lead + [c for c in scored.columns if c not in lead]],
                use_container_width=True, hide_index=True)
            st.download_button(
                "Download scores (CSV)",
                data=scored.to_csv(index=False),
                file_name="tcr_specificity_scores.csv",
                mime="text/csv")

            spread = float(scored["best_probability"].max()
                           - scored["best_probability"].min())
            if len(scored) > 1 and spread < 0.05:
                st.info(
                    f"Every sequence scored within {spread:.3f} of the others, "
                    f"so the model is not distinguishing them — expected when "
                    f"the sequences are unrelated to the trained antigens.")

with tab4:
    st.header("🔗 pMHC Binding Affinity to a Custom TCR")
    if st.session_state.get("model_trained", False):
        affinity_error = st.session_state.get("affinity_error")
        affinity_ready = (
            st.session_state.get("affinity_metrics") is not None
            and not affinity_error
        )

        st.markdown(
            "Choose a **target peptide** and **HLA allele**, paste a **custom "
            "CDR3**, and the trained affinity model returns a binding "
            "probability. This is a sequence-based score, not a physical docking "
            "energy."
        )

        if affinity_error:
            st.error(
                "The affinity model failed to train, so binding probability is "
                f"unavailable: {affinity_error}\n\n"
                "Retrain in the 'Training' tab with a background repertoire. The "
                "optional 3D structure prediction below still works."
            )

        # Map each trained antigen to its cognate peptide + restricting allele
        # from the library, so the peptide selector doubles as a shortcut that
        # fills in the matching HLA. Users can still enter a custom peptide.
        # The peptide the model was mostly trained on, not whichever row sorted
        # first: an antigen's rows include stray minor epitopes, and NY-ESO-1's
        # first row is a 13-mer on HLA-B*07:02 seen 5 times among 29,739 rows
        # presenting SLLMWITQV on HLA-A*02:01.
        pep_map = {}
        if lib is not None and "peptide" in lib.columns:
            for ag in st.session_state.antigens:
                rows = lib[lib["epitope"] == ag].dropna(subset=["peptide"])
                if rows.empty:
                    continue
                pep = str(rows["peptide"].value_counts().idxmax())
                allele = raw_allele = None
                if "mhc_allele" in rows.columns:
                    for_pep = rows.loc[rows["peptide"] == pep, "mhc_allele"].dropna()
                    if not for_pep.empty:
                        raw_allele = str(for_pep.value_counts().idxmax())
                        # VDJdb records four-field names ('HLA-A*02:01:48') and
                        # comma-separated sets, neither of which matches the
                        # two-field picker literally. Matching the raw string
                        # dropped the cognate allele for 8 antigens — MAGE-A4
                        # among them — and fell through to the A*02:01 default.
                        # The test is whether the allele can be featurised, not
                        # whether it is one of the common ones: 12 more antigens
                        # are restricted by a class I allele outside that list,
                        # and the picker is widened below to hold them.
                        norm = normalize_allele(raw_allele)
                        allele = norm if norm in HLA_PSEUDO_SEQUENCES else None
                pep_map[ag] = (pep, allele, raw_allele)

        CUSTOM_PEPTIDE = "✏️ Custom peptide…"
        label_to_antigen = {}
        peptide_options = []
        for ag in st.session_state.antigens:
            if ag in pep_map:
                pep, allele, _ = pep_map[ag]
                label = f"{ag} — {pep}" + (f"  ({allele})" if allele else "")
            else:
                label = ag
            peptide_options.append(label)
            label_to_antigen[label] = ag
        peptide_options.append(CUSTOM_PEPTIDE)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("#### Target pMHC")
            choice = st.selectbox("Target peptide", peptide_options)
            if choice == CUSTOM_PEPTIDE:
                test_peptide = st.text_input("Peptide sequence", value="GVYDGREHTV")
                default_hla = "HLA-A*02:01"
            else:
                antigen = label_to_antigen[choice]
                test_peptide, cognate, raw_allele = pep_map.get(
                    antigen, ("GVYDGREHTV", None, None))
                default_hla = cognate or "HLA-A*02:01"
                st.caption(
                    f"Peptide **{test_peptide}** from antigen **{antigen}**."
                    + (f" Cognate allele **{cognate}** pre-selected below."
                       if cognate else "")
                )
                # Without this the picker sits on A*02:01 looking like the
                # library's answer, and the model returns a confident score for
                # a pMHC pair that does not occur — the peptide is real and the
                # allele is a default. Class II antigens (INS, HA, Gliadin, …)
                # hit this on every real library.
                if not cognate:
                    st.warning(
                        (f"The library restricts this peptide to "
                         f"**{raw_allele}**, which is not a class I allele the "
                         f"affinity model can featurise."
                         if raw_allele else
                         "The library records no restricting allele for this "
                         "peptide.")
                        + " The picker below is **not** set to this antigen's "
                          "allele — whatever you choose is your assumption, "
                          "not the library's."
                    )

            # The cognate allele has a pseudo-sequence but need not be one of
            # the common ones, and an allele the model can score is worth more
            # in this list than a tidy one.
            hla_options = COMMON_ALLELES + (
                [default_hla] if default_hla not in COMMON_ALLELES else [])
            test_hla = st.selectbox(
                "HLA allele", options=hla_options,
                index=hla_options.index(default_hla)
                if default_hla in hla_options else 0)

            # Whether the groove even holds this peptide. A confident TCR
            # score against a pMHC the allele does not present is a number
            # about a complex that never forms, and nothing else on this tab
            # would say so.
            pres_status = presentation_status(API_URL)
            if pres_status.get("available") and test_peptide and test_hla:
                pres_frame, _, pres_error = predict_presentation(
                    API_URL, (test_peptide,), (test_hla,))
                if pres_error:
                    st.caption(f"Presentation check unavailable: {pres_error}")
                else:
                    row = pres_frame.iloc[0].to_dict()
                    level, message = presentation_verdict(row)
                    getattr(st, level)(f"**Presentation** — {message}")
                    if level == "error":
                        st.caption(
                            "The affinity score below is still computed, but "
                            "it describes a receptor binding a pMHC this "
                            "allele is not predicted to display. Check the "
                            "allele before reading anything into it.")

            st.markdown("#### Custom TCR")
            test_tcr = st.text_input("CDR3 β sequence", value="CASSLGETQYF")

            # The α chain is optional because most clones do not have one on
            # record, but supplying it changes which model answers: β-only, or
            # the paired model that also sees the α half of the interface.
            paired_ready = bool(
                st.session_state.get("paired_affinity_metrics"))
            aff_clonotype, _ = lookup_clonotype(lib, test_tcr)
            if st.session_state.get("_aff_alpha_for") != test_tcr:
                st.session_state["_aff_alpha_for"] = test_tcr
                st.session_state["aff_cdr3_alpha"] = (
                    aff_clonotype["cdr3_alpha"] if aff_clonotype else "")
            test_alpha = st.text_input(
                "CDR3 α sequence (optional)", key="aff_cdr3_alpha",
                disabled=not paired_ready,
                help="Routes the score to the paired α/β model. Filled in from "
                     "the library when this β clone was sequenced as a pair.")

            if not paired_ready:
                st.caption(
                    "No paired α/β model was trained, so scores come from the "
                    "β-only model — see the Training tab for why.")
            elif test_alpha.strip():
                st.caption(
                    "Scored by the **paired α/β model**"
                    + (" — α chain from the library."
                       if aff_clonotype
                       and aff_clonotype["cdr3_alpha"] == test_alpha.strip()
                       else " — α chain as entered.")
                )
            else:
                st.caption(
                    "Scored by the **β-only model**. Add the α chain above to "
                    "use the paired model instead.")

            if st.button("Predict Binding Affinity", disabled=not affinity_ready):
                st.session_state.pop("current_aff_score", None)
                st.session_state.pop("current_aff_context", None)
                try:
                    resp = httpx.post(
                        f"{API_URL}/api/v1/predict/affinity", timeout=120, json={
                            "tcr": test_tcr, "peptide": test_peptide,
                            "hla": test_hla, "feat_method": feat_method,
                            "cdr3_alpha": test_alpha or None})
                    if resp.status_code == 200:
                        scored = resp.json()
                        st.session_state.current_aff_score = (
                            scored["binding_probability"])
                        st.session_state.current_aff_context = {
                            "tcr": test_tcr, "peptide": test_peptide,
                            "hla": test_hla,
                            "alpha": test_alpha if scored.get("used_alpha") else None,
                            "chains": scored.get("chains"),
                            "note": scored.get("note")}
                    else:
                        st.error(
                            f"Affinity prediction failed: "
                            f"{resp.json().get('detail', resp.text)}")
                except Exception as e:
                    st.error(f"API Error (affinity): {e}")

        with col2:
            st.markdown("#### Predicted binding")
            if "current_aff_score" in st.session_state:
                ctx = st.session_state.get("current_aff_context", {})
                st.metric(
                    "Binding Probability",
                    f"{st.session_state.current_aff_score:.2%}")
                if ctx:
                    st.caption(
                        f"CDR3 β `{ctx['tcr']}`"
                        + (f" + α `{ctx['alpha']}`" if ctx.get("alpha") else "")
                        + f" vs peptide `{ctx['peptide']}` on {ctx['hla']}"
                        + (f" · **{ctx['chains']}** model."
                           if ctx.get("chains") else "."))
                    if ctx.get("note"):
                        st.caption(ctx["note"])
                # The warning belongs to whichever model produced this score;
                # showing the β-only model's caveats under an α/β number would
                # describe a different training run.
                if ctx.get("alpha"):
                    am = st.session_state.get("paired_affinity_metrics") or {}
                else:
                    am = st.session_state.get("affinity_metrics") or {}
                if am.get("warning"):
                    st.warning(
                        "This score comes from a model whose evaluation was "
                        "flagged during training — treat it as unreliable. "
                        f"{am['warning']}"
                    )
            elif affinity_ready:
                st.info("Enter a TCR and press **Predict Binding Affinity**.")

        # --- Whole receptors predicted for the selected pMHC ----------------
        # The question the tab above answers is "does this TCR bind?". This one
        # answers "which TCRs bind?", and answers it with both chains, because
        # a receptor is what gets ordered and expressed.
        st.divider()
        st.subheader("🧬 Receptors predicted for this pMHC — CDR3β + CDR3α")
        if not paired_ready:
            st.info(
                "This needs the paired α/β model, which was not trained — see "
                "the Training tab. Ranking receptors means scoring both "
                "chains; the β-only model reads one.")
        else:
            st.caption(
                f"Scores complete receptors from the training library against "
                f"**{test_peptide}** on **{test_hla}**. The α chain is never "
                f"generated from a β — among β sequences within one edit of "
                f"each other, {NEIGHBOUR_ALPHA_AGREEMENT:.2%} share an α — so "
                f"every candidate below is a pairing that was actually "
                f"sequenced from one cell."
            )
            rc1, rc2 = st.columns(2)
            top_n = rc1.slider("Receptors to show", 5, 100, 25, step=5)
            pool_size = rc2.slider(
                "Receptors to score", 200, 5000, 2000, step=200,
                help="How many of the library's paired receptors to rank. "
                     "Higher is slower and costs memory.")

            if st.button("Predict receptors"):
                st.session_state.pop("receptor_predictions", None)
                with st.spinner("Scoring receptors on the paired α/β model..."):
                    try:
                        resp = httpx.post(
                            f"{API_URL}/api/v1/predict/receptors", timeout=300,
                            json={"peptide": test_peptide, "hla": test_hla,
                                  "feat_method": feat_method,
                                  "top_n": top_n, "pool_size": pool_size})
                        if resp.status_code == 200:
                            st.session_state.receptor_predictions = resp.json()
                        else:
                            st.error(
                                f"Receptor prediction failed: "
                                f"{resp.json().get('detail', resp.text)}")
                    except Exception as e:
                        st.error(f"API Error (receptors): {e}")

            rp = st.session_state.get("receptor_predictions")
            if rp:
                table = pd.DataFrame(rp["receptors"])
                if table.empty:
                    st.info("No receptor could be scored for this pMHC.")
                else:
                    known = int(table.get(
                        "known_binder", pd.Series(dtype=bool)).sum())
                    st.caption(
                        f"{rp['n_scored']:,} receptors scored out of "
                        f"{rp['n_receptors_available']:,} in the library · "
                        f"{rp['n_known_binders_in_pool']:,} of the pool are "
                        f"already recorded against this pMHC, {known} of them "
                        f"in the top {len(table)}."
                    )
                    # Marked rather than hidden: these were in the training set,
                    # so they measure whether the ranking works. Reading them as
                    # discoveries would be reading the model's memory.
                    if known:
                        st.info(
                            f"{known} of the receptors below are **known "
                            f"binders** the model trained on. Their rank is a "
                            f"check that the scoring works, not a prediction. "
                            f"The rest are the actual candidates."
                        )
                    display = table.rename(columns={
                        "cdr3": "CDR3β", "cdr3_alpha": "CDR3α",
                        "v_beta": "Vβ", "j_beta": "Jβ",
                        "v_alpha": "Vα", "j_alpha": "Jα",
                        "epitope": "Library antigen",
                        "known_binder": "Known binder",
                        "binding_probability": "P(bind)"})
                    st.dataframe(
                        display[[c for c in
                                 ("CDR3β", "Vβ", "Jβ", "CDR3α", "Vα", "Jα",
                                  "P(bind)", "Known binder", "Library antigen")
                                 if c in display.columns]],
                        use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download receptors (CSV)",
                        data=table.to_csv(index=False),
                        file_name=f"receptors_{test_peptide}_{test_hla}.csv"
                                  .replace("*", "").replace(":", ""),
                        mime="text/csv")

        # --- Optional 3D structure of the entered TCR ---
        st.divider()
        with st.expander("🧬 Predict 3D structure of this TCR (optional)"):
            st.markdown(
                "The structure is predicted **for the TCR you enter** with "
                "TCRBuilder2 — a model of this receptor, not a stock reference. "
                "The CDR3 alone is not enough to fold, so full V/J genes for "
                "both chains are required, and so is the **paired α chain**: "
                "it is filled in from the library when the β clone was "
                "sequenced as a pair, and left blank when it was not. "
                "Optionally the receptor can also be shown **sitting on a "
                "peptide–MHC**, using the docking geometry of a solved complex."
            )
            if not backend_info.get("structure_available", False):
                st.warning(
                    "⚠️ Structure prediction is unavailable on the backend: "
                    f"{backend_info.get('structure_message', '')}"
                )

            bc1, bc2, bc3 = st.columns([2, 1, 1])
            struct_cdr3_beta = bc1.text_input(
                "CDR3 β", value=test_tcr, key="struct_cdr3_beta")

            # The remaining five fields describe the rest of the receptor, and
            # the library is the only place they can honestly come from. They
            # used to carry fixed defaults, which meant the structure on screen
            # was the entered β grafted onto an unrelated α — and CDR3α sits in
            # the peptide interface being displayed, so that is a different
            # receptor, not an approximation of this one.
            clonotype, clonotype_problem = lookup_clonotype(lib, struct_cdr3_beta)
            if st.session_state.get("_struct_filled_for") != struct_cdr3_beta:
                st.session_state["_struct_filled_for"] = struct_cdr3_beta
                for widget_key, column in (
                        ("struct_v_beta", "v_beta"),
                        ("struct_j_beta", "j_beta"),
                        ("struct_cdr3_alpha", "cdr3_alpha"),
                        ("struct_v_alpha", "v_alpha"),
                        ("struct_j_alpha", "j_alpha")):
                    st.session_state[widget_key] = (
                        clonotype[column] if clonotype else "")

            v_beta = bc2.text_input("V β", key="struct_v_beta")
            j_beta = bc3.text_input("J β", key="struct_j_beta")
            ac1, ac2, ac3 = st.columns([2, 1, 1])
            cdr3_alpha = ac1.text_input("CDR3 α", key="struct_cdr3_alpha")
            v_alpha = ac2.text_input("V α", key="struct_v_alpha")
            j_alpha = ac3.text_input("J α", key="struct_j_alpha")

            chains = [struct_cdr3_beta, v_beta, j_beta,
                      cdr3_alpha, v_alpha, j_alpha]
            chains_ready = all(str(c).strip() for c in chains)

            if clonotype:
                st.caption(
                    "The α chain and both V/J pairs are the library's record "
                    "for this β clone. Edit them if you have better "
                    "annotation.")
            elif chains_ready:
                st.caption(
                    "These chains were entered by hand — nothing checks that "
                    "the α and β above were sequenced from the same cell.")
            else:
                st.info(
                    f"{clonotype_problem} Fill in the α chain and the V/J genes "
                    f"above to predict a structure. They are left blank rather "
                    f"than defaulted: CDR3α forms half the peptide-binding "
                    f"surface, so a stand-in α would render a receptor that "
                    f"does not exist.")

            include_pmhc = st.checkbox(
                "Show the peptide–MHC as well (α/β + pMHC together)",
                value=True, key="struct_include_pmhc")
            pc1, pc2 = st.columns(2)
            struct_peptide = pc1.text_input(
                "Peptide", value=test_peptide, key="struct_peptide",
                disabled=not include_pmhc)
            # Carrying test_hla into the options matters: falling back to the
            # first common allele would build the complex on a different MHC
            # than the affinity score above was computed for, silently.
            struct_options = COMMON_ALLELES + (
                [test_hla] if test_hla not in COMMON_ALLELES else [])
            struct_hla = pc2.selectbox(
                "HLA allele", options=struct_options,
                index=struct_options.index(test_hla),
                key="struct_hla", disabled=not include_pmhc)
            if include_pmhc:
                st.caption(
                    "The peptide and MHC come from a solved TCR–pMHC structure "
                    "and are placed by superposing that complex's TCR onto the "
                    "predicted one. The pose is copied, **not predicted**, and "
                    "looks like a bound complex regardless of whether this TCR "
                    "actually binds — use the affinity score for that."
                )

            docking_ok = backend_info.get("docking_available", False)
            refine_pose = st.checkbox(
                "Refine the pose and score the interface",
                value=False, key="struct_refine_pose",
                disabled=not (include_pmhc and docking_ok),
                help=("Relax the copied pose against a force field and report "
                      "an interaction energy. Costs seconds to minutes per "
                      "pose." if docking_ok else
                      backend_info.get("docking_message", "")))
            refine_pose = refine_pose and include_pmhc
            n_poses = 8
            if refine_pose:
                n_poses = st.slider(
                    "Poses to refine", min_value=2, max_value=16, value=8,
                    key="struct_n_poses",
                    help="The copied placement plus this many minus one "
                         "perturbations of it. More poses give a better sense "
                         "of how much the score varies, at a minimisation "
                         "each.")
                st.caption(
                    "Refinement relaxes the two halves against each other, "
                    "which clears the overlaps the rigid superposition leaves "
                    "and makes an interaction energy meaningful. The search "
                    "stays **local**: it improves the copied pose, it does not "
                    "look for a different binding mode, and a favourable "
                    "energy is still not evidence that this TCR binds."
                )

            if st.button(
                    "Predict Structure",
                    disabled=(not backend_info.get("structure_available", False)
                              or not chains_ready)):
                st.session_state.pop("pdb_content", None)
                st.session_state.pop("structure_info", None)
                st.session_state.pop("structure_error", None)
                with st.spinner(
                        "Refining the pose — one energy minimisation per "
                        "pose, this takes a while..." if refine_pose else
                        "Predicting TCR structure with TCRBuilder2..."):
                    try:
                        resp = httpx.post(
                            f"{API_URL}/api/v1/predict/structure",
                            # Each refined pose is an energy minimisation of
                            # the whole complex, which on a CPU-only machine is
                            # minutes rather than seconds.
                            timeout=300 + (600 * n_poses if refine_pose else 0),
                            json={
                                "v_alpha": v_alpha, "j_alpha": j_alpha,
                                "cdr3_alpha": cdr3_alpha,
                                "v_beta": v_beta, "j_beta": j_beta,
                                "cdr3_beta": struct_cdr3_beta,
                                "include_pmhc": include_pmhc,
                                "peptide": struct_peptide,
                                "hla_allele": struct_hla,
                                "refine_pose": refine_pose,
                                "n_poses": n_poses})
                        if resp.status_code == 200:
                            d = resp.json()
                            st.session_state.pdb_content = d["pdb_content"]
                            st.session_state.structure_info = d
                        else:
                            st.session_state.structure_error = (
                                resp.json().get("detail", resp.text))
                    except Exception as e:
                        st.session_state.structure_error = str(e)

            if st.session_state.get("structure_error"):
                st.error(
                    f"Structure prediction failed: "
                    f"{st.session_state.structure_error}")
            elif "pdb_content" in st.session_state:
                info = st.session_state.get("structure_info", {})
                cx = info.get("complex")
                pmhc_error = info.get("pmhc_error")
                dock = info.get("docking")
                docking_error = info.get("docking_error")

                if pmhc_error:
                    st.warning(
                        f"⚠️ Showing the TCR alone — the peptide–MHC could not "
                        f"be added: {pmhc_error}")
                if docking_error:
                    st.warning(
                        f"⚠️ The pose was not refined, so what is shown is the "
                        f"copied placement and no interaction energy is "
                        f"available: {docking_error}")

                if cx:
                    st.markdown("### Predicted TCR on its peptide–MHC")
                    st.caption(
                        f"TCR α/β predicted with "
                        f"{info.get('method', 'TCRBuilder2')} from the entered "
                        f"sequences ({info.get('alpha_len', '?')} + "
                        f"{info.get('beta_len', '?')} aa). MHC and β2m are "
                        f"experimental coordinates from PDB "
                        f"**{cx['template_pdb_id']}** ({cx['template_allele']}), "
                        f"placed by superposing that complex's TCR onto this one "
                        f"({cx['superposition_rmsd']} Å over "
                        f"{cx['superposed_residues']} residues). "
                        f"{cx['n_atoms']} atoms total."
                        + (f" The pose below has since been refined against a "
                           f"force field; the MHC is unmoved, the TCR has "
                           f"relaxed {dock['tcr_displacement']} Å."
                           if dock else "")
                    )
                    view = structure_view_controls(
                        "cx", with_pmhc=True,
                        pdb_data=(dock["refined_pdb"] if dock
                                  else cx["pdb_content"]))
                    structure_legend(view["show_cdrs"], with_pmhc=True)
                    # The refined coordinates replace the copied ones in the
                    # viewer: showing the pose that was scored, rather than the
                    # one it started from, is the whole point of refining.
                    render_3d_complex(
                        dock["refined_pdb"] if dock else cx["pdb_content"],
                        **view)
                    if view["show_cdrs"]:
                        st.caption(
                            "CDR loops are taken from the IMGT numbering "
                            "TCRBuilder2 writes into the model — CDR1 27-38, "
                            "CDR2 56-65, CDR3 105-117. CDR1 and CDR2 are "
                            "germline and lie over the MHC helices; CDR3 is the "
                            "junctional loop that reaches the peptide. The MHC "
                            "and β2m come from the template and are not "
                            "IMGT-numbered, so they carry no loop colouring."
                        )

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Template TCR identity",
                              f"{cx['template_tcr_identity']}%")
                    m2.metric("Peptide",
                              "experimental"
                              if cx["peptide_source"] == "experimental"
                              else "backbone only")
                    m3.metric("Steric clashes", cx["steric_clashes"])

                    if cx["peptide_source"] != "experimental":
                        st.info(
                            f"No solved complex in this groove carries "
                            f"**{cx['requested_peptide']}**, so it was threaded "
                            f"onto the backbone of **{cx['template_peptide']}** "
                            f"from {cx['template_pdb_id']}. Side chains are "
                            f"omitted rather than guessed — the peptide is drawn "
                            f"as a backbone trace with correct residue identities."
                        )
                    if cx["template_tcr_identity"] < 70:
                        st.warning(
                            f"The template's TCR is only "
                            f"{cx['template_tcr_identity']}% identical to this "
                            f"one. TCRs of this distance dock at visibly "
                            f"different angles, so treat the pose as an "
                            f"illustration of the canonical binding mode rather "
                            f"than this receptor's actual geometry."
                        )
                    if cx["steric_clashes"] > 0 and not dock:
                        st.caption(
                            f"⚠️ {cx['steric_clashes']} atom pairs sit closer "
                            f"than 2 Å across the interface. The two halves are "
                            f"placed rigidly and not energy-minimised together, "
                            f"so contact details are approximate. Refining the "
                            f"pose is what removes these."
                        )

                    if dock:
                        render_pose_refinement(cx, dock)

                    render_interface_comparison(cx, dock)

                    d1, d2 = st.columns(2) if dock else (st, None)
                    d1.download_button(
                        "Download complex (PDB)",
                        data=cx["pdb_content"],
                        file_name=f"{struct_cdr3_beta}_{cx['requested_peptide']}"
                                  f"_complex.pdb",
                        mime="chemical/x-pdb",
                        help="The copied placement, before refinement."
                             if dock else None)
                    if dock:
                        d2.download_button(
                            "Download refined complex (PDB)",
                            data=dock["refined_pdb"],
                            file_name=f"{struct_cdr3_beta}_"
                                      f"{cx['requested_peptide']}_refined.pdb",
                            mime="chemical/x-pdb",
                            help="The pose that was scored: TCR and peptide "
                                 "relaxed, MHC unchanged.")
                else:
                    st.markdown("### Predicted TCR Structure")
                    st.caption(
                        f"Modelled with {info.get('method', 'TCRBuilder2')} from "
                        f"the entered α/β sequences ({info.get('alpha_len', '?')} "
                        f"+ {info.get('beta_len', '?')} aa, "
                        f"{info.get('n_atoms', '?')} atoms). This is the variable "
                        f"region of **this TCR**; peptide and HLA are not "
                        f"modelled."
                    )
                    view = structure_view_controls("tcr", with_pmhc=False)
                    structure_legend(view["show_cdrs"], with_pmhc=False)
                    render_3d_complex(st.session_state.pdb_content, **view)

                # The sequence download sits next to the coordinates because
                # it is the same model: both chains of the receptor that was
                # folded, not just the CDR3 that was typed in.
                tcr_fasta_text = tcr_fasta_from_structure(
                    info, st.session_state.pdb_content,
                    name=struct_cdr3_beta or "TCR")
                s1, s2 = st.columns(2)
                s1.download_button(
                    "Download predicted TCR only (PDB)",
                    data=st.session_state.pdb_content,
                    file_name=f"{struct_cdr3_beta}_predicted.pdb",
                    mime="chemical/x-pdb")
                if tcr_fasta_text:
                    s2.download_button(
                        "Download TCR sequence (FASTA)",
                        data=tcr_fasta_text,
                        file_name=f"{struct_cdr3_beta}_tcr.fasta",
                        mime="text/plain",
                        help="Both chains of the modelled receptor — the "
                             "full-length TRA and TRB variable domains, not "
                             "just the CDR3s.")
                else:
                    s2.caption(
                        "No sequence download: this model carries no readable "
                        "α/β chains.")
    else:
        st.info("Train the model in the 'Training' tab to enable affinity "
                "prediction and 3D structure testing.")

with tab6:
    st.header("🧷 Peptide–MHC Presentation")
    st.markdown(
        "Does the allele put this peptide on the cell surface at all? Every "
        "other score in this app is about a **TCR recognising a pMHC**. This "
        "one is about whether that pMHC exists to be recognised — a receptor "
        "ranked against a peptide the allele cannot display is being ranked "
        "against a target that is not there."
    )

    status = presentation_status(API_URL)
    if not status["available"]:
        st.warning(
            f"Presentation prediction is unavailable. {status['message']}")
    else:
        st.caption(
            "MHCflurry 2.0. **Affinity** in nM is the number usually quoted "
            "and the weakest guide to what is displayed; **percentile rank** "
            "is comparable between alleles, and the strong (≤0.5%) and weak "
            "(≤2%) calls are made on it; **presentation score** combines "
            "binding with antigen processing and is the best single estimate "
            "of what reaches the surface."
        )

        mode = st.radio(
            "What to score",
            ["Type peptides", "The peptide–HLA pairs in the training library"],
            horizontal=True,
        )

        peptides, alleles = [], []
        if mode == "Type peptides":
            c1, c2 = st.columns([2, 1])
            text = c1.text_area(
                "Peptides, one per line",
                value="ELAGIGILTV\nEAAGIGILTV\nGVYDGREHTV\nSLLMWITQV\n"
                      "SLLMWITQC\nNLVPMVATV",
                height=170,
            )
            allele = c2.text_input("HLA allele", value="HLA-A*02:01")
            c2.caption(
                "Class I only. An allele the predictor does not carry is "
                "refused rather than swapped for a common one."
            )
            peptides = [p.strip().upper() for p in text.split("\n") if p.strip()]
            alleles = [allele] * len(peptides)
        else:
            if lib is None or "peptide" not in getattr(lib, "columns", []):
                st.info(
                    "Load a real library with `peptide` and `mhc_allele` "
                    "columns to score its pairs.")
            else:
                pairs = (lib[["peptide", "mhc_allele"]].dropna()
                         .drop_duplicates())
                st.caption(
                    f"{len(pairs):,} distinct peptide–HLA pairs in "
                    f"{data_sources.library_origin}.")
                limit = st.number_input(
                    "Score at most", min_value=10, max_value=2000, value=200,
                    step=50,
                    help=("Distinct pairs, most frequent first. Scoring is a "
                          "neural network call per allele, so a whole library "
                          "takes a while."))
                order = (lib.groupby(["peptide", "mhc_allele"]).size()
                         .sort_values(ascending=False).reset_index())
                pairs = order.head(int(limit))
                peptides = pairs["peptide"].astype(str).tolist()
                alleles = pairs["mhc_allele"].astype(str).tolist()

        if peptides and st.button("Predict presentation", type="primary"):
            with st.spinner(f"Scoring {len(peptides)} pair(s)…"):
                frame, summary, error = predict_presentation(
                    API_URL, tuple(peptides), tuple(alleles))

            if error:
                st.error(f"Prediction failed: {error}")
            else:
                st.session_state["presentation_frame"] = frame
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Strong binders", summary["strong"])
                m2.metric("Weak", summary["weak"])
                m3.metric("Non-binders", summary["non_binder"])
                m4.metric("Could not score", summary["n_unscorable"])

                if summary["n_unscorable"]:
                    st.caption(
                        "Unscorable pairs keep their row and carry a reason in "
                        "the `problem` column — they are never silently "
                        "dropped, so the row count still matches what you "
                        "asked for.")

                shown = frame.copy()
                for column in ("affinity_nm", "affinity_percentile",
                               "processing_score", "presentation_score",
                               "presentation_percentile"):
                    shown[column] = pd.to_numeric(shown[column],
                                                  errors="coerce").round(3)
                st.dataframe(shown, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download CSV", data=frame.to_csv(index=False),
                    file_name="pmhc_presentation.csv", mime="text/csv")

                scored = frame[frame["problem"].isna()]
                if len(scored) > 1:
                    fig = px.scatter(
                        scored, x="affinity_percentile", y="presentation_score",
                        color="binder_class", hover_name="peptide",
                        log_x=True,
                        labels={"affinity_percentile": "affinity percentile "
                                                       "rank (log, lower is "
                                                       "better)",
                                "presentation_score": "presentation score"},
                        color_discrete_map={"strong": "#2E7D32",
                                            "weak": "#F9A825",
                                            "non-binder": "#C62828"})
                    fig.update_layout(height=380)
                    st.plotly_chart(fig, use_container_width=True)

        with st.expander("What this does and does not tell you"):
            st.markdown(
                r"""
This predicts **presentation**, and presentation is necessary but not
sufficient. A strongly presented peptide may still have no TCR in the
repertoire that recognises it, and the affinity model on the other tab is what
speaks to that. The two failures look completely different and only one of them
is fixable by picking a better receptor.

**Why the presentation score is not a feature of the affinity model.** It is
constant for a given peptide–HLA pair, so within one peptide it separates
nothing, and across peptides it can only tell the model *which peptide it is
looking at*. That is precisely the shortcut `peptide_shortcut_auc` exists to
detect — a model that scores well by recognising the epitope rather than the
receptor. Adding it as a feature would inflate every metric on the Training tab
while making the model worse at its actual job, so it is used as a **gate and a
data-quality check**, never as an input.

**Anchor-modified epitopes are the clearest demonstration.** MART-1's
`ELAGIGILTV` is the A27L analogue of the natural `EAAGIGILTV`, engineered to sit
better in the A\*02:01 groove, and it scores ~45x stronger here. NY-ESO-1's
`SLLMWITQV` is the 9V analogue of the native `SLLMWITQC` and scores ~27x
stronger. Both are known results reproduced from sequence alone, which is the
reason to trust the numbers on a peptide whose answer you do not already know.
                """
            )

with tab5:
    st.header("📖 Project Documentation & Methodology")
    
    with st.expander("🔬 Scientific Context & Decoupled Architecture", expanded=True):
        st.markdown("""
        ### Machine Learning-Decoupled TCR Specificity discovery
        This tool uses a client-server architecture to isolate computationally heavy biological sequence processing from the lightweight interactive client.
        
        #### **1. ESM-2 Embeddings (Hugging Face)**
        Instead of traditional string alignments or static BLOSUM62 matrices, we leverage **ESM-2 (Evolutionary Scale Model)** protein embeddings.
        - **Model**: `facebook/esm2_t6_8M_UR50D` (8 million parameters).
        - **Process**: Raw amino acid sequences (CDR3 loops) are transformed into 320-dimensional dense vectors representing the evolutionary and physical context of each residue.
        - **Pooling**: We apply mean pooling over the sequence tokens to extract a single fixed-length descriptor vector.
        
        #### **2. Decoupled REST API (FastAPI)**
        All training, scoring, and structural assembly tasks are computed on the FastAPI backend, ensuring scale-ready clinical workloads.
        """)
        
    with st.expander("🗄️ Choosing the data sources"):
        st.markdown("""
        ### **Two independent choices**
        The sidebar picks the **training library** and the **repertoires**
        separately, because they answer different questions and only one of
        them can come from a public database.

        **Training library** — synthetic, or real. Choosing *Real database*
        offers the **local database** (the default, built by
        `python -m src.data_loader`) or an **uploaded CSV**, whose file picker
        appears only when you ask for it. A custom library needs `cdr3` and
        `epitope` columns, plus `peptide` and `mhc_allele` for the affinity
        model. The local database holds ~95,000 CDR3β–peptide pairs across 396
        antigens, 166 of which have a single sequence, so the antigen picker
        shows counts, defaults to the ten best-populated, and warns below 50
        sequences.

        **Patient / healthy repertoires** — what candidate ranking actually
        runs on, and the one input with no generated alternative. A real
        library cannot supply these: VDJdb and McPAS record a CDR3 with an
        antigen label, not clone counts or per-donor repertoires. Upload both
        as CSVs with `cdr3` and `count`, or ranking stays off.

        ### **Why there is no stand-in**
        There used to be two — random strings, and OLGA sequences with
        power-law counts — and both were removed, because a manufactured
        repertoire does not make the ranking approximate, it makes it
        circular. Each one spiked known library clones into the patient set
        and withheld them from the healthy set, so the clones at the top of
        the candidate table were the clones the app had put there.

        The arithmetic was worse than "planted". Two independent draws share
        almost no CDR3s, so essentially every clone hit the healthy-frequency
        floor, the denominator became a constant, and the expansion index
        reduced to the patient count column rescaled by `hel_total/pat_total`.
        Nothing was being compared. Expansion is a measurement, and it now
        comes only from sequenced donor data.

        Nothing is substituted quietly either: supplying one file and not the
        other leaves both empty and disables ranking rather than pairing your
        data with an invented control.
        """)

    with st.expander("🧫 Public sources, and where a repertoire can come from"):
        st.markdown("""
        ### **The five public sources**
        Choosing *Public databases* in the sidebar re-merges the selected
        datasets from their own files, so a dataset you have just downloaded
        takes effect without rebuilding the local database.

        | Source | Fetched | Why |
        | --- | --- | --- |
        | **VDJdb** | automatically | the only one with a stable machine-readable release |
        | **McPAS-TCR** | by hand | behind a Shiny app |
        | **10x Genomics dextramer** | by hand | licence click-through; the main source of *paired* α/β |
        | **IEDB receptor export** | by hand | export has to be configured in their UI |
        | **Custom AIRR / lab dataset** | by hand | yours |

        A source that cannot be fetched **reports where to get it and what the
        file must contain** — the *Where these come from* panel in the sidebar —
        rather than being silently skipped and leaving a library smaller than
        expected for no visible reason. Selecting one that is not on disk warns
        and reports it as skipped.

        Adding a source is a declaration, not a parser: each names the columns
        it carries under the library's own names, and a file whose format has
        drifted **fails loudly with the headers it actually has**. Guessing
        would put α chains in the β column, and nothing downstream would notice.

        ### **Where a repertoire can come from: uploads, and nothing else**
        VDJdb and McPAS record a CDR3 with an antigen label — no clone counts,
        no per-donor repertoires — so candidate ranking cannot run on them, and
        it cannot run on anything the app makes up either. Bulk TCRseq gives
        you `cdr3` and `count`; single-cell data with a `cdr3_alpha` column
        additionally gives observed α chains, which is what lets a ranked clone
        be folded or ordered as a whole receptor.

        ### **OLGA is still here — as non-binders, not as a patient**
        The V(D)J recombination model kept the one job it can do honestly.
        OLGA samples V/D/J choice with observed usage, exonuclease trimming at
        both junctions and random insertion, from a model fitted to sequenced
        human repertoires and shipped pretrained. The sequences carry real
        germline V and J ends and realistic junctions, which is exactly what a
        background of non-binders needs — random strings are separable from
        real CDR3s on sight, and a model trained against those learns which
        strings were generated rather than anything about binding.

        What it lost was the clone counts. OLGA models recombination, not
        clonal abundance, so those counts were a power-law draw with no donor
        behind them — and they are the half that candidate ranking actually
        reads. Sequences yes, abundances no.

        Two things it still does **not** model, both of which matter for the
        background:

        - **Thymic selection.** These are sequences the recombination machinery
          produces, not the subset that survived selection into a peripheral
          repertoire. For a background of non-binders that gap is small and in
          the safe direction. It is not donor data.
        - **Chain pairing.** A simulated α and a simulated β are drawn
          independently (the α locus has no D segment, so it uses OLGA's `VJ`
          model). Each chain is plausible; the pair is not a cell. That is
          exactly the artifact `tcr_only_auc` exists to catch on the paired
          model, and the warning names it when it fires.
        """)

    with st.expander("⚙️ Model parameters (sidebar)"):
        st.markdown("""
        Four settings in the sidebar, applied when you press *Start Training*.
        Changing one has no effect until you retrain.

        | Setting | Specificity model | Affinity model |
        | --- | --- | --- |
        | RF Estimators | yes | yes |
        | Test Split Size | yes | yes |
        | Featurization Method | yes | yes |
        | Train/test grouping | yes | no — always exact CDR3 |

        ---

        ### **RF Estimators** — 50 to 500, default 100

        The number of decision trees in each random forest. Every tree is fitted
        on a bootstrap sample of the rows and a random subset of features at each
        split; a prediction is the average of their votes.

        More trees make the probabilities **more stable**, not more accurate:
        the forest converges as trees are added, and past a few hundred the
        curve is flat. Unlike boosting, adding trees does not overfit — the
        cost is linear in time and memory, so this is a compute dial, not a
        capacity dial. Raise it if repeated runs give visibly different
        probabilities for the same sequence; leave it at 100 otherwise.

        Both forests use `random_state=42`, so a rerun on unchanged data
        reproduces exactly. The specificity forest additionally uses
        `class_weight="balanced_subsample"`, which reweights each bootstrap
        sample so that rare antigens are not drowned out by common ones — the
        affinity forest does not need it, because its two classes are balanced
        by construction. The leakage probe that computes `tcr_only_auc` is
        fixed at 50 trees regardless of this setting: it is a diagnostic, not a
        model you use.

        ### **Test Split Size** — 0.1 to 0.4, default 0.2

        The fraction of *groups* (not rows) held out to measure the model.

        **This changes the numbers you read, not the model you use.** Both
        models record their held-out score and are then refitted on 100% of the
        data before being served, so predictions always come from a model that
        has seen everything. A larger test split therefore buys a more reliable
        estimate at the cost of a noisier one — the estimate is made on a
        smaller training set than the model you actually get, which makes it
        mildly pessimistic.

        Below the floor for evaluation — fewer than 5 groups or 20 rows — the
        split is skipped entirely, the model is fitted on everything, and the
        metrics read *skipped* rather than showing an invented score.

        ### **Featurization Method** — how a sequence becomes numbers

        Each residue is encoded to a vector and the residues are concatenated,
        so position *is* preserved (except for ESM-2). Every block is a fixed
        width — 20 residues for a CDR3, 15 for a peptide, 34 for the HLA groove
        pseudo-sequence, 12 and 10 for CDR1 and CDR2 — and residues outside the
        standard 20 leave a row of zeros.

        **The padding is split across the middle, not added on the right.** Both
        ends of a CDR3 are germline (the V-side `CAS…` cysteine, the J-side F)
        and the length varies in the hypervariable middle. Right-padding puts
        those anchors in a different row for every length, so one column would
        hold the V stem of a 20-mer and mid-loop of a 12-mer, and the forests
        downstream split one column at a time. Splitting the pad pins both
        anchors to fixed rows. Over-length sequences lose residues from the
        **middle** for the same reason — the library admits CDR3s up to 25
        residues while the block holds 20, and truncating the tail would drop
        the J anchor.

        Measured on the local library the effect is small, because 81% of CDR3s
        are 13–16 residues and 82% of peptides are 9-mers, so right-padding was
        never displacing the anchors far: the affinity model gains ROC-AUC
        0.863 → 0.866 and the specificity classifier moves within seed noise.
        It is corrected because it is wrong, not because it was costly.

        | Method | Per residue | CDR3 vector | Affinity vector |
        | --- | --- | --- | --- |
        | `blosum62` | 20 substitution scores | 400 | 1,380 |
        | `one-hot` | 20 indicator bits | 400 | 1,380 |
        | `physicochemical` | 5 properties | 100 | 345 |
        | `esm2` | 320-dim embedding, mean-pooled | 320 | 960 |

        **`blosum62`** (default) encodes each residue as its row of the BLOSUM62
        substitution matrix, so chemically interchangeable residues get similar
        vectors and the model can generalise across conservative substitutions —
        the property that matters most for CDR3s, where a single swap often
        preserves binding. Good default.

        **`one-hot`** encodes identity alone. Every pair of residues is equally
        dissimilar, so nothing transfers between them; it needs more data to
        learn what BLOSUM62 is told up front. Useful as a baseline: if it
        matches `blosum62`, the model is memorising positions rather than
        chemistry.

        **`physicochemical`** compresses each residue to hydrophobicity,
        isoelectric point, molecular weight, charge and polarity. Four times
        smaller and fastest to fit, but residues with similar properties become
        indistinguishable.

        **`esm2`** runs `facebook/esm2_t6_8M_UR50D` (8M parameters) and
        mean-pools the token embeddings into 320 dimensions. It brings
        evolutionary context no substitution matrix has, but **pooling leaves
        the vector dominated by composition rather than order**. Measured on
        this featuriser: shuffling all eleven residues of `CASSLGETQYF` moves
        the embedding *less* than changing its final residue does (cosine
        similarity 0.9965 against 0.9952). The transformer does see order — a
        permutation is not identical — but after averaging, what survives is
        mostly which residues are present. For a loop whose contact residues are
        position-specific, that is a real loss, and it is why the 400-dimensional
        `blosum62` encoding, which keeps every residue at its own index, is the
        default. ESM-2 also downloads the model on first use and is by far the
        slowest of the four. Worth trying, not obviously better here.

        ### **Train/test grouping** — what may not be split apart

        Public TCR databases are full of near-identical CDR3s: the same clone
        sequenced repeatedly, and genuinely convergent receptors from different
        donors. Split those at random and near-copies land on both sides, so the
        held-out score measures memorisation. Both options keep related
        sequences together on one side of the split.

        **`cdr3`** groups identical sequences. Removes exact-duplicate leakage,
        which is the dominant effect, and always works.

        **`similarity`** additionally merges sequences within one edit
        (substitution, insertion or deletion), transitively — so A–B–C chain
        into one group even when A and C differ by two. Stricter and more
        honest, but single-linkage chaining can swallow a repertoire whole: for
        the local library's NY-ESO-1 entries it produces one component covering
        67% of the distinct sequences. When the largest component exceeds half
        the data the split would be unusable, so it falls back to `cdr3` and
        says so in the *Grouping note* under the metrics.

        Expect `similarity` to give lower scores than `cdr3`. That is the point:
        the gap between them is how much of the original number was
        near-duplicate leakage.

        **This setting reaches the specificity model only.** The affinity model
        always groups by exact CDR3, so switching to `similarity` will not
        change its reported AUC.
        """)

    with st.expander("🧷 Peptide–MHC presentation — the question that comes first"):
        st.markdown(r"""
        Every other model here scores a **TCR against a pMHC**: recognition. The
        *pMHC Presentation* tab scores the **peptide against the MHC**:
        presentation. A confident affinity score for a pMHC the allele does not
        display is a number about a complex that never forms — the receptor is
        being ranked against a target that is not on the cell.

        Predictions come from **MHCflurry 2.0**, class I only.

        ### **Three numbers, not interchangeable**

        | | What it is | How to read it |
        | --- | --- | --- |
        | **Affinity (nM)** | predicted binding constant | the number everyone quotes and the weakest guide to what is displayed |
        | **Percentile rank** | rank against random peptides *on that allele* | comparable between alleles where nM is not — 100 nM is good on one groove, mediocre on another. The strong (≤0.5%) and weak (≤2%) calls are made on this |
        | **Presentation score** | binding combined with antigen processing | the best single estimate of what reaches the surface — the headline number |

        ### **Why trust it on a peptide whose answer you do not know**
        Because it reproduces the known answers on this project's own targets,
        from sequence alone:

        | Peptide | nM | Presentation | |
        | --- | --- | --- | --- |
        | `ELAGIGILTV` | 83.6 | 0.913 | MART-1 A27L — **45× stronger** than its natural parent |
        | `EAAGIGILTV` | 3,740.2 | 0.388 | the natural decamer |
        | `SLLMWITQV` | 12.3 | 0.990 | NY-ESO-1 9V — **27× stronger** than native |
        | `SLLMWITQC` | 332.1 | 0.216 | the native 9C |
        | `GVYDGREHTV` | 51.1 | 0.964 | MAGE-A4, afami-cel's target |
        | `NLVPMVATV` | 16.6 | 0.970 | CMV pp65, positive control |
        | `KKKKKKKKK` | 30,012.6 | 0.004 | negative control |

        Both analogues were engineered to sit better in the `A*02:01` groove,
        and both come out that way here — a check the predictor could have
        failed.

        ### **A gate and a data-quality check, never a feature**
        The Training tab offers a **presentation audit** of the selected
        antigens' peptide–HLA pairs: a row asserting that a TCR binds peptide X
        on allele Y, where Y is not predicted to present X, is more likely a
        mis-annotation than a discovery. It is offered as an audit rather than
        run automatically because it is a neural-network call per allele, and a
        judgement about the data rather than a step in training.

        The score is deliberately **not** fed to the affinity model. It is
        constant for a given peptide–HLA pair, so within one peptide it
        separates nothing and across peptides it can only tell the model which
        epitope it is looking at — precisely the shortcut
        `peptide_shortcut_auc` exists to detect. Adding it would raise every
        headline number while making the model worse at its actual job.

        ### **Unusable pairs are named, not coerced**
        A class II allele is not swapped for a class I one, an unsupported
        allele is not replaced by a common one, and an over-length peptide is
        not trimmed. Each row keeps its place with a `problem` column saying
        why it could not be scored, so the row count still matches what you
        asked for.

        **Optional dependency.** MHCflurry pulls in TensorFlow (~600 MB) and
        ~330 MB of weights. Without it the tab reports unavailability and
        nothing else changes.
        """)

    with st.expander("🔗 pMHC Tripartite Affinity Prediction"):
        st.markdown("""
        ### **Tripartite Featurization Strategy**
        T-cell activation depends on the compatibility between:
        1. **TCR CDR3 sequence** (20 residues representation)
        2. **Cancer Epitope / Peptide sequence** (15 residues representation)
        3. **HLA MHC Allele** (a 34-residue pocket pseudo-sequence derived from
           the IPD-IMGT/HLA alignments)

        The model concatenates these feature vectors and predicts a binding
        probability. This is a sequence-based score, not a physical docking
        energy.
        """)

    with st.expander("🧬 Both chains — the paired α/β model and receptor retrieval"):
        st.markdown(r"""
        A receptor is two chains. CDR3α forms roughly half the peptide-binding
        surface, and it is what a construct and a structure both need — but
        bulk TCR-seq reads one chain per cell, so most clones have only a β.
        Both facts are load-bearing, which is why there are two affinity models
        rather than one.

        ### **Two models, trained side by side**

        | | β-only | paired α/β |
        | --- | --- | --- |
        | Feature vector | `[CDR3β \| peptide \| HLA]` | `[CDR3β \| CDR3α \| peptide \| HLA]` |
        | Trained on | every row of the selected antigens | only rows carrying an α chain |
        | Can score | any clone | clones whose α is known |

        Entering an α chain on the Affinity tab routes the score to the paired
        model; leaving it blank uses the β-only one, and the result says which
        answered. On a two-antigen slice of VDJdb (MLANA, BZLF1) the β-only
        model trains on ~2,000 rows for ROC-AUC ≈ 0.81 and the paired model on
        ~700 for ≈ 0.82. That is **not** a like-for-like comparison — the two
        are scored on different rows — which is why the Training tab reports
        them separately instead of averaging them or picking a winner.

        The paired model inherits every diagnostic the β-only model has, and
        `tcr_only_auc` does extra work for it: a simulated background pairs its
        α and β independently, so a model can separate binders from non-binders
        on pairing statistics alone. A background of sequenced paired clones
        removes it.

        ### **The α chain is retrieved, never generated**
        Measured on the local library:

        | | |
        | --- | --- |
        | Paired βs mapping to exactly one α | 99.1% |
        | β-only clones with an exact β match in the paired subset | 1.7% |
        | β pairs within one edit that share an α | **0.04%** (7 of 18,280) |

        The first row says an observed pairing is unambiguous. The third says a
        *similar* β tells you nothing about the α — so a nearest-neighbour α is
        not a weak prediction, it is noise wearing the costume of one, and no
        code path here produces it. That leaves two honest sources: the
        single-cell record for that exact β (candidate ranking uses it, marking
        each clone `observed` or `unknown` in `alpha_source`), and retrieval of
        receptors that already carry both chains.

        Where the α is unknown the fields stay **empty** and structure
        prediction and DNA assembly are disabled with an explanation. That
        fallback used to exist: every structure was folded against a fixed
        `CAVMDSNYQLIW`, so the model on screen was a receptor nobody had
        sequenced, presented as the entered one. Ambiguous V/J calls are
        treated the same way — unknown, not a coin flip, because stitchr will
        splice whichever germline it is handed into a sequence meant for
        synthesis.

        In the local library ~30,100 rows are `paired` and ~65,100 `beta-only`.
        A β-only clone is not a data-quality failure; it is what most
        sequencing produces. It can still be ranked and scored — those steps
        use β alone — but it cannot be folded or ordered until its α is known.

        ### **Receptors predicted for this pMHC**
        Rather than starting from a β and asking for its α, that section starts
        from the **pMHC** and scores whole receptors from the library against
        it, returning CDR3β, CDR3α and the V/J genes of both chains — enough to
        fold or order the clone.

        Receptors the library already records against the requested peptide are
        marked **known binders**. They were in the training set, so their rank
        is a check that the scoring works, not a prediction, and the table says
        so rather than letting memorised rows read as discoveries.

        This is **retrieval and ranking, not design**: it cannot propose a TCR
        nobody has sequenced.
        """)

    with st.expander("🔁 CDR1 and CDR2 — the other four loops"):
        st.markdown("""
        CDR3 is one loop of six. CDR1 and CDR2 lie over the MHC helices and
        contribute real specificity, and unlike CDR3 they are **germline-
        encoded**: they follow from the V gene, which the local library records
        for 99.5% of its β chains and 98% of its paired receptors. Passing
        `use_loops=True` appends them, so each chain block becomes
        `[CDR3 | CDR1 | CDR2]`.

        Measured on a two-antigen slice (MLANA, BZLF1):

        | Model | ROC-AUC without loops | with loops |
        | --- | --- | --- |
        | β-only | 0.742 | **0.788** |
        | paired α/β | 0.836 | **0.933** |

        The paired figure is **not** like-for-like — rows with no `v_alpha` are
        dropped, so it is scored on 10% fewer rows. The β-only comparison loses
        15 rows of 3,165 and is close to one.

        ### **Why the loops carry a provenance flag**
        An engineered receptor's CDR1/CDR2 are not its germline's. DMF5 and its
        two affinity-matured variants all carry `TRAV12-2*01`, yet the
        maturation sits in those very loops:

        | | CDR1α | CDR2α | V gene |
        | --- | --- | --- | --- |
        | 3QDJ DMF5 wild-type | **D**RGSQS | **IY**SNGD | `TRAV12-2*01` |
        | 6D78 DMF5 αD26Y/βL98W | **Y**RGSQS | IYSNGD | `TRAV12-2*01` |
        | 6DKP DMF5 αD26Y/αY50A/βL98W | YRGSQS | I**A**SNGD | `TRAV12-2*01` |

        Looked up by gene name, all three return `DRGSQS`/`IYSNGD`. Germline is
        the right answer for a database row whose only record is a gene call —
        nearly every row of a public database — and the wrong answer for
        exactly the engineered receptors a maturation campaign ranks. So
        observed loops win where a full V-domain sequence exists
        (`scripts/fetch_structures.py` reads them off crystal structures with
        ANARCI), germline fills in otherwise, and `loop_source_counts` in the
        metrics says how many rows got which. Nothing substitutes one for the
        other silently.

        An ambiguous V call (`TRBV12-3*01,TRBV12-4*01`) resolves to **nothing**
        rather than to one of its candidates, and a row whose loops cannot be
        established is dropped and counted — never given a default loop. A
        background repertoire has to carry V genes to train a loop model;
        OLGA's helper returns CDR3s only, and the error says so up front rather
        than failing later.

        **Status.** `use_loops` is available on the affinity model but is not
        yet wired into the API or the UI, so nothing in the app turns it on
        today. It also has no route to *observed* loops for a library row:
        those exist only in `data/benchmark_receptors.csv`, and the merged
        library carries V genes alone.
        """)

    with st.expander("🧬 Predicted TCR Structure (TCRBuilder2)"):
        st.markdown("""
        ### **Structure prediction, not a reference lookup**
        The 3D view on the Affinity tab is produced by **TCRBuilder2**
        (ImmuneBuilder), a deep-learning model that predicts the coordinates of
        the TCR variable domains directly from sequence, followed by an OpenMM
        energy-minimisation refinement step.

        - **Input**: the full α and β variable domains, built from the entered
          V/J genes and CDR3 loops via stitchr (`-m AA`). A CDR3 alone is not
          enough — the whole domain is required to fold.
        - **Output**: an all-atom model of *this* receptor (chains A = α, B = β).
        - **Scope**: TCRBuilder2 models the receptor only.

        This replaces the earlier behaviour, which always displayed one fixed
        experimental complex (PDB 3QDG) regardless of the TCR entered.

        ### **Adding the peptide–MHC**
        Ticking *Show the peptide–MHC as well* assembles the ternary view by
        borrowing geometry rather than computing it:

        1. A solved TCR–pMHC complex is chosen whose MHC groove is **identical**
           to the requested allele's 34-residue pseudo-sequence, and whose
           peptide is the same length. Among those, the one whose own TCR is
           closest in sequence to yours wins.
        2. That complex's TCR variable domains are superposed onto the predicted
           ones, and the same transform carries its MHC, β2m and peptide across.
        3. If the template's peptide is not the one you asked for, your peptide
           is threaded onto its backbone with **side chains omitted** rather
           than invented.

        **What this is not.** The pose is copied from the template, so the model
        always looks like a bound complex — it is not evidence of binding, and
        no docking or energy minimisation of the interface is performed. Held
        out against solved complexes, the borrowed pose reproduces the true
        peptide position to roughly 3–7 Å when the template's TCR is unrelated,
        and to ~1.5 Å when it is the same receptor. Treat it as a depiction of
        the canonical diagonal binding mode, accurate in arrangement rather
        than in atomic detail. The reported template identity and steric-clash
        count are there to show which case you are in.

        ### **Comparing the two chains against the peptide**
        *How each chain reads the peptide*, under the 3D view, measures the
        assembled complex: heavy-atom contacts within 4.5 Å, the peptide
        surface each chain buries, and which chain sits over which peptide
        position.

        **No interaction energy is reported.** The two halves of the complex
        are placed rigidly and never minimised against each other, so the
        interface keeps atom pairs closer than van der Waals contact. A force
        field evaluated on that geometry is dominated by those overlaps — it
        would swing by hundreds of kcal/mol on collisions that come from the
        placement, not from the receptor. Contact counts survive a clash; an
        energy does not. The affinity score above is the number trained on
        measured binders.

        Rebuilding the project's solved complexes on an unrelated template
        (`scripts/validate_interface_analysis.py`) recovers **which** chain
        leads 14/18 times by buried area and 16/18 by contact count, but the
        magnitudes are often less than half the true value. Read the ranking,
        not the size. Buried area and contact count disagree with each other on
        4 of those 18 complexes, so a dominant chain is named only when both
        measures agree.
        """)


    with st.expander("🧪 The DNA synthesis construct — beyond a correct frame"):
        st.markdown("""
        The assembler emits **Kozak + α + 2A + β + stop** from real IMGT
        germline V/J/C sequence, which translates. Three further things decide
        whether it also *works*, and each is a choice on the Results tab rather
        than an unstated default.

        ### **1. Constant regions — the consequential choice**
        A TCR transduced into a T cell meets that cell's own α and β, and the
        four chains pair every way. Two of those pairings are receptors nobody
        characterised, and every one of them is surface expression the intended
        clone did not get.

        | Preset | What it splices on | Cost |
        | --- | --- | --- |
        | `human` | germline TRAC / TRBC1-2 | mispairs — the default only because it always was |
        | `human_cys` | an extra cysteine in each constant domain | none obvious; the added disulfide is one the endogenous chains cannot join |
        | `murine` | mTRAC / mTRBC2 | a xenogeneic sequence, which can itself be immunogenic |
        | `murine_cys` | both | both |

        The cysteine position is anchored on a **motif, not an index**, and the
        reason is a measurement. The modification is quoted everywhere as
        "TRAC T48C / TRBC S57C". In the constant region stitchr actually emits,
        the β serine is at 57 as advertised — and the α threonine is at **47**,
        with a valine at 48. An index copied from a paper substitutes the wrong
        residue, and the result is a construct that looks correct, orders
        correctly, expresses, and has no extra disulfide. So the site is found
        by a unique flanking motif, the residue it lands on is checked before
        anything is written, and the test suite re-derives the constant region
        from whatever reference is installed and fails if either moves.

        ### **2. Codon usage does less than its name suggests**
        stitchr's `-cu` is exposed per chain, and it only sets how the **CDR3
        junction** is back-translated — the handful of codons that are not
        germline. V, J and constant segments are spliced in as germline
        nucleotide sequence whatever table is chosen. Measured on a real
        construct, switching tables moves overall GC by **0.001** and changes
        no GC window and no repeat. It is exposed because it controls the
        junction codons, not because it optimises anything.

        ### **3. Recoding is the thing that does**
        *Recode synonymously* rewrites codons to pull local GC back into band,
        break direct repeats, and remove the backbone's restriction sites. On
        the reference construct it clears every vendor objection by changing
        **6 of 607 codons**.

        The protein is re-translated and compared **afterwards** rather than
        assumed: a silent amino-acid substitution in a sequence headed for
        synthesis is the worst failure available here and would be invisible in
        a nucleotide diff. It is off by default because a recoded construct is
        no longer germline, and anyone comparing it against a reference or a
        sequencing read needs that to have been a decision. *Leave the first N
        codons untouched* keeps the leader and V domain germline.

        ### **QC answers two separate questions**
        `reading_frame_ok` — would it translate? Frame, internal stops, start
        codon. A failure here is reported as an error: do not order it.

        `manufacturable` — would a vendor make it, and does it survive a
        lentivirus? A frame-clean construct that fails this is a different
        finding, and usually fixable by recoding rather than by picking another
        clone:

        - **Windowed GC** (50 and 100 bp). A construct can sit at a comfortable
          53% overall and carry a 72 nt stretch at 76%. Assembly happens on
          oligos, so the local figure is what fails.
        - **Homopolymer runs**, which cause polymerase slippage during
          synthesis and again during sequencing verification. G/C runs get a
          tighter limit than A/T.
        - **G-quadruplexes**, checked as the motif that actually forms one —
          four G tracts separated by short loops — not as any run of four Gs.
          Every natural coding sequence contains `GGGG` somewhere, and a noisy
          QC block is worse than an absent one because it trains you to scroll
          past.
        - **Direct repeats**, a recombination substrate in the vector, the
          packaging line and the lentivirus, where reverse transcriptase
          template-switches between them and deletes what lies between. A
          bicistronic TCR is the shape most at risk: two chains of the same
          fold joined by a 2A.
        - **Restriction sites** are always *reported* and only count as
          failures once you name the enzymes your backbone uses — a 1.8 kb
          natural sequence contains several common sites and none of them
          matter until a vector is chosen. Asymmetric type IIS sites are
          searched on both strands.

        Nothing here rewrites the sequence on its own. A silent fix would
        change a construct after the point at which it was reviewed.

        ### **The leader is checked, not assumed**
        stitchr emits the V gene's signal peptide unless `-nl` is passed, and it
        is never passed — verified by translating the output rather than by
        trusting the flag. Without a signal peptide the chain is translated into
        the cytosol and never reaches the surface: the construct would express
        and present nothing, and no other check here would catch it. Assembly
        refuses rather than returning such a chain.
        """)

    with st.expander("🎨 Appearance and the 3D viewer controls"):
        st.markdown("""
        ### **Light and dark**
        The appearance follows the ⋮ menu, top right: *System*, *Light* or
        *Dark*. Streamlit themes its own widgets from `.streamlit/config.toml`;
        everything the project draws itself — the custom CSS, the 3Dmol canvas,
        the legend swatches — sits outside that mechanism and is repainted from
        a matching palette in `src/theme.py`. The light palette is not the dark
        one inverted: the accent is darkened until it carries text on white.

        ### **What the viewer is showing**
        Chain IDs carry the meaning throughout — **A/B** are the TCR α/β
        chains, **M/N/P** the MHC heavy chain, β2-microglobulin and peptide once
        the pMHC context is assembled.

        The loops are highlighted by **IMGT residue number** — CDR1 27–38,
        CDR2 56–65, CDR3 105–117 — which is safe to hardcode because
        TCRBuilder2 numbers its output with ANARCI/IMGT and complex assembly
        copies the chains through untouched. In that scheme the conserved C104
        and F/W118 that anchor CDR3 are framework, so the highlighted loop is
        one residue shorter at each end than the CDR3 string you typed.

        Style, surface target and zoom target are independent controls; *TCR–
        peptide interface* zooms to the contact region rather than the whole
        complex. Turning loop colouring off leaves the two chains in plain
        contrasting colours.
        """)

    with st.expander("📊 How much data a target needs — what the model can and cannot do"):
        st.markdown("""
        ### **Three tiers, three very different requirements**

        "Can I run this on my target?" has no single answer, because the
        modules make different claims and so need different amounts of data.

        | Tier | What runs | Needs |
        | --- | --- | --- |
        | **Per-receptor** | structure prediction, docking, interface analysis, codon recoding, construct QC, chain pairing, germline assignment | **1 sequence** |
        | **Retrieval** | nearest-neighbour lookup, motif inspection, "show me known binders like this" | **~10–30 per target** |
        | **Trained models** | specificity classifier, affinity predictor | **see below** |

        Nothing in the first two tiers is trained, so they make no statistical
        claim and a handful of sequences is genuinely informative. Everything
        below concerns the third tier only.

        ---

        ### **The hard gates in the code**

        Training refuses, or declines to evaluate, in three cases:

        - **fewer than 2 antigen classes** — reported as `single_class`. A
          specificity model tells antigens apart, so with one antigen it
          returns probability 1.0 for every sequence handed to it.
        - **fewer than 20 rows or fewer than 5 similarity groups** — the
          held-out split is skipped and the metrics come back `None`
          (`classifier.py`, `affinity_predictor.py`).
        - **dominant family fraction above 0.5** — more than half the binders
          sit within one substitution of each other. That is a mutational scan
          of a single receptor, not a repertoire, and any set of non-binders is
          separable from it.

        ### **Passing those gates does not make a metric trustworthy**

        Measured on this library with this classifier: two genuinely diverse
        epitopes (pp65 `NLVPMVATV` vs influenza M `GILGFVFTL`), 8 random seeds
        per row, similarity grouping on.

        | n/class | test set | accuracy | spread across seeds |
        | --- | --- | --- | --- |
        | 10 | 4 | 0.562 ± 0.207 | **0.50** |
        | 25 | 10 | 0.625 ± 0.171 | **0.50** |
        | 50 | 20 | 0.627 ± 0.077 | 0.21 |
        | 100 | 40 | 0.606 ± 0.057 | 0.17 |
        | 500 | 198 | 0.644 ± 0.038 | 0.13 |
        | 2000 | 807 | 0.674 ± 0.035 | 0.11 |

        **Read the spread column, not the accuracy column.** Below ~50/class
        the result swings by 0.5 accuracy depending on the random seed — the
        number you would screenshot is noise. Convergence to ±0.04 needs ~500
        per class.

        So the practical requirement per target:

        - **~50/class** — minimum for a number that is not a seed lottery,
          still ±0.08
        - **~200–500/class** — a defensible held-out estimate
        - **≥500/class** — stable enough to publish

        Note also that the converged accuracy is ~0.65, not ~0.95. A high score
        on a small slice is not a better model; it is a less constrained one.

        ### **Why a high score can mean the opposite of what it looks like**

        The same experiment run on NY-ESO-1 `SLLMWITQV` returns **0.95 accuracy
        at n=10** — and it is meaningless. That epitope's binders are 67% one
        mutational family, so the classes separate on population rather than on
        binding. This is exactly what `positive_family_fraction` and
        `peptide_shortcut_auc` exist to catch: **when those warnings disagree
        with the headline AUC, the warnings are right.**

        ### **Worked example — KRAS**

        VDJdb carries 49 KRAS rows: 26 CDR3β, 23 CDR3α, **28 paired clonotypes
        across 11 epitopes**, so roughly 2.5 clonotypes per epitope. Family
        fraction is 0.08, which is genuinely diverse — but the slice clears the
        20-row gate only barely, landing in the top rows of the table above
        where the spread is ±0.2. Per-epitope modelling is impossible outright:
        the largest single KRAS epitope has 4 CDR3βs. KRAS is a sound target for
        the per-receptor and retrieval tiers, and not a trainable one.

        For scale across the whole database: of **519 distinct antigens**, only
        **98** clear the 20-row/5-group gate, **95** of those also pass the
        family check, and perhaps 15–20 reach the 500/class range — pp65, IE1,
        influenza M, INS, Gag, Spike among them. The long tail is retrieval and
        structure territory, which is most of what a target list contains.
        """)

    with st.expander("📈 What the candidate ranking measures"):
        st.markdown("""
        Three numbers per clone, and they answer different questions.

        **`expansion_index`** — patient frequency ÷ healthy frequency, with the
        healthy frequency floored at one read so a clone absent from the
        baseline gets a large but finite ratio. This is an **effect size**. On
        its own it cannot tell a clone seen 2,000 times from one seen twice:
        both divide by the same floor and both come out large.

        **`expansion_q`** — a one-sided Fisher exact test of this clone's reads
        against the rest of its own repertoire, in both donors, corrected across
        every tested clone with Benjamini-Hochberg. This is **whether the effect
        survives the depth it was measured at**. In a repertoire of 10⁵ clones a
        handful will look expanded by sampling alone, and this is what separates
        them. Clones below the read minimum are reported with `expansion_q`
        empty and `expansion_tested = False`: a singleton cannot reach
        significance at any depth, so testing it only costs the other clones FDR
        power.

        A shallow baseline is the usual reason nothing is significant. Absence
        from a 20,000-read healthy sample is weak evidence; absence from a
        2,000,000-read one is strong. The index does not change with depth and
        the q-value does, which is the whole point of reporting both.

        **`specificity_score`** — the model's probability for the best-scoring
        antigen. Whether that is a probability of *binding* depends on the
        rejection class:

        | | What the score means |
        | --- | --- |
        | **Open set** (background supplied) | Probability mass can leave the antigens, so a non-binder can score low on all of them. `p_background` is the mass withheld. |
        | **Closed set** (no background) | The antigen probabilities add up to 1, so the score is *which of these antigens, assuming one of them*. Every clone gets a confident answer, including one that binds nothing. |

        The Training tab says which model you have, and the rejection class
        withholds the patient's own clones — a sequence trained as background
        would otherwise be rejected from memory rather than by inference.

        **`effectiveness_score`** — the geometric mean of two percentile ranks
        within this run: expansion evidence, and specificity. It is an
        **ordering**, not a quantity. It used to be
        `log1p(expansion_index) × specificity`, a read-count ratio multiplied by
        a probability, which has no units and no exchange rate between its
        halves — the gap between two clones invited a reading it could not
        support. Percentiles carry the same information without the implied
        arithmetic, and the geometric mean stops one half from carrying the
        ranking alone. Because a percentile is relative to the clones it was
        computed over, the score is comparable within one run and meaningless
        across two.
        """)

    with st.expander("⚠️ Known limitations"):
        st.markdown("""
        - **One healthy donor is the whole baseline.** Nothing here estimates
          between-donor variance, so a clone significantly expanded against this
          baseline may be unremarkable against the next one. The q-value is
          conditional on the comparison being the right one to make.
        - A **rejection class is a sample of one background**, not of everything
          that is not the trained antigens. It bounds the false-positive rate it
          was drawn to represent — healthy-donor CDR3s, OLGA recombinants, other
          antigens' binders — and says nothing beyond that.
        - The **specificity** model still reads CDR3β only, so the antigen it
          names for a clone ignores half the binding surface even when the α
          chain is known. Only the affinity model reads the α.
        - `use_loops` (CDR1/CDR2) is implemented on the affinity model but not
          wired into the API or the UI.
        - The paired affinity model is limited by how much paired data exists:
          ~30,000 of ~95,000 library rows, and only 26 epitopes with 50 or more
          paired examples. A narrow antigen set may leave too few paired rows to
          train it at all, which the Training tab reports rather than skipping
          silently.
        - Candidate ranking is β-only by construction, because bulk TCR-seq
          reads one chain per cell.
        - **Most antigens in the library are too sparse to train on at all.**
          98 of 519 clear the minimum gate and only ~15–20 reach the sample
          size at which held-out metrics stop moving with the random seed — see
          *How much data a target needs* above for the measured curve.
        - Receptor prediction ranks receptors already in the library — a
          retrieval step, not a generative design tool.
        - Mean-pooled ESM-2 embeddings discard positional information that
          determines contact residues.
        - Trained models live in backend process memory: they are lost on
          restart and shared across all clients.
        - Training data is sent as JSON in the request body, which is slow for
          large libraries.
        - **No cross-reactivity screening against the self-peptidome.**
          Off-target recognition is the main clinical safety risk for engineered
          TCRs and is not assessed here. The presentation model supplies the
          piece such a screen needs — filtering proteome motif hits down to
          peptides the same allele would present — but the proteome scan itself
          does not exist yet.
        - Presentation prediction needs MHCflurry, which needs TensorFlow
          (~600 MB) and ~330 MB of weights. On Python 3.13 the
          `mhcflurry-downloads` command is broken upstream, so the weights have
          to be unpacked by hand; prediction itself is unaffected.
        - The pMHC view uses a fixed template library, so it covers 11 HLA
          grooves and a few peptide lengths. Real docking (TCRdock,
          AlphaFold-Multimer) would remove both that limit and the copied-pose
          caveat.
        - The CDR3α/CDR3β interface comparison inherits that copied pose. It
          reports which chain reads more of the peptide, which survives the
          borrowed geometry; the absolute areas and contact counts do not, and
          no binding energy is derivable from a rigid, unminimised interface.
        """)
