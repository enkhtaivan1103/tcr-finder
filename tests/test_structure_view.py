"""Checks on the 3Dmol scene built for a predicted TCR.

The viewer fails quietly: a wrong residue span colours the wrong part of the
receptor, and a malformed selection is ignored by 3Dmol rather than raising, so
the picture just looks plausible and wrong.
"""
import json
import re

import pytest

from src.structure_view import (
    CDR_COLORS,
    CONTACT_DASH,
    CONTACT_RADIUS,
    HBOND_DASH,
    HBOND_RADIUS,
    KEY_DASH,
    KEY_RADIUS,
    MAX_DISTANCE_LABELS,
    MAX_KEY_INTERACTIONS,
    MAX_KEY_LABELS,
    CHAIN_ALPHA,
    CHAIN_BETA,
    CHAIN_PEPTIDE,
    FRAMEWORK_COLORS,
    IMGT_CDR_SPANS,
    PLAIN_COLORS,
    STRUCTURE_PARTS,
    STRUCTURE_STYLES,
    STRUCTURE_THEMES,
    build_viewer_js,
    contact_js,
    footprint_colors,
    interaction_label,
    interface_loop_rows,
    key_interaction_rows,
    legend_html,
    peptide_footprint_rows,
    refined_pose_rows,
    viewer_html,
)

PDB_STUB = "ATOM      1  CA  ALA A   1      0.000   0.000   0.000  1.00  0.00\n"


def _statements(**view):
    return build_viewer_js(**view)


def _palette_hexes(colors):
    """Every colour one appearance can put on the page, flattened."""
    hexes = []
    for value in colors.values():
        if isinstance(value, dict):
            for inner in value.values():
                hexes.extend(inner.values() if isinstance(inner, dict) else [inner])
        else:
            hexes.append(value)
    return hexes


def test_every_cdr_loop_gets_its_own_colour():
    """Six loops, six colours, none of them the framework's."""
    js = " ".join(_statements())
    used = set()
    for chain in (CHAIN_ALPHA, CHAIN_BETA):
        for loop, span in IMGT_CDR_SPANS.items():
            color = CDR_COLORS[chain][loop]
            assert f'"chain": "{chain}", "resi": "{span}"' in js
            assert color in js
            used.add(color)
    assert len(used) == 6
    assert not used & set(FRAMEWORK_COLORS.values())


def test_loops_are_styled_after_the_framework_they_override():
    """
    3Dmol keeps the last style set for an atom, so the loop statements have to
    come after the whole-chain one or the framework colour wins.
    """
    js = _statements()
    for chain in (CHAIN_ALPHA, CHAIN_BETA):
        whole = [i for i, s in enumerate(js)
                 if f'{{"chain": "{chain}"}}' in s and "setStyle" in s]
        loops = [i for i, s in enumerate(js)
                 if f'"chain": "{chain}", "resi"' in s]
        assert whole and loops
        assert max(whole) < min(loops)


def test_highlighting_off_restores_one_colour_per_chain():
    js = " ".join(_statements(show_cdrs=False))
    assert PLAIN_COLORS[CHAIN_ALPHA] in js and PLAIN_COLORS[CHAIN_BETA] in js
    for chain in (CHAIN_ALPHA, CHAIN_BETA):
        for span in IMGT_CDR_SPANS.values():
            assert f'"chain": "{chain}", "resi": "{span}"' not in js


@pytest.mark.parametrize("style", STRUCTURE_STYLES)
def test_every_representation_produces_a_valid_scene(style):
    js = _statements(style=style, surface_of="Everything")
    assert js[-1] == "viewer.render();"
    # Every selection argument must be JSON a browser can parse.
    for statement in js:
        for blob in re.findall(r"\{.*?\}(?=,|\);)", statement):
            json.loads(blob)


def test_surface_targets_only_what_was_asked_for():
    tcr = " ".join(_statements(style="Cartoon + surface", surface_of="TCR"))
    pmhc = " ".join(_statements(style="Cartoon + surface",
                                surface_of="Peptide–MHC"))
    assert 'addSurface' in tcr and 'addSurface' in pmhc
    assert '{"chain": "A"});' in tcr and '{"chain": "M"});' not in tcr
    assert '{"chain": "M"});' in pmhc and '{"chain": "A"});' not in pmhc


def test_surface_opacity_reaches_the_scene():
    js = " ".join(_statements(style="Surface", surface_opacity=0.25))
    assert '"opacity": 0.25' in js


def test_hidden_parts_are_drawn_with_no_style():
    """Hiding must clear the style, not merely skip setting one — the chain
    would otherwise keep whatever the previous render left on it."""
    for label, chain in STRUCTURE_PARTS.items():
        js = " ".join(_statements(hidden_chains=[chain]))
        assert f'viewer.setStyle({{"chain": "{chain}"}}, {{}});' in js, label
        if chain in (CHAIN_ALPHA, CHAIN_BETA):
            assert f'"chain": "{chain}", "resi"' not in js


def test_hidden_chains_get_no_surface():
    js = " ".join(_statements(style="Surface", surface_of="Everything",
                              hidden_chains=[CHAIN_ALPHA]))
    assert "addSurface" in js
    assert 'addSurface($3Dmol.SurfaceType.VDW, {"opacity": 0.7, "color": ' \
           '"#00FFAA"}, {"chain": "A"})' not in js


def test_interface_zoom_frames_the_cdr3s_and_the_peptide():
    js = " ".join(_statements(zoom="TCR–peptide interface"))
    match = re.search(r"viewer\.zoomTo\((\{.*?\})\);", js)
    assert match
    sel = json.loads(match.group(1))
    chains = {s["chain"] for s in sel["or"]}
    assert chains == {CHAIN_ALPHA, CHAIN_BETA, CHAIN_PEPTIDE}
    for s in sel["or"]:
        if s["chain"] != CHAIN_PEPTIDE:
            assert s["resi"] == IMGT_CDR_SPANS["CDR3"]


def test_spin_is_off_unless_asked_for():
    assert "viewer.spin(false);" in _statements()
    assert "viewer.spin(true);" in _statements(spin=True)


def test_an_unknown_representation_is_refused():
    with pytest.raises(ValueError):
        build_viewer_js(style="Ribbons")


def test_pdb_text_cannot_break_out_of_the_template_literal():
    """The PDB text is pasted into a JS template literal, where a backtick ends
    the string and ${...} is evaluated."""
    html = viewer_html("ATOM ` ${alert(1)} \\ end\n")

    # Two unescaped backticks only: the ones opening and closing the literal.
    assert len(re.findall(r"(?<!\\)`", html)) == 2
    # No interpolation survives unescaped anywhere in the page.
    assert not re.search(r"(?<!\\)\$\{", html)
    assert "\\`" in html and "\\${alert(1)}" in html


def test_legend_covers_what_is_drawn():
    with_loops = legend_html(show_cdrs=True, with_pmhc=True)
    for chain, name in ((CHAIN_ALPHA, "α"), (CHAIN_BETA, "β")):
        for loop in IMGT_CDR_SPANS:
            assert f"{loop}{name}" in with_loops
            assert CDR_COLORS[chain][loop] in with_loops
    assert "peptide (sticks)" in with_loops

    tcr_only = legend_html(show_cdrs=False, with_pmhc=False)
    assert "CDR3β" not in tcr_only and "β2m" not in tcr_only
    assert PLAIN_COLORS[CHAIN_BETA] in tcr_only


def test_imgt_spans_match_the_numbering_the_predictor_writes():
    """
    The spans are hardcoded, so they have to be checked against the numbering
    TCRBuilder2 actually emits — ImmuneBuilder numbers with ANARCI/IMGT, so
    numbering the same sequences here reproduces the residue numbers that end
    up in the PDB.
    """
    anarci = pytest.importorskip("ImmuneBuilder.sequence_checks")
    assembler = pytest.importorskip("src.tcr_assembler")

    builder = assembler.TCRAssembler()
    ok, message = builder.check_available()
    if not ok:
        pytest.skip(f"stitchr unavailable: {message}")

    cdr3a, cdr3b = "CAVMDSNYQLIW", "CASSYSLGYTF"
    numbered = anarci.number_sequences({
        "A": builder.stitch_chain_aa("TRAV12-1", "TRAJ33", cdr3a, chain="alpha"),
        "B": builder.stitch_chain_aa("TRBV19", "TRBJ1-1", cdr3b, chain="beta"),
    })

    def span(chain, positions):
        lo, hi = (int(x) for x in positions.split("-"))
        return "".join(aa for (num, _), aa in numbered[chain] if lo <= num <= hi)

    # CDR3-IMGT excludes the conserved C104 and F/W118 that flank the loop, so
    # the highlighted stretch is the entered CDR3 minus its first and last
    # residue. Anything else means the span has drifted.
    for chain, cdr3 in (("A", cdr3a), ("B", cdr3b)):
        assert span(chain, IMGT_CDR_SPANS["CDR3"]) == cdr3[1:-1], chain
        # The germline loops must be non-empty and must not overlap CDR3.
        for loop in ("CDR1", "CDR2"):
            residues = span(chain, IMGT_CDR_SPANS[loop])
            assert 4 <= len(residues) <= 12, (chain, loop, residues)
            assert residues not in cdr3


# --- Interface tables ---

def _interface_stub():
    return {
        "contact_cutoff": 4.5,
        "loops": {
            "CDR3_alpha": {"atom_contacts": 32, "residue_contacts": 3,
                           "polar_contacts": 2, "hydrophobic_contacts": 0,
                           "salt_bridges": 0, "min_distance": 3.04},
            "CDR2_beta": {"atom_contacts": 14, "residue_contacts": 2,
                          "polar_contacts": 0, "hydrophobic_contacts": 5,
                          "salt_bridges": 1, "min_distance": 2.88},
        },
        "per_peptide_residue": [
            {"position": 1, "residue": "G", "alpha": 0, "beta": 0},
            {"position": 4, "residue": "G", "alpha": 20, "beta": 3},
        ],
    }


def test_loops_that_touch_nothing_are_listed_as_zero_not_dropped():
    """'CDR1a does not reach the peptide' is a result. A missing row instead
    reads as though the loop had not been measured."""
    rows = {r["Loop"]: r for r in interface_loop_rows(_interface_stub())}
    assert set(rows) == {f"{n}{s}" for s in "αβ"
                         for n in ("CDR1", "CDR2", "CDR3", "framework")}
    assert rows["CDR1α"]["Atom contacts"] == 0
    assert rows["CDR1α"]["Closest (Å)"] is None
    assert rows["CDR3α"]["Atom contacts"] == 32
    assert rows["CDR2β"]["Salt bridges"] == 1


def test_loop_rows_survive_an_analysis_that_found_no_loops():
    """The per-chain totals are still reported when numbering blocks the
    per-loop breakdown, so the table must render empty rather than raise."""
    rows = interface_loop_rows({"loops": {}, "loops_available": False})
    assert len(rows) == 8
    assert all(r["Atom contacts"] == 0 for r in rows)


def test_footprint_rows_label_position_and_residue_together():
    """Residues repeat within a peptide, so the position alone is ambiguous and
    the residue alone is not unique."""
    rows = peptide_footprint_rows(_interface_stub())
    assert [r["Peptide residue"] for r in rows] == ["1G", "4G"]
    assert rows[1]["TCR α"] == 20 and rows[1]["TCR β"] == 3


def test_the_light_scene_is_drawn_entirely_in_light_colours():
    """The molecular key is redrawn per appearance, so a colour left behind
    from the dark palette would be invisible on a pale canvas rather than
    wrong-looking."""
    html = viewer_html(PDB_STUB, theme="light", show_cdrs=True,
                       style="Cartoon + surface", surface_of="Everything")
    dark = {c.lower() for c in _palette_hexes(STRUCTURE_THEMES["dark"])}
    light = {c.lower() for c in _palette_hexes(STRUCTURE_THEMES["light"])}
    used = {m.lower() for m in re.findall(r"#[0-9A-Fa-f]{6}\b", html)}

    assert used <= light
    assert not used & (dark - light)


def test_each_appearance_names_the_same_parts_of_the_scene():
    """build_viewer_js indexes the palette by chain and loop, so a key missing
    from one appearance is a KeyError only on the day someone switches."""
    dark, light = STRUCTURE_THEMES["dark"], STRUCTURE_THEMES["light"]
    assert set(dark) == set(light)
    for key in ("framework", "plain", "mhc"):
        assert set(dark[key]) == set(light[key])
    for chain in (CHAIN_ALPHA, CHAIN_BETA):
        assert set(dark["cdr"][chain]) == set(light["cdr"][chain])


def test_footprint_colours_match_the_cdr3_loops_in_the_viewer():
    """A bar and the loop it came from have to be the same colour, in whichever
    appearance the app is being drawn in."""
    for theme, colors in STRUCTURE_THEMES.items():
        assert footprint_colors(theme) == [colors["cdr"][CHAIN_ALPHA]["CDR3"],
                                           colors["cdr"][CHAIN_BETA]["CDR3"]]
    assert footprint_colors("dark") == [CDR_COLORS[CHAIN_ALPHA]["CDR3"],
                                        CDR_COLORS[CHAIN_BETA]["CDR3"]]


def test_unsettled_poses_stay_in_the_table_and_are_labelled():
    """
    A pose whose minimisation left the interface overlapping or repelling has
    an energy that reads like a comparison and is not one. Dropping the row
    would hide that the perturbation was tried; leaving it unlabelled would
    invite reading it. So it stays, marked.
    """
    rows = refined_pose_rows({"poses": [
        {"pose": 0, "is_template_pose": True, "perturbation": {},
         "tcr_displacement": 0.6, "interaction_energy": -59.1,
         "steric_clashes": 0, "relaxed": True, "tcr_pmhc_contacts": 237},
        {"pose": 1, "is_template_pose": False,
         "perturbation": {"translation_A": 1.2, "rotation_deg": 3.4},
         "tcr_displacement": 1.5, "interaction_energy": 802.7,
         "steric_clashes": 0, "relaxed": False, "tcr_pmhc_contacts": 428},
    ]})
    assert [r["Settled"] for r in rows] == ["yes", "no"]
    assert rows[0]["Perturbed by"] == "—"
    assert rows[1]["Perturbed by"] == "1.2 Å, 3.4°"
    assert rows[1]["Energy (kcal/mol)"] == 802.7


def test_pose_rows_of_a_refinement_that_produced_none():
    assert refined_pose_rows({}) == []


# --- Drawing the interface on the model ---

def _pair(chain="A", residue=107, region="CDR3", partner="P", kinds=(),
          distance=3.1, start=(0.0, 0.0, 0.0), end=(1.0, 0.0, 0.0)):
    return {"chain": chain, "residue": residue, "region": region,
            "residue_name": "TYR", "atom": "OH", "insertion": None,
            "partner_chain": partner, "partner_residue": 4,
            "partner_residue_name": "GLY", "partner_position": 4,
            "partner_atom": "O", "distance": distance, "kinds": list(kinds),
            "start": list(start), "end": list(end)}


def test_no_contacts_are_drawn_until_asked_for():
    """The overlay is off by default; a scene nobody asked for is clutter."""
    assert contact_js([_pair()], ()) == []
    assert contact_js([], ("Atom contacts",)) == []


def test_no_interaction_is_drawn_as_a_solid_line():
    """
    None of these lines is a bond - each is a distance between two atoms that
    are not bonded to each other, and a solid cylinder between two atoms is how
    3Dmol draws one that is. Drawn solid, a contact from a CDR loop to the
    peptide reads as chemistry that is not in the model.
    """
    pairs = [_pair(kinds=["polar"]), _pair(residue=108)] + _contacts(109, "P", 4)
    views = ("Key interactions", "Atom contacts", "Potential H-bonds")
    cylinders = [ln for ln in contact_js(pairs, views) if "addCylinder" in ln]
    assert cylinders
    assert all(json.loads(ln.split("addCylinder(", 1)[1].rsplit(")", 1)[0])["dashed"]
               is True for ln in cylinders)


def test_each_interaction_layer_has_its_own_dash_pattern():
    """
    With every layer dashed, the pattern and the thickness are what tell them
    apart - colour is already spoken for by the CDR loop.
    """
    def spec(line):
        return json.loads(line.split("addCylinder(", 1)[1].rsplit(")", 1)[0])

    contact = spec([ln for ln in contact_js([_pair()], ("Atom contacts",))
                    if "addCylinder" in ln][0])
    hbond = spec([ln for ln in contact_js([_pair(kinds=["polar"])],
                                          ("Potential H-bonds",))
                  if "addCylinder" in ln][0])
    key = spec([ln for ln in contact_js(_contacts(107, "P", 3),
                                        ("Key interactions",))
                if "addCylinder" in ln][0])

    patterns = [(c["dashLength"], c["gapLength"]) for c in (contact, hbond, key)]
    assert patterns == [CONTACT_DASH, HBOND_DASH, KEY_DASH]
    assert len(set(patterns)) == 3
    assert contact["radius"] < hbond["radius"] < key["radius"]


def test_a_hydrogen_bond_is_drawn_once_when_both_layers_are_on():
    """
    Hydrogen bonds are a subset of the atom contacts, not a separate set. Drawn
    twice they would sit on top of each other, and the thick one would be the
    only one visible anyway — so the pair is drawn once, thick.
    """
    pairs = [_pair(kinds=["polar"]), _pair(residue=108)]
    both = [ln for ln in contact_js(pairs, ("Atom contacts",
                                            "Potential H-bonds"))
            if "addCylinder" in ln]
    assert len(both) == len(pairs)
    assert sum(f'"radius": {HBOND_RADIUS}' in ln for ln in both) == 1
    assert sum(f'"radius": {CONTACT_RADIUS}' in ln for ln in both) == 1


def test_only_hydrogen_bonds_are_drawn_when_only_they_are_asked_for():
    pairs = [_pair(kinds=["polar"]), _pair(residue=108, kinds=["hydrophobic"])]
    lines = [ln for ln in contact_js(pairs, ("Potential H-bonds",))
             if "addCylinder" in ln]
    assert len(lines) == 1
    assert f'"radius": {HBOND_RADIUS}' in lines[0]


def test_contacts_to_a_hidden_chain_are_not_drawn():
    """
    A line to an invisible partner reads as a measurement of nothing. Hiding a
    component has to hide what it was touching too.
    """
    pairs = [_pair(partner="P"), _pair(partner="M")]
    lines = contact_js(pairs, ("Atom contacts",), hidden_chains=("M",))
    assert len([ln for ln in lines if "addCylinder" in ln]) == 1
    assert contact_js(pairs, ("Atom contacts",), hidden_chains=("A",)) == []


def test_contacts_are_coloured_by_the_cdr_loop_they_came_from():
    """
    The picture and the table answer the same question — which loop does the
    reading — so a contact carries its loop's colour rather than a colour of
    its own.
    """
    for theme, colors in STRUCTURE_THEMES.items():
        line = contact_js([_pair(region="CDR3")], ("Atom contacts",),
                          theme=theme)[0]
        assert colors["cdr"][CHAIN_ALPHA]["CDR3"] in line
        framework = contact_js([_pair(region="framework")], ("Atom contacts",),
                               theme=theme)[0]
        assert colors["framework"][CHAIN_ALPHA] in framework


def test_an_unnumbered_model_gets_a_neutral_contact_colour():
    """
    Without IMGT numbering there is no loop to name, and colouring the contact
    as though there were would put "CDR3" on a piece of framework.
    """
    line = contact_js([_pair(region=None)], ("Atom contacts",))[0]
    assert STRUCTURE_THEMES["dark"]["contact"] in line


def test_distance_labels_prefer_hydrogen_bonds_and_are_capped():
    """
    A few hundred numbers stacked on one interface is a smudge. When hydrogen
    bonds are shown they carry the labels; otherwise the closest contacts do,
    and only a readable number of them.
    """
    many = [_pair(residue=i, distance=3.0 + i / 100) for i in range(120)]
    labels = [ln for ln in contact_js(many, ("Atom contacts", "Distances"))
              if "addLabel" in ln]
    assert len(labels) == MAX_DISTANCE_LABELS

    mixed = many[:10] + [_pair(residue=200, kinds=["polar"], distance=2.8)]
    labels = [ln for ln in contact_js(
        mixed, ("Atom contacts", "Potential H-bonds", "Distances"))
        if "addLabel" in ln]
    assert len(labels) == 1
    assert "2.8" in labels[0]


def test_contacting_residues_are_drawn_as_sticks_on_both_sides():
    lines = contact_js([_pair(chain="B", partner="P")],
                       ("Residues in contact",))
    chains = {ln.split('"chain": "')[1][0] for ln in lines}
    assert chains == {"B", "P"}
    assert all("stick" in ln for ln in lines)


def test_the_contact_layer_is_added_after_the_chain_styles():
    """
    The stick overlay on contacting residues replaces the style of those atoms,
    so it has to come after the representation it sits on top of — otherwise
    the cartoon pass silently erases it.
    """
    js = build_viewer_js(contacts=[_pair()],
                         contact_views=("Residues in contact",))
    overlay = next(i for i, ln in enumerate(js) if "addStyle" in ln)
    last_chain_style = max(i for i, ln in enumerate(js) if "setStyle" in ln)
    assert overlay > last_chain_style


# --- The key-interaction layer -------------------------------------------

def _contacts(residue, partner, n, kinds=(), distance=3.4, chain="A",
              region="CDR3"):
    """`n` atom pairs between one TCR residue and one partner residue."""
    return [_pair(chain=chain, residue=residue, region=region, partner=partner,
                  kinds=kinds, distance=distance + i / 100)
            for i in range(n)]


def test_key_interactions_are_drawn_thicker_than_the_contacts_they_group():
    """
    A key interaction is a summary of several atom contacts and has to read as
    one, not as another line in the same weight class.
    """
    lines = contact_js(_contacts(107, "P", 3), ("Key interactions",))
    cylinders = [ln for ln in lines if "addCylinder" in ln]
    assert len(cylinders) == 1
    assert f'"radius": {KEY_RADIUS}' in cylinders[0]
    assert KEY_RADIUS > HBOND_RADIUS > CONTACT_RADIUS


def test_a_key_interaction_is_labelled_with_both_residues_and_its_kind():
    """
    The point of the layer is that the line can be named. An unlabelled line
    says an interaction is there; the label says which one, which is what
    somebody would go and mutate.
    """
    labels = [ln for ln in contact_js(
        _contacts(107, "P", 4, kinds=["polar", "salt_bridge"], distance=2.7),
        ("Key interactions",)) if "addLabel" in ln]
    assert len(labels) == 1
    text = json.loads(labels[0].split("addLabel(", 1)[1].rsplit(", {", 1)[0])
    assert "CDR3\u03b1 Y107" in text
    assert "p4 G" in text
    assert "salt bridge" in text
    assert "2.7" in text


def test_only_the_strongest_key_interactions_are_labelled():
    """
    3Dmol puts a label at the midpoint of what it names, so ten of them inside
    one interface land on each other and none can be read. The lines all stay —
    an unlabelled one still reads as "one of the ten" and the table names it.
    """
    pairs = []
    for i in range(MAX_KEY_INTERACTIONS + 4):
        pairs.extend(_contacts(100 + i, "P", MAX_KEY_INTERACTIONS + 4 - i))
    lines = contact_js(pairs, ("Key interactions",))
    assert len([ln for ln in lines if "addCylinder" in ln]) == MAX_KEY_INTERACTIONS
    labels = [ln for ln in lines if "addLabel" in ln]
    assert len(labels) == MAX_KEY_LABELS
    # The labelled ones are the top of the ranking, not an arbitrary five.
    assert "100" in labels[0] and "104" in labels[-1]


def test_the_key_layer_draws_only_the_top_ranked_interactions():
    """
    Every residue pair drawn would be the atom-contact layer again, one line
    per pair instead of per atom. The cut is what makes it a summary.
    """
    pairs = []
    for i in range(MAX_KEY_INTERACTIONS + 6):
        pairs.extend(_contacts(100 + i, "P", 2))
    cylinders = [ln for ln in contact_js(pairs, ("Key interactions",))
                 if "addCylinder" in ln]
    assert len(cylinders) == MAX_KEY_INTERACTIONS


def test_key_interactions_are_ranked_by_chemistry_not_by_distance_alone():
    """
    Sorted by distance, the top of the list is whichever atom pair happens to
    be closest. A salt bridge with several contacts is the more prominent
    interaction even when a lone van der Waals contact is tighter.
    """
    packing = _contacts(200, "P", 2, distance=2.6)
    bridge = _contacts(107, "P", 4, kinds=["polar", "salt_bridge"],
                       distance=3.2)
    labels = [ln for ln in contact_js(packing + bridge, ("Key interactions",))
              if "addLabel" in ln]
    assert "salt bridge" in labels[0]


def test_a_key_interaction_puts_sticks_on_both_residues():
    """A named line into a ribbon shows the bond and hides what makes it."""
    lines = contact_js(_contacts(107, "P", 2), ("Key interactions",))
    styled = [ln for ln in lines if "addStyle" in ln]
    assert {ln.split('"chain": "')[1][0] for ln in styled} == {"A", "P"}


def test_key_interactions_to_a_hidden_chain_are_not_drawn():
    lines = contact_js(_contacts(107, "M", 3), ("Key interactions",),
                       hidden_chains=("M",))
    assert lines == []


def test_key_interactions_are_off_until_asked_for():
    assert contact_js(_contacts(107, "P", 3), ("Atom contacts",)) == [
        ln for ln in contact_js(_contacts(107, "P", 3), ("Atom contacts",))
        if "addCylinder" in ln]
    assert not any("addLabel" in ln for ln in
                   contact_js(_contacts(107, "P", 3), ("Atom contacts",)))


def test_key_interaction_rows_carry_every_term_of_the_score():
    """
    The rank comes from weights that are a convention rather than a
    measurement, so a reader has to be able to redo it.
    """
    from src.interface_analysis import key_interactions

    rows = key_interaction_rows(key_interactions(
        _contacts(107, "P", 3, kinds=["polar"]),
        burial={4: 61.2}))
    assert len(rows) == 1
    row = rows[0]
    assert row["Atom contacts"] == 3 and row["H-bonds"] == 3
    assert row["Score"] == 3 + 2 * 3
    assert row["Peptide residue buried (\u00c5\u00b2)"] == 61.2


def test_an_unnumbered_chain_is_named_without_inventing_a_loop():
    """Without IMGT numbering there is no loop, and "CDR3" would be a lie."""
    from src.interface_analysis import key_interactions

    item = key_interactions(_contacts(107, "P", 1, region=None))[0]
    label = interaction_label(item)
    assert "CDR" not in label
    assert label.startswith("\u03b1 ")
