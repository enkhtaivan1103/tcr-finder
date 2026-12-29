"""Build the 3Dmol.js scene for a predicted TCR, with or without its pMHC.

Kept out of app.py so the selections can be tested: the CDR loops are picked
out by residue number, and a wrong span colours the wrong part of the receptor
without anything visibly failing.
"""
import json

from .interface_analysis import (
    HBOND_WEIGHT, SALT_BRIDGE_WEIGHT, contacting_residues, key_interactions)

# Chain IDs carry the meaning throughout: A/B are the TCR alpha/beta chains,
# M/N/P the MHC heavy chain, beta-2-microglobulin and peptide once the pMHC
# context has been assembled (src/complex_builder.py assigns these).
CHAIN_ALPHA, CHAIN_BETA = "A", "B"
CHAIN_MHC, CHAIN_B2M, CHAIN_PEPTIDE = "M", "N", "P"

# Residue spans of the six CDR loops, in IMGT numbering.
#
# Safe to hardcode because TCRBuilder2 numbers its output with ANARCI/IMGT by
# default (ImmuneBuilder's `numbering_scheme='imgt'`), and build_complex copies
# the predicted chains into the complex untouched, so the numbers survive. In
# this scheme CDR3 is 105-117; the conserved C104 and F/W118 that anchor it are
# framework, which is why the highlighted loop is one residue shorter at each
# end than the CDR3 string the user typed.
IMGT_CDR_SPANS = {"CDR1": "27-38", "CDR2": "56-65", "CDR3": "105-117"}

# Loops get progressively brighter within each chain's hue, so alpha and beta
# stay tellable apart at a glance while the three loops remain distinct.
FRAMEWORK_COLORS = {CHAIN_ALPHA: "#17594A", CHAIN_BETA: "#16456B"}
CDR_COLORS = {
    CHAIN_ALPHA: {"CDR1": "#A8F0D8", "CDR2": "#45D6A0", "CDR3": "#00FFA3"},
    CHAIN_BETA: {"CDR1": "#BEE0FF", "CDR2": "#58AEF5", "CDR3": "#00D1FF"},
}
# What the chains look like with loop highlighting switched off.
PLAIN_COLORS = {CHAIN_ALPHA: "#00FFAA", CHAIN_BETA: "#00D1FF"}
MHC_COLORS = {CHAIN_MHC: "#9AA4B2", CHAIN_B2M: "#5A6472"}
PEPTIDE_COLOR = "#FFD400"
# Contacts are coloured by the CDR loop they come from. This is the fallback
# for a model whose chains are not IMGT-numbered, where there is no loop to
# name and pretending otherwise would colour framework as CDR3.
CONTACT_COLOR = "#E7ECF3"
LABEL_BACKGROUND = "#0F1116"

STRUCTURE_STYLES = ("Cartoon", "Cartoon + surface", "Surface", "Backbone trace",
                    "Sticks")
SURFACE_TARGETS = ("Peptide–MHC", "TCR", "Everything")
ZOOM_TARGETS = ("Whole complex", "TCR–peptide interface")

# What can be drawn on top of the model to show the interface itself. These are
# the same four quantities the interface table below the viewer reports, which
# is deliberate: a number in the table and a line in the picture should be the
# same thing seen twice, not two measurements that happen to sound alike.
CONTACT_VIEWS = ("Key interactions", "Atom contacts", "Residues in contact",
                 "Potential H-bonds", "Distances")
CONTACT_TARGETS = ("Peptide", "Peptide + MHC")

# Every interaction the analysis detects is drawn dashed, whatever layer it
# belongs to. None of these lines is a bond: each is a measured proximity
# between two atoms that are not bonded to one another, and a solid cylinder
# between two atoms is how a viewer draws one that is. Dashes say "measurement"
# in every molecular graphics program there is, and the alternative — a solid
# stick from a CDR loop to the peptide — reads as chemistry that is not there.
#
# The layers are then told apart by thickness and by dash pattern, which leaves
# colour free to keep carrying the CDR loop the contact came from.
CONTACT_RADIUS = 0.04
HBOND_RADIUS = 0.09
# Key interactions are drawn thicker than either, and labelled: there are ten
# of them, they are the answer to "what is holding this together", and a line
# nobody can name is not that answer.
KEY_RADIUS = 0.16

# (dash, gap) per layer, in angstroms. A key interaction gets long dashes and a
# short gap so it reads as one line across the interface and as dashes close
# up; the finer patterns keep the denser layers from filling in solid where a
# few hundred of them cross.
CONTACT_DASH = (0.20, 0.25)
HBOND_DASH = (0.30, 0.25)
KEY_DASH = (0.45, 0.20)

# An interface has a few hundred atom contacts and a viewer that draws all of
# them is a ball of wool. Pairs arrive sorted by distance, so this keeps the
# tightest ones.
MAX_CONTACT_LINES = 250
# How many residue-residue interactions the "Key interactions" layer draws.
# The cut is arbitrary in the way any top-N is; what makes it honest is that
# the table under the viewer lists the same ranking in full, and the score each
# one was ranked by is shown there.
MAX_KEY_INTERACTIONS = 10
# How many of them carry a text label. An interface is a few hundred cubic
# angstroms and 3Dmol places labels at the midpoint of what they name, so ten
# of them land on top of each other and none is readable. The lines all stay:
# an unlabelled thick line still says "one of the ten", and the table names it.
MAX_KEY_LABELS = 5
# Distance labels are unreadable in bulk — a few hundred numbers stacked on one
# interface is a smudge. When hydrogen bonds are on show they carry the labels,
# since they are the contacts a number is worth reading for; otherwise the
# closest contacts do, and only this many of them.
MAX_DISTANCE_LABELS = 30

# Named so the legend and the visibility control cannot drift apart.
STRUCTURE_PARTS = {
    "TCR α": CHAIN_ALPHA,
    "TCR β": CHAIN_BETA,
    "MHC heavy chain": CHAIN_MHC,
    "β2-microglobulin": CHAIN_B2M,
    "Peptide": CHAIN_PEPTIDE,
}

BACKGROUND = "#1A1C23"
BORDER = "#2B313E"

# The same key redrawn for a pale canvas. Not the dark colours reused: the
# ramps there run dim-to-bright because bright is what stands out on black,
# and on white that reverses — the pale end of each ramp (CDR1) vanishes, so
# here the loops run pale-to-deep instead, framework palest and CDR3 deepest.
# Chain hues are unchanged, so a loop is the same colour family in both.
LIGHT_FRAMEWORK_COLORS = {CHAIN_ALPHA: "#86BBA9", CHAIN_BETA: "#93B6D4"}
LIGHT_CDR_COLORS = {
    CHAIN_ALPHA: {"CDR1": "#35A47F", "CDR2": "#12855F", "CDR3": "#00603F"},
    CHAIN_BETA: {"CDR1": "#3A93CC", "CDR2": "#1673B0", "CDR3": "#08527E"},
}
LIGHT_PLAIN_COLORS = {CHAIN_ALPHA: "#0E8A63", CHAIN_BETA: "#0F6FA8"}
LIGHT_MHC_COLORS = {CHAIN_MHC: "#626C7A", CHAIN_B2M: "#9AA3AF"}
LIGHT_PEPTIDE_COLOR = "#D98200"
LIGHT_CONTACT_COLOR = "#37414F"
LIGHT_LABEL_BACKGROUND = "#FFFFFF"
LIGHT_BACKGROUND = "#F1F5FA"
LIGHT_BORDER = "#D5DEE9"

STRUCTURE_THEMES = {
    "dark": {
        "framework": FRAMEWORK_COLORS,
        "cdr": CDR_COLORS,
        "plain": PLAIN_COLORS,
        "mhc": MHC_COLORS,
        "peptide": PEPTIDE_COLOR,
        "contact": CONTACT_COLOR,
        "label": LABEL_BACKGROUND,
        "background": BACKGROUND,
        "border": BORDER,
    },
    "light": {
        "framework": LIGHT_FRAMEWORK_COLORS,
        "cdr": LIGHT_CDR_COLORS,
        "plain": LIGHT_PLAIN_COLORS,
        "mhc": LIGHT_MHC_COLORS,
        "peptide": LIGHT_PEPTIDE_COLOR,
        "contact": LIGHT_CONTACT_COLOR,
        "label": LIGHT_LABEL_BACKGROUND,
        "background": LIGHT_BACKGROUND,
        "border": LIGHT_BORDER,
    },
}

DEFAULT_THEME = "dark"


def structure_colors(theme=DEFAULT_THEME):
    """The molecular colour key for one appearance.

    Unknown names fall back rather than raise, for the same reason as in
    src/theme.py: the name is inferred from the browser, not chosen here.
    """
    return STRUCTURE_THEMES.get(theme, STRUCTURE_THEMES[DEFAULT_THEME])


def _sel(**kwargs):
    """A 3Dmol atom selection as a JS object literal."""
    return json.dumps(kwargs)


def _chain_style(style, color):
    """The 3Dmol style spec for one chain under the chosen representation."""
    if style == "Sticks":
        return json.dumps({"stick": {"color": color, "radius": 0.15}})
    if style == "Backbone trace":
        return json.dumps({"cartoon": {"color": color, "style": "trace"}})
    if style == "Surface":
        return "{}"          # the surface is the representation
    return json.dumps({"cartoon": {"color": color}})


def _dashes(pattern):
    """The 3Dmol cylinder keys that draw one layer's dashes."""
    dash, gap = pattern
    return {"dashed": True, "dashLength": dash, "gapLength": gap}


def _contact_color(pair, colors):
    """
    The colour of one contact line: the CDR loop the TCR atom belongs to.

    Colouring by loop rather than by interaction type is what makes the picture
    answer the question the panel below it asks — which loop is doing the
    reading. The interaction type is carried by the line's thickness instead,
    so the two never compete for the same channel.
    """
    region = pair.get("region")
    chain = pair.get("chain")
    if region in colors["cdr"].get(chain, {}):
        return colors["cdr"][chain][region]
    if region == "framework" and chain in colors["framework"]:
        return colors["framework"][chain]
    return colors["contact"]


def _residue_style_color(chain, colors):
    if chain in colors["plain"]:
        return colors["plain"][chain]
    if chain in colors["mhc"]:
        return colors["mhc"][chain]
    return colors["peptide"]


_CHAIN_LABEL = {CHAIN_ALPHA: "\u03b1", CHAIN_BETA: "\u03b2"}
_PARTNER_LABEL = {CHAIN_PEPTIDE: "p", CHAIN_MHC: "MHC ", CHAIN_B2M: "\u03b22m "}


def interaction_side(item):
    """The TCR half of an interaction, named: 'CDR3\u03b2 R107'."""
    chain = _CHAIN_LABEL.get(item["chain"], item["chain"])
    region = item.get("region")
    # Without IMGT numbering there is no loop to name, and naming one anyway
    # would put "CDR3" on a piece of framework.
    loop = f"{region}{chain}" if region and region != "framework" else chain
    insertion = item.get("insertion") or ""
    return f"{loop} {item['residue_code']}{item['residue']}{insertion}"


def interaction_partner(item):
    """The other half: 'p5 K' for the peptide, 'MHC 65 Q' for a helix."""
    chain = item["partner_chain"]
    prefix = _PARTNER_LABEL.get(chain, f"{chain} ")
    # Peptide residues are named by position along the chain, as everywhere
    # else here, because a template's peptide is not always numbered from 1.
    number = (item.get("partner_position") if chain == CHAIN_PEPTIDE
              else item["partner_residue"])
    return f"{prefix}{number} {item['partner_code']}"


# The kinds, shortened for a label that has to share an interface with four
# others. The unabbreviated word is what the table prints.
_SHORT_KIND = {"hydrogen bond": "H-bond", "hydrophobic": "packing"}


def interaction_label(item, short=False):
    """The one-line name a key interaction is drawn and tabulated under."""
    kind = (_SHORT_KIND.get(item["kind"], item["kind"]) if short
            else item["kind"])
    separator = " " if short else ", "
    return (f"{interaction_side(item)} \u00b7 {interaction_partner(item)} "
            f"\u2014 {kind}{separator}{item['min_distance']} \u00c5")


def key_interaction_rows(interactions):
    """
    The ranked interactions, as table rows.

    The score's own terms travel with it. A rank produced by weights the reader
    cannot see is a rank they have to take on trust, and these weights are a
    convention rather than a measurement.
    """
    rows = []
    for item in interactions:
        rows.append({
            "TCR": interaction_side(item),
            "Contacts": interaction_partner(item),
            "Type": item["kind"],
            "Closest (\u00c5)": item["min_distance"],
            "Atom contacts": item["atom_contacts"],
            "H-bonds": item["polar_contacts"],
            "Salt bridges": item["salt_bridges"],
            "Peptide residue buried (\u00c5\u00b2)": item["partner_buried_area"],
            "Score": item["score"],
        })
    return rows


def key_interaction_note():
    """How the ranking above a table of key interactions was produced."""
    return (
        f"Ranked by atom contacts, counting a salt bridge as "
        f"{SALT_BRIDGE_WEIGHT:g} and a potential hydrogen bond as "
        f"{HBOND_WEIGHT:g} \u2014 a stated convention, not a fit to data, "
        f"which is why every term of the score is in the table. The score is "
        f"not an energy and not a prediction of what mutating the residue "
        f"would do; it ranks how prominent each pair is *in this model*. "
        f"Buried area is how much of that peptide residue the whole receptor "
        f"covers, so it is context rather than a term \u2014 two TCR residues "
        f"over one peptide residue would each be credited with all of it."
    )


def contact_js(pairs, contact_views=(), theme=DEFAULT_THEME,
               hidden_chains=(), limit=MAX_CONTACT_LINES):
    """
    The 3Dmol calls that draw an interface on top of an already-styled model.

    Nothing is drawn for a chain the viewer is hiding: a contact line to an
    invisible partner is a line into empty space, which reads as a measurement
    of nothing rather than as a hidden component.
    """
    views = set(contact_views or ())
    if not pairs or not views:
        return []
    colors = structure_colors(theme)
    hidden = set(hidden_chains)
    visible = [p for p in pairs
               if p["chain"] not in hidden and p["partner_chain"] not in hidden]

    js = []
    key = (key_interactions(visible, limit=MAX_KEY_INTERACTIONS)
           if "Key interactions" in views else [])
    if "Residues in contact" in views:
        for chain, numbers in contacting_residues(visible).items():
            js.append(
                f"viewer.addStyle({_sel(chain=chain, resi=numbers)}, "
                + json.dumps({"stick": {
                    "color": _residue_style_color(chain, colors),
                    "radius": 0.18}}) + ");")

    # Hydrogen bonds are a subset of the atom contacts, so when both are on the
    # bond is drawn once, thick and in the coarser dash pattern, rather than
    # twice.
    hbonds = [p for p in visible if "polar" in p.get("kinds", ())]
    drawn = []
    if "Atom contacts" in views:
        show_hbonds = "Potential H-bonds" in views
        drawn = [(p, show_hbonds and "polar" in p.get("kinds", ()))
                 for p in visible[:limit]]
    elif "Potential H-bonds" in views:
        drawn = [(p, True) for p in hbonds[:limit]]

    for pair, is_hbond in drawn:
        js.append("viewer.addCylinder(" + json.dumps({
            "start": {"x": pair["start"][0], "y": pair["start"][1],
                      "z": pair["start"][2]},
            "end": {"x": pair["end"][0], "y": pair["end"][1],
                    "z": pair["end"][2]},
            "radius": HBOND_RADIUS if is_hbond else CONTACT_RADIUS,
            "color": _contact_color(pair, colors),
            **_dashes(HBOND_DASH if is_hbond else CONTACT_DASH),
            "fromCap": 1, "toCap": 1,
        }) + ");")

    # Last of the cylinders, so a key interaction is never buried under the
    # thinner contact lines it is made of.
    for rank, item in enumerate(key):
        for chain, resi in ((item["chain"], item["residue"]),
                            (item["partner_chain"], item["partner_residue"])):
            js.append(
                f"viewer.addStyle({_sel(chain=chain, resi=resi)}, "
                + json.dumps({"stick": {
                    "color": _residue_style_color(chain, colors),
                    "radius": 0.22}}) + ");")
        js.append("viewer.addCylinder(" + json.dumps({
            "start": dict(zip("xyz", item["start"])),
            "end": dict(zip("xyz", item["end"])),
            "radius": KEY_RADIUS,
            "color": _contact_color(item, colors),
            **_dashes(KEY_DASH),
            "fromCap": 1, "toCap": 1,
        }) + ");")
        if rank >= MAX_KEY_LABELS:
            continue
        js.append("viewer.addLabel("
                  + json.dumps(interaction_label(item, short=True))
                  + ", " + json.dumps({
                      "position": dict(zip("xyz", item["midpoint"])),
                      "fontSize": 10,
                      "fontColor": _contact_color(item, colors),
                      "backgroundColor": colors["label"],
                      "backgroundOpacity": 0.75,
                      "borderThickness": 0,
                      "inFront": True,
                  }) + ");")

    if "Distances" in views:
        # Key interactions carry their distance in their own label already, so
        # they are not labelled twice; the fallback only matters when the
        # distance layer is on with nothing else.
        labelled = [p for p, is_hbond in drawn if is_hbond] or [
            p for p, _ in drawn]
        for pair in labelled[:MAX_DISTANCE_LABELS]:
            midpoint = {axis: round((a + b) / 2.0, 3) for axis, a, b
                        in zip("xyz", pair["start"], pair["end"])}
            js.append("viewer.addLabel(" + json.dumps(f"{pair['distance']} Å")
                      + ", " + json.dumps({
                          "position": midpoint,
                          "fontSize": 9,
                          "fontColor": _contact_color(pair, colors),
                          "backgroundColor": colors["label"],
                          "backgroundOpacity": 0.65,
                          "borderThickness": 0,
                          "inFront": True,
                      }) + ");")
    return js


def build_viewer_js(style="Cartoon", show_cdrs=True, surface_of="Peptide–MHC",
                    surface_opacity=0.7, hidden_chains=(), spin=False,
                    zoom="Whole complex", theme=DEFAULT_THEME,
                    contacts=(), contact_views=()):
    """
    The 3Dmol calls that draw the scene, one statement per line.

    The CDR loops are coloured separately from the framework because they are
    the part that does the recognising: CDR1 and CDR2 are germline and sit over
    the MHC helices, CDR3 is the junctionally diverse loop that reaches the
    peptide. Colouring the chains uniformly hides exactly the thing the picture
    is for.
    """
    if style not in STRUCTURE_STYLES:
        raise ValueError(f"style must be one of {STRUCTURE_STYLES}")
    colors = structure_colors(theme)
    framework_colors = colors["framework"]
    cdr_colors = colors["cdr"]
    plain_colors = colors["plain"]
    mhc_colors = colors["mhc"]
    peptide_color = colors["peptide"]
    hidden = set(hidden_chains)
    js = []

    for chain, framework in framework_colors.items():
        if chain in hidden:
            js.append(f"viewer.setStyle({_sel(chain=chain)}, {{}});")
            continue
        base = framework if show_cdrs else plain_colors[chain]
        js.append(f"viewer.setStyle({_sel(chain=chain)}, "
                  f"{_chain_style(style, base)});")
        if show_cdrs and style != "Surface":
            # setStyle on the sub-selection replaces the style for those atoms
            # only, so each loop overwrites the framework colour just set.
            for loop, span in IMGT_CDR_SPANS.items():
                js.append(
                    f"viewer.setStyle({_sel(chain=chain, resi=span)}, "
                    f"{_chain_style(style, cdr_colors[chain][loop])});")

    for chain, color in mhc_colors.items():
        js.append(f"viewer.setStyle({_sel(chain=chain)}, "
                  f"{'{}' if chain in hidden else _chain_style(style, color)});")

    # The peptide stays sticks-and-spheres whatever the chosen representation:
    # it is nine residues buried in a groove, and as cartoon or surface it
    # disappears under everything else.
    if CHAIN_PEPTIDE in hidden:
        js.append(f"viewer.setStyle({_sel(chain=CHAIN_PEPTIDE)}, {{}});")
    else:
        js.append(
            f"viewer.setStyle({_sel(chain=CHAIN_PEPTIDE)}, "
            f"{json.dumps({'stick': {'color': peptide_color, 'radius': 0.35}})});")
        js.append(
            f"viewer.addStyle({_sel(chain=CHAIN_PEPTIDE)}, "
            f"{json.dumps({'sphere': {'color': peptide_color, 'radius': 0.5}})});")

    if style in ("Surface", "Cartoon + surface"):
        if surface_of == "TCR":
            targets = [(c, plain_colors[c]) for c in plain_colors]
        elif surface_of == "Everything":
            targets = [(c, plain_colors[c]) for c in plain_colors] + \
                      list(mhc_colors.items())
        else:
            targets = list(mhc_colors.items())
        for chain, color in targets:
            if chain in hidden:
                continue
            opts = json.dumps({"opacity": round(float(surface_opacity), 2),
                               "color": color})
            js.append(f"viewer.addSurface($3Dmol.SurfaceType.VDW, {opts}, "
                      f"{_sel(chain=chain)});")

    # After the chain styles, so the stick overlay on contacting residues is not
    # overwritten by the representation it sits on top of.
    js.extend(contact_js(contacts, contact_views, theme=theme,
                         hidden_chains=hidden_chains))

    if zoom == "TCR–peptide interface":
        interface = json.dumps({"or": [
            {"chain": CHAIN_PEPTIDE},
            {"chain": CHAIN_ALPHA, "resi": IMGT_CDR_SPANS["CDR3"]},
            {"chain": CHAIN_BETA, "resi": IMGT_CDR_SPANS["CDR3"]},
        ]})
        js.append(f"viewer.zoomTo({interface});")
    else:
        js.append("viewer.zoomTo();")

    js.append(f"viewer.spin({'true' if spin else 'false'});")
    js.append("viewer.render();")
    return js


def viewer_html(pdb_data, height=440, theme=DEFAULT_THEME, **view):
    """The full embeddable page for one viewer.

    The canvas is painted from the palette rather than left transparent: the
    viewer is an iframe, so it does not inherit the app's background, and a
    dark canvas on a light page reads as a hole in the layout.
    """
    # The PDB text goes into a JS template literal, so backticks, backslashes
    # and ${...} would otherwise be interpreted rather than shown. Newlines are
    # legal inside a template literal and are left alone.
    escaped = (str(pdb_data).replace("\\", "\\\\")
               .replace("`", "\\`").replace("$", "\\$"))
    colors = structure_colors(theme)
    body = "\n            ".join(build_viewer_js(theme=theme, **view))
    return f"""
    <div id="3dviewer" style="height: {height}px; width: 100%; position: relative; border-radius: 8px; border: 1px solid {colors['border']};"></div>
    <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
        $(document).ready(function() {{
            let element = $('#3dviewer');
            let viewer = $3Dmol.createViewer(element, {{ backgroundColor: '{colors['background']}' }});
            viewer.addModel(`{escaped}`, "pdb");
            {body}
        }});
    </script>
    """


# The order loops are reported in, and the label each gets. Framework is last
# because it is the control: CDR loops are supposed to do the recognising, so
# framework contacts are a signal about the pose rather than about the receptor.
_REGION_ORDER = ("CDR1", "CDR2", "CDR3", "framework")
_CHAIN_SYMBOL = {"alpha": "α", "beta": "β"}


def interface_loop_rows(interface):
    """
    Per-loop peptide contacts, as table rows.

    Loops that touch nothing are listed with zeros rather than omitted. "CDR1α
    does not reach the peptide" is a result; a table that simply lacks the row
    reads as though the loop were not measured.
    """
    loops = interface.get("loops") or {}
    rows = []
    for chain, symbol in _CHAIN_SYMBOL.items():
        for region in _REGION_ORDER:
            tally = loops.get(f"{region}_{chain}", {})
            name = "framework" if region == "framework" else region
            rows.append({
                "Loop": f"{name}{symbol}",
                "Atom contacts": tally.get("atom_contacts", 0),
                "Residues in contact": tally.get("residue_contacts", 0),
                "Potential H-bonds": tally.get("polar_contacts", 0),
                "Hydrophobic": tally.get("hydrophobic_contacts", 0),
                "Salt bridges": tally.get("salt_bridges", 0),
                "Closest (Å)": tally.get("min_distance"),
            })
    return rows


def peptide_footprint_rows(interface):
    """
    Contacts per peptide position, split by chain.

    Indexed by position and residue together ("4G"), because the residue alone
    repeats within a peptide and the position alone hides which residue it is.
    """
    return [{"Peptide residue": f"{p['position']}{p['residue']}",
             "TCR α": p["alpha"], "TCR β": p["beta"]}
            for p in interface.get("per_peptide_residue", [])]


def refined_pose_rows(docking):
    """
    Every refined pose, as table rows, in the order they were tried.

    The unsettled poses stay in. Their energies are not readings of anything —
    a pose that ends with heavy atoms overlapping, or repelling overall, is
    excluded from the comparison — but dropping the row would hide that a
    perturbation was tried and went nowhere, which is part of what the ensemble
    says about the pose.
    """
    rows = []
    for pose in docking.get("poses") or []:
        perturbation = pose.get("perturbation") or {}
        rows.append({
            "Pose": "template" if pose.get("is_template_pose")
                    else f"#{pose['pose']}",
            "Perturbed by": (
                "—" if pose.get("is_template_pose") else
                f"{perturbation.get('translation_A', 0)} Å, "
                f"{perturbation.get('rotation_deg', 0)}°"),
            "Moved (Å)": pose.get("tcr_displacement"),
            "Energy (kcal/mol)": pose.get("interaction_energy"),
            "Clashes": pose.get("steric_clashes"),
            "Settled": "yes" if pose.get("relaxed") else "no",
            "TCR–pMHC contacts": pose.get("tcr_pmhc_contacts"),
        })
    return rows


def footprint_colors(theme=DEFAULT_THEME):
    """Bar colours for the per-position footprint chart, in one appearance.

    Taken from the CDR3 loops of the same palette the viewer is drawn with, so
    a bar and the loop it came from are the same colour in either appearance.
    """
    cdr = structure_colors(theme)["cdr"]
    return [cdr[CHAIN_ALPHA]["CDR3"], cdr[CHAIN_BETA]["CDR3"]]


def _swatch(color, label, border=BORDER):
    return (f"<span style='display:inline-flex;align-items:center;gap:6px;"
            f"margin-right:14px;white-space:nowrap;'>"
            f"<span style='width:12px;height:12px;border-radius:3px;"
            f"background:{color};border:1px solid {border};'></span>{label}</span>")


def legend_html(show_cdrs, with_pmhc, theme=DEFAULT_THEME):
    """Colour key matching whatever the viewer is currently drawing."""
    colors = structure_colors(theme)
    border = colors["border"]
    parts = []
    if show_cdrs:
        for chain, name in ((CHAIN_ALPHA, "α"), (CHAIN_BETA, "β")):
            parts.append(_swatch(colors["framework"][chain],
                                 f"{name} framework", border))
            for loop in IMGT_CDR_SPANS:
                parts.append(_swatch(colors["cdr"][chain][loop],
                                     f"{loop}{name}", border))
    else:
        parts.append(_swatch(colors["plain"][CHAIN_ALPHA], "TCR α", border))
        parts.append(_swatch(colors["plain"][CHAIN_BETA], "TCR β", border))
    if with_pmhc:
        parts.append(_swatch(colors["mhc"][CHAIN_MHC], "MHC heavy chain", border))
        parts.append(_swatch(colors["mhc"][CHAIN_B2M], "β2m", border))
        parts.append(_swatch(colors["peptide"], "peptide (sticks)", border))
    return (f"<div style='display:flex;flex-wrap:wrap;gap:4px 0;"
            f"font-size:0.82rem;line-height:1.9;'>{''.join(parts)}</div>")
