"""The two appearances the app is drawn in, and the CSS that paints them.

Streamlit themes its own widgets from ``.streamlit/config.toml`` — the
``[theme.light]`` and ``[theme.dark]`` sections there follow whichever
appearance the viewer picked in Settings. Everything the project draws itself
(the custom CSS below, the 3Dmol canvas, the legend swatches) is outside that
mechanism and has to be told which appearance is active, which is what these
palettes are for. The two sets of values are kept in step with config.toml by
hand; a mismatch shows up as widgets in one palette on a background from the
other.

Deliberately free of a top-level streamlit import so the palettes can be used
and tested without a script run context.
"""

# Ordering note: the dark palette is the one the app shipped with, so it is
# written first and the light one mirrors it key for key. Every key must exist
# in both — `css` reads them all, and a missing one is a KeyError rather than a
# silently unstyled element.
DARK = {
    "name": "dark",
    "background": "#0E1117",
    "secondary_background": "#1A1C23",
    "border": "#2B313E",
    "primary": "#00D1FF",
    "heading": "#00D1FF",
    "text": "#FAFAFA",
    "body_text": "#E2E2E2",
    "muted_text": "#A9ADC1",
    "code_background": "#262730",
    "code_text": "#00D1FF",
    "button_from": "#00D1FF",
    "button_to": "#0072FF",
    "button_text": "#FFFFFF",
    "button_glow": "rgba(0, 209, 255, 0.4)",
    "card_shadow": "rgba(0, 0, 0, 0.3)",
}

# The light palette is not the dark one inverted: the accent is darkened until
# it carries text on white (#00D1FF on white is unreadable), and the card
# shadow is softened, since a shadow tuned for a dark page reads as dirt on a
# pale one.
LIGHT = {
    "name": "light",
    "background": "#FFFFFF",
    "secondary_background": "#F1F5FA",
    "border": "#D5DEE9",
    "primary": "#0077B6",
    "heading": "#00618F",
    "text": "#12171F",
    "body_text": "#333B47",
    "muted_text": "#5C6675",
    "code_background": "#EDF2F8",
    "code_text": "#0B5C86",
    "button_from": "#00A3D9",
    "button_to": "#0057D9",
    "button_text": "#FFFFFF",
    "button_glow": "rgba(0, 87, 217, 0.25)",
    "card_shadow": "rgba(16, 33, 56, 0.10)",
}

PALETTES = {"dark": DARK, "light": LIGHT}

DEFAULT_THEME = "dark"


def palette(theme=DEFAULT_THEME):
    """The colours for one appearance, falling back to the default one.

    Unknown names fall back rather than raise: the name can come from
    ``st.context.theme``, which is inferred by the browser and is not a value
    this code controls.
    """
    return PALETTES.get(theme, PALETTES[DEFAULT_THEME])


def active_theme():
    """Which appearance the viewer's browser is currently showing.

    Streamlit infers this from the rendered background colour, so it reflects
    the Settings → Appearance choice (including "System") without the app
    having to hold a toggle of its own. Anything unexpected — an older
    streamlit, no script run context — falls back to the default.
    """
    try:
        import streamlit as st

        name = st.context.theme.type
    except Exception:
        return DEFAULT_THEME
    return name if name in PALETTES else DEFAULT_THEME


def _live(key):
    """One colour as a CSS light-dark() pair, light value first."""
    return f"light-dark({LIGHT[key]}, {DARK[key]})"


def _rules(color):
    """The stylesheet body, with `color` resolving each palette key.

    Written once and rendered twice — once with light-dark() pairs, once with
    the flat colours of a single appearance — so the two cannot drift.
    """
    return f"""
    [data-testid="stAppViewContainer"] {{
        background-color: {color('background')} !important;
        color: {color('text')} !important;
    }}
    [data-testid="stSidebar"] {{
        background-color: {color('secondary_background')} !important;
        border-right: 1px solid {color('border')};
    }}
    .stApp {{
        background-color: {color('background')} !important;
    }}
    h1, h2, h3, h4, h5, h6, [data-testid="stHeader"] {{
        color: {color('heading')} !important;
        font-family: 'Outfit', 'Inter', sans-serif;
    }}
    p, span, label, .stText {{
        color: {color('body_text')} !important;
    }}
    .stButton>button {{
        width: 100%;
        border-radius: 8px;
        height: 3.2em;
        background: linear-gradient(135deg, {color('button_from')}, {color('button_to')}) !important;
        color: {color('button_text')} !important;
        font-weight: bold;
        border: none;
        transition: transform 0.2s, box-shadow 0.2s;
    }}
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 4px 15px {color('button_glow')};
        color: {color('button_text')} !important;
    }}
    div[data-testid="metric-container"] {{
        background-color: {color('secondary_background')} !important;
        border: 1px solid {color('border')} !important;
        padding: 20px !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 12px {color('card_shadow')} !important;
    }}
    [data-testid="stMetricValue"] {{
        color: {color('primary')} !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }}
    [data-testid="stMetricLabel"] {{
        color: {color('muted_text')} !important;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 20px;
    }}
    .stTabs [data-baseweb="tab-list"] button {{
        color: {color('muted_text')} !important;
        font-size: 1.1rem;
        border: none;
    }}
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {{
        color: {color('primary')} !important;
        border-bottom: 2px solid {color('primary')} !important;
    }}
    .streamlit-expanderHeader {{
        background-color: {color('secondary_background')} !important;
        color: {color('heading')} !important;
    }}
    code {{
        background-color: {color('code_background')} !important;
        color: {color('code_text')} !important;
    }}
"""


def css(fallback_theme=DEFAULT_THEME):
    """The app's custom stylesheet, carrying both appearances at once.

    Only the parts Streamlit's own theming does not reach are set here:
    headings, the gradient buttons, metric cards, the tab bar, expander
    headers and inline code. Widget internals are left to Streamlit so the
    two stay consistent.

    Every colour is a light-dark() pair rather than one appearance's value,
    because switching appearance does not rerun the script: a sheet written
    for whichever appearance was active at render time would keep painting the
    old one until the next interaction, leaving a dark page under light
    widgets. light-dark() resolves against the `color-scheme` Streamlit sets on
    .stApp, so the page follows the switch immediately — including an explicit
    Light or Dark choice that disagrees with the OS, which a
    prefers-color-scheme media query would get wrong.

    `fallback_theme` is only for browsers without light-dark(), which drop
    those declarations as invalid; they get one appearance, flat.
    """
    return (f"<style>{_rules(_live)}\n"
            f"@supports not (color: light-dark(#000000, #ffffff)) {{"
            f"{_rules(palette(fallback_theme).__getitem__)}}}\n"
            f"</style>\n")
