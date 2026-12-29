"""Checks on the two appearances the app is drawn in.

The failure these guard against is silent: a palette that is missing a key or
that has drifted from .streamlit/config.toml renders as widgets in one
appearance sitting on a background from the other, which nothing raises on.
"""
import re
import tomllib
from pathlib import Path

import pytest

from src.theme import DEFAULT_THEME, PALETTES, active_theme, css, palette

CONFIG = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"

# The palette keys that config.toml also carries, and the name each has there.
SHARED_WITH_CONFIG = {
    "primary": "primaryColor",
    "background": "backgroundColor",
    "secondary_background": "secondaryBackgroundColor",
    "text": "textColor",
}


def test_both_appearances_define_the_same_colours():
    """css() reads every key, so one missing from a palette is a KeyError at
    render time rather than a missing style."""
    keys = [set(p) for p in PALETTES.values()]
    assert all(k == keys[0] for k in keys)
    assert {"light", "dark"} == set(PALETTES)


def test_the_stylesheet_carries_both_appearances_at_once():
    """Switching appearance does not rerun the script, so a sheet written for
    one of them would keep painting the old colours under the new widgets."""
    sheet = css()
    # Everything before the @supports guard, whose own light-dark() is a
    # feature probe rather than a colour.
    live = sheet[:sheet.index("@supports")]
    pairs = re.findall(r"light-dark\(\s*(#[0-9A-Fa-f]{6})\s*,\s*(#[0-9A-Fa-f]{6})\s*\)",
                       live)
    assert pairs
    # No colour is left flat: a hex outside a pair is one appearance leaking
    # into the other.
    assert not re.findall(r"#[0-9A-Fa-f]{6}",
                          re.sub(r"light-dark\([^)]*\)", "", live))

    light = {v.lower() for v in PALETTES["light"].values() if v.startswith("#")}
    dark = {v.lower() for v in PALETTES["dark"].values() if v.startswith("#")}
    for light_value, dark_value in pairs:
        # Light first, dark second — the order light-dark() defines. Reversed,
        # every colour would be exactly wrong and nothing would raise.
        assert light_value.lower() in light
        assert dark_value.lower() in dark


@pytest.mark.parametrize("theme", sorted(PALETTES))
def test_browsers_without_light_dark_get_one_whole_appearance(theme):
    """The fallback is what a browser that drops light-dark() as invalid is
    left with, so it may not mix the two palettes."""
    sheet = css(theme)
    guard = "@supports not (color: light-dark(#000000, #ffffff))"
    assert guard in sheet

    fallback = sheet[sheet.index(guard) + len(guard):]
    mine = {v.lower() for v in PALETTES[theme].values() if v.startswith("#")}
    used = {m.lower() for m in re.findall(r"#[0-9A-Fa-f]{6}\b", fallback)}
    assert used - {"#000000", "#ffffff"} <= mine


def test_the_stylesheet_is_one_style_element():
    assert css().count("<style>") == 1 and css().count("</style>") == 1


def test_config_and_palettes_agree():
    """Streamlit themes its widgets from config.toml and the app paints the
    rest from these palettes; the two are only consistent if they match."""
    with CONFIG.open("rb") as fh:
        theme_config = tomllib.load(fh)["theme"]

    for name, colors in PALETTES.items():
        section = theme_config[name]
        for key, config_key in SHARED_WITH_CONFIG.items():
            assert section[config_key].lower() == colors[key].lower(), \
                f"{name}.{config_key} does not match palette[{key!r}]"


def test_config_does_not_pin_one_appearance():
    """Colours in the bare [theme] section override both, which would make the
    Appearance menu a no-op."""
    with CONFIG.open("rb") as fh:
        theme_config = tomllib.load(fh)["theme"]

    pinned = set(theme_config) & set(SHARED_WITH_CONFIG.values())
    assert not pinned, f"[theme] pins {sorted(pinned)} for every appearance"


def test_an_unknown_appearance_falls_back_rather_than_raising():
    """The name is inferred from the browser, so it is not a value this code
    can guarantee."""
    assert palette("solarized") is PALETTES[DEFAULT_THEME]
    assert palette(None) is PALETTES[DEFAULT_THEME]


def test_the_active_appearance_is_always_one_that_exists():
    """Outside a script run there is no context to read; the app still has to
    render."""
    assert active_theme() in PALETTES
