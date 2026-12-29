"""Checks on the two requirements files.

The failures these guard against are both silent. An unpinned dependency
installs whatever is current, which reproduces the code but not the numbers it
produced — a scikit-learn minor release is free to change how a forest splits.
And requirements-ci.txt restates a subset of requirements.txt, so the two can
drift until CI is testing an environment nobody runs.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "requirements.txt"
CI = ROOT / "requirements-ci.txt"

# A requirement line: name, then the pin. Anything else (comment, blank) is not
# matched and not a requirement.
REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$")


def pins(path):
    """{normalised name: version} for one requirements file."""
    found = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = REQUIREMENT.match(line)
        assert match, f"{path.name}: cannot parse {line!r}"
        name, pin = match.groups()
        # PEP 503: compare names case- and separator-insensitively, so
        # ImmuneBuilder and immune-builder are not two packages.
        found[re.sub(r"[-_.]+", "-", name).lower()] = pin
    return found


def test_every_dependency_is_pinned_exactly():
    """A range, or a bare name, is what makes a rerun irreproducible."""
    for path in (FULL, CI):
        for name, pin in pins(path).items():
            assert pin.startswith("=="), (
                f"{path.name}: {name} is pinned as {pin!r}; use ==")
            assert not pin[2:].strip().endswith("*"), (
                f"{path.name}: {name} uses a wildcard pin {pin!r}")


def test_ci_is_a_subset_of_the_full_environment():
    """CI installing a package the real environment does not have would test
    something nobody runs."""
    full, ci = pins(FULL), pins(CI)
    extra = set(ci) - set(full)
    assert not extra, (
        f"in requirements-ci.txt but not requirements.txt: {sorted(extra)}")


def test_ci_pins_the_same_versions_as_the_full_environment():
    """The drift this file exists for: CI passing on a version the app is not
    installed with."""
    full, ci = pins(FULL), pins(CI)
    disagree = {name: (ci[name], full[name])
                for name in ci if ci[name] != full[name]}
    assert not disagree, (
        "requirements-ci.txt disagrees with requirements.txt "
        f"(ci, full): {disagree}")


def test_ci_carries_what_the_suite_cannot_skip_without():
    """anarci and pytest are not optional: src/germline.py has no fallback for
    a missing germline table, so without anarci those tests fail rather than
    skip, and CI would report an error that says nothing about the change."""
    ci = pins(CI)
    for name in ("anarci", "pytest", "pandas", "numpy", "scikit-learn"):
        assert name in ci, f"requirements-ci.txt is missing {name}"
