"""Tests for the PEP 440 solver and the lockfile drift reconciler."""

from __future__ import annotations

import json

import pytest

from repo_ready.lockfile_reconciler_l23_c01 import (
    LockPin,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    Specifier,
    UnsatisfiableError,
    normalize_name,
    parse_version,
    resolve,
)


# ---------------------------------------------------------------------------
# Version parsing and ordering
# ---------------------------------------------------------------------------


def test_trailing_zero_release_is_equal() -> None:
    assert parse_version("1.0") == parse_version("1.0.0")
    assert not parse_version("1.0") < parse_version("1.0.0")


def test_pep440_ordering_of_suffixes() -> None:
    texts = ["1.0.post1", "1.0", "1.0a1", "1.0.dev1", "1.0rc1", "1.0a2"]
    ordered = sorted(parse_version(text) for text in texts)
    assert [str(v) for v in ordered] == ["1.0.dev1", "1.0a1", "1.0a2", "1.0rc1", "1.0", "1.0.post1"]


def test_epoch_dominates_release() -> None:
    assert parse_version("1!1.0") > parse_version("2.0")


def test_parse_version_accepts_surrounding_whitespace() -> None:
    assert str(parse_version("  2.1  ")) == "2.1"


@pytest.mark.parametrize("bad", ["", "   ", "1.x", "abc", "1..2"])
def test_parse_version_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_version(bad)


def test_parse_version_rejects_non_string() -> None:
    with pytest.raises(ValueError):
        parse_version(1.0)


def test_normalize_name_follows_pep503() -> None:
    assert normalize_name("Foo_Bar.baz") == "foo-bar-baz"


def test_normalize_name_rejects_empty() -> None:
    with pytest.raises(ValueError):
        normalize_name("")


# ---------------------------------------------------------------------------
# Specifiers, including compatible release (~=)
# ---------------------------------------------------------------------------


def test_compatible_release_three_components() -> None:
    spec = Specifier("~=1.4.5")
    assert spec.contains("1.4.5")
    assert spec.contains("1.4.9")
    assert not spec.contains("1.4.4")
    assert not spec.contains("1.5.0")


def test_compatible_release_two_components() -> None:
    spec = Specifier("~=1.4")
    assert spec.contains("1.9")
    assert not spec.contains("2.0")
    assert not spec.contains("1.3")


def test_range_and_exclusion_clauses() -> None:
    spec = Specifier(">=1.0,<2.0,!=1.5")
    assert spec.contains("1.0")
    assert spec.contains("1.6")
    assert not spec.contains("1.5")
    assert not spec.contains("2.0")


def test_strict_inequalities_exclude_boundary() -> None:
    assert not Specifier(">1.0").contains("1.0")
    assert not Specifier("<1.0").contains("1.0")
    assert Specifier("<=1.0").contains("1.0")


def test_wildcard_equality() -> None:
    assert Specifier("==1.*").contains("1.5")
    assert not Specifier("==1.*").contains("2.0")
    assert not Specifier("!=1.*").contains("1.5")


def test_empty_specifier_matches_everything() -> None:
    assert Specifier("").contains("0.0.1")


@pytest.mark.parametrize("bad", ["1.0", ">=1,,<2", ">=1,", "===1.0", "~=1", ">=1.*"])
def test_specifier_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError):
        Specifier(bad)


# ---------------------------------------------------------------------------
# Backtracking resolution
# ---------------------------------------------------------------------------


def test_resolve_picks_highest_compatible_version() -> None:
    index = {"a": {"1.0": {}, "1.5": {}, "2.0": {}}}
    assert resolve({"a": ">=1,<2"}, index) == {"a": "1.5"}


def test_resolve_follows_transitive_dependencies() -> None:
    index = {
        "a": {"1.0": {"b": ">=2"}},
        "b": {"1.0": {}, "2.0": {}},
    }
    assert resolve({"a": ""}, index) == {"a": "1.0", "b": "2.0"}


def test_diamond_conflict_backtracks_to_older_version() -> None:
    index = {
        "a": {"2.0": {"c": ">=2"}, "1.0": {"c": ">=1"}},
        "b": {"1.0": {"c": "<2"}},
        "c": {"1.0": {}, "2.0": {}},
    }
    assert resolve({"a": "", "b": ""}, index) == {"a": "1.0", "b": "1.0", "c": "1.0"}


def test_unsatisfiable_raises_with_explanation() -> None:
    index = {
        "a": {"1.0": {"c": ">=2"}},
        "b": {"1.0": {}},
        "c": {"1.0": {}},
    }
    with pytest.raises(UnsatisfiableError) as excinfo:
        resolve({"a": ">=1", "b": ""}, index)
    message = str(excinfo.value)
    assert "'c'" in message
    assert "a==1.0" in message


def test_missing_index_entry_is_unsatisfiable() -> None:
    with pytest.raises(UnsatisfiableError, match="no index entry for 'ghost'"):
        resolve({"ghost": ""}, {})


def test_resolve_rejects_non_mapping_requirements() -> None:
    with pytest.raises(ValueError):
        resolve(["a"], {})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Lockfile parsing
# ---------------------------------------------------------------------------


def test_parse_lockfile_reads_hashes_and_normalises_names() -> None:
    text = "\n".join(
        [
            "# header comment",
            "",
            "Flask_App==2.0.0 --hash=sha256:AA11",
            "requests==2.31.0 \\",
            "    --hash=sha256:bb22 --hash=sha256:aa00",
        ]
    )
    pins = parse_lockfile(text)
    assert pins["flask-app"] == LockPin("flask-app", "2.0.0", ("sha256:aa11",))
    assert pins["requests"] == LockPin("requests", "2.31.0", ("sha256:aa00", "sha256:bb22"))


def test_parse_lockfile_empty_text_gives_no_pins() -> None:
    assert parse_lockfile("") == {}
    assert parse_lockfile("# only comments\n\n") == {}


@pytest.mark.parametrize(
    "text",
    [
        "requests 2.31.0",
        "requests==",
        "requests==2.31.0\nRequests==2.31.0",
        "requests==2.31.0 garbage",
        "requests==not.a.version",
    ],
)
def test_parse_lockfile_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        parse_lockfile(text)


def test_parse_lockfile_rejects_non_string() -> None:
    with pytest.raises(ValueError):
        parse_lockfile(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Drift classification and report rendering
# ---------------------------------------------------------------------------

BASELINE_TEXT = "\n".join(
    [
        "flask_app==2.0.0 --hash=sha256:aa11",
        "requests==2.31.0 --hash=sha256:bb22",
        "six==1.16.0 --hash=sha256:cc33",
        "legacy-tool==0.9 --hash=sha256:dd44",
        "click==8.1.0 --hash=sha256:ee55",
        "pyyaml==6.0 --hash=sha256:ff66",
    ]
)
CURRENT_TEXT = "\n".join(
    [
        "flask-app==2.1.0 --hash=sha256:aa11",
        "requests==2.31.0 --hash=sha256:bb99",
        "six==1.15.0 --hash=sha256:cc33",
        "new_pkg==1.0 --hash=sha256:0011",
        "click==8.1.0 --hash=sha256:ee55",
        "pyyaml==6.0 --hash=sha256:ff66",
    ]
)


def _report():
    return reconcile(parse_lockfile(BASELINE_TEXT), parse_lockfile(CURRENT_TEXT))


def test_reconcile_classifies_every_category_sorted_by_name() -> None:
    report = _report()
    summary = [(e.name, e.category, e.old_version, e.new_version) for e in report.entries]
    assert summary == [
        ("flask-app", "upgraded", "2.0.0", "2.1.0"),
        ("legacy-tool", "removed", "0.9", None),
        ("new-pkg", "added", None, "1.0"),
        ("requests", "hash_mismatched", "2.31.0", "2.31.0"),
        ("six", "downgraded", "1.16.0", "1.15.0"),
    ]
    assert report.unchanged == 2
    assert report.has_drift


def test_hash_mismatch_keeps_hash_sets() -> None:
    entry = reconcile(parse_lockfile(BASELINE_TEXT), parse_lockfile(CURRENT_TEXT)).by_category(
        "hash_mismatched"
    )[0]
    assert entry.old_hashes == ("sha256:bb22",)
    assert entry.new_hashes == ("sha256:bb99",)


def test_identical_lockfiles_have_no_drift() -> None:
    pins = parse_lockfile(BASELINE_TEXT)
    report = reconcile(pins, pins)
    assert report.entries == ()
    assert report.unchanged == 6
    assert not report.has_drift


def test_by_category_rejects_unknown_category() -> None:
    with pytest.raises(ValueError):
        _report().by_category("renamed")


def test_markdown_report_lists_sections() -> None:
    markdown = render_markdown(_report())
    assert markdown.startswith("# Lockfile drift report\n")
    assert "Unchanged pins: 2" in markdown
    assert "## Upgraded (1)" in markdown
    assert "| flask-app | 2.0.0 | 2.1.0 |" in markdown
    assert "| legacy-tool | 0.9 | - |" in markdown
    assert "| new-pkg | - | 1.0 |" in markdown
    assert markdown.index("## Added") < markdown.index("## Removed") < markdown.index("## Upgraded")


def test_markdown_report_without_drift() -> None:
    pins = parse_lockfile(BASELINE_TEXT)
    assert render_markdown(reconcile(pins, pins)) == (
        "# Lockfile drift report\n\nNo drift detected (6 pins unchanged).\n"
    )


def test_json_report_is_sorted_and_complete() -> None:
    payload = json.loads(render_json(_report()))
    assert payload["has_drift"] is True
    assert payload["unchanged"] == 2
    assert [entry["name"] for entry in payload["entries"]] == [
        "flask-app",
        "legacy-tool",
        "new-pkg",
        "requests",
        "six",
    ]
    assert payload["entries"][1] == {
        "name": "legacy-tool",
        "category": "removed",
        "old_version": "0.9",
        "new_version": None,
        "old_hashes": ["sha256:dd44"],
        "new_hashes": [],
    }


def test_json_rendering_is_deterministic() -> None:
    assert render_json(_report()) == render_json(_report())
