import json

import pytest

from repo_ready.lockfile_reconciler_l23_b01 import (
    detect_drift,
    normalize_name,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    Resolution,
    ResolutionError,
    compare_versions,
    parse_specifier,
    parse_version,
    resolve,
    satisfies,
)

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


# --- version parsing and ordering -------------------------------------------


def test_trailing_zero_release_segments_are_equal():
    assert compare_versions("1.0", "1.0.0") == 0


def test_pre_post_dev_ordering():
    ordered = ["1.0.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0", "1.0.post1"]
    for lower, higher in zip(ordered, ordered[1:]):
        assert compare_versions(lower, higher) == -1, (lower, higher)


def test_epoch_dominates_release():
    assert compare_versions("1!0.1", "9.9") == 1


def test_numeric_release_compared_as_integers():
    assert compare_versions("1.10", "1.9") == 1


def test_local_label_is_ignored_for_ordering():
    assert compare_versions("1.0+local.1", "1.0") == 0


@pytest.mark.parametrize("bad", ["", "   ", "abc", "1..0", "1.0.x"])
def test_invalid_versions_raise(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


def test_non_string_version_raises():
    with pytest.raises(ValueError):
        parse_version(1.0)


# --- constraint evaluation ----------------------------------------------------


def test_compatible_release_allows_patch_upgrades_only():
    assert satisfies("1.4.5", "~=1.4.2")
    assert satisfies("1.4.2", "~=1.4.2")
    assert not satisfies("1.4.1", "~=1.4.2")
    assert not satisfies("1.5.0", "~=1.4.2")
    assert not satisfies("2.0", "~=1.4.2")


def test_compatible_release_two_segments_allows_minor_upgrades():
    assert satisfies("2.9", "~=2.2")
    assert not satisfies("3.0", "~=2.2")


def test_compatible_release_requires_two_segments():
    with pytest.raises(ValueError):
        parse_specifier("~=1")


def test_combined_clauses_must_all_hold():
    assert satisfies("1.5", ">=1.0,<2")
    assert not satisfies("2.0", ">=1.0,<2")
    assert not satisfies("0.9", ">=1.0,<2")


def test_equality_and_inequality_operators():
    assert satisfies("1.0", "==1.0.0")
    assert not satisfies("1.0", "!=1.0.0")
    assert satisfies("1.1", "!=1.0")
    assert satisfies("1.0", "<=1.0")
    assert not satisfies("1.0", "<1.0")
    assert satisfies("1.1", ">1.0")


def test_wildcard_prefix_match():
    assert satisfies("1.4.7", "==1.4.*")
    assert not satisfies("1.5", "==1.4.*")
    assert satisfies("1.5", "!=1.4.*")


def test_empty_specifier_matches_everything():
    assert parse_specifier("") == ()
    assert satisfies("0.0.1", "")


@pytest.mark.parametrize("bad", ["1.0", ">=", ">=1.0,,<2", "<=1.*", ">=abc"])
def test_malformed_specifiers_raise(bad):
    with pytest.raises(ValueError):
        parse_specifier(bad)


# --- backtracking resolution --------------------------------------------------


def test_selects_highest_compatible_version():
    index = {"a": {"1.0": {}, "2.0": {}, "3.0": {}}}
    result = resolve({"a": ">=1.0,<3"}, index)
    assert result == Resolution(pins={"a": "2.0"})


def test_transitive_dependencies_are_pinned():
    index = {
        "app": {"1.0": {"lib": ">=1.0"}},
        "lib": {"1.0": {"base": "==1.0"}, "2.0": {"base": "==2.0"}},
        "base": {"1.0": {}, "2.0": {}},
    }
    result = resolve({"app": ">=0"}, index)
    assert result.pins == {"app": "1.0", "base": "2.0", "lib": "2.0"}


def test_diamond_conflict_backtracks_to_earlier_choice():
    index = {
        "app": {"1.0": {"lib-a": ">=1.0", "lib-b": ">=1.0"}},
        "lib-a": {"1.0": {}, "2.0": {}},
        "lib-b": {"1.0": {"lib-a": "<2.0"}, "2.0": {"lib-a": "==3.0"}},
    }
    result = resolve({"app": ">=1"}, index)
    assert result.pins == {"app": "1.0", "lib-a": "1.0", "lib-b": "1.0"}


def test_unsatisfiable_requirement_explains_conflict():
    index = {"a": {"1.0": {}, "2.0": {}}}
    with pytest.raises(ResolutionError) as info:
        resolve({"a": ">=3"}, index)
    message = str(info.value)
    assert "no version of a satisfies" in message
    assert "root needs a>=3" in message
    assert "available: 1.0, 2.0" in message


def test_unknown_package_is_unsatisfiable():
    with pytest.raises(ResolutionError) as info:
        resolve({"ghost": ">=0"}, {})
    assert "unknown package ghost" in str(info.value)


def test_empty_requirements_resolve_to_empty_pins():
    assert resolve({}, {}) == Resolution(pins={})


def test_malformed_index_raises():
    with pytest.raises(ValueError):
        resolve({"a": ">=0"}, {"a": {}})
    with pytest.raises(ValueError):
        resolve({"a": ">=0"}, {"a": {"1.0": {"b": "nonsense"}}})


# --- lockfile parsing ---------------------------------------------------------


def test_parse_lockfile_normalises_names_and_hashes():
    text = (
        "# header comment\n"
        "\n"
        f"Foo_Bar==1.0 --hash=sha256:{HASH_A}\n"
        "baz==2.0 \\\n"
        f"    --hash=sha256:{HASH_B}\n"
    )
    entries = parse_lockfile(text)
    assert sorted(entries) == ["baz", "foo-bar"]
    assert entries["foo-bar"].version == "1.0"
    assert entries["foo-bar"].hashes == frozenset({HASH_A})
    assert entries["baz"].hashes == frozenset({HASH_B})


def test_parse_lockfile_empty_text_gives_no_entries():
    assert parse_lockfile("") == {}


@pytest.mark.parametrize(
    "text",
    [
        "foo>=1.0\n",
        "foo==1.0 --index-url https://example.invalid\n",
        f"foo==1.0 --hash=sha256:{'z' * 64}\n",
        "foo==1.0\nFOO==2.0\n",
        "foo==bad!version\n",
    ],
)
def test_malformed_lockfile_lines_raise(text):
    with pytest.raises(ValueError):
        parse_lockfile(text)


def test_normalize_name_rules():
    assert normalize_name("Foo.Bar__baz") == "foo-bar-baz"
    with pytest.raises(ValueError):
        normalize_name("  ")


# --- drift detection ----------------------------------------------------------


BASELINE = (
    "a==1.0\n"
    "b==2.0\n"
    "c==3.0\n"
    f"d==1.0 --hash=sha256:{HASH_A}\n"
    "f==1.9\n"
)
CURRENT = (
    "a==1.1\n"
    "b==1.5\n"
    f"d==1.0 --hash=sha256:{HASH_B}\n"
    "e==1.0\n"
    "f==1.10\n"
)


def test_drift_classifies_every_kind():
    report = detect_drift(BASELINE, CURRENT)
    got = [(e.name, e.kind, e.before, e.after) for e in report.entries]
    assert got == [
        ("a", "upgraded", "1.0", "1.1"),
        ("b", "downgraded", "2.0", "1.5"),
        ("c", "removed", "3.0", None),
        ("d", "hash_mismatch", "1.0", "1.0"),
        ("e", "added", None, "1.0"),
        ("f", "upgraded", "1.9", "1.10"),
    ]
    assert report.by_kind("added")[0].name == "e"
    assert not report.clean


def test_identical_lockfiles_are_clean():
    report = detect_drift(BASELINE, BASELINE)
    assert report.clean
    assert report.entries == ()


def test_detect_drift_accepts_parsed_entries():
    old = parse_lockfile("x==1.0\n")
    new = parse_lockfile("x==0.9\n")
    report = detect_drift(old, new)
    assert [e.kind for e in report.entries] == ["downgraded"]


# --- report rendering ---------------------------------------------------------


def test_markdown_report_exact_output():
    report = detect_drift(BASELINE, CURRENT)
    expected = (
        "# Lockfile drift report\n"
        "\n"
        "| Package | Change | Before | After |\n"
        "| --- | --- | --- | --- |\n"
        "| a | upgraded | 1.0 | 1.1 |\n"
        "| b | downgraded | 2.0 | 1.5 |\n"
        "| c | removed | 3.0 | - |\n"
        "| d | hash_mismatch | 1.0 | 1.0 |\n"
        "| e | added | - | 1.0 |\n"
        "| f | upgraded | 1.9 | 1.10 |\n"
    )
    assert render_markdown(report) == expected


def test_markdown_clean_report():
    report = detect_drift(BASELINE, BASELINE)
    assert render_markdown(report) == "# Lockfile drift report\n\nNo drift detected.\n"


def test_json_report_is_sorted_and_structured():
    report = detect_drift(BASELINE, CURRENT)
    payload = json.loads(render_json(report))
    assert payload["clean"] is False
    names = [entry["name"] for entry in payload["entries"]]
    assert names == sorted(names)
    assert payload["entries"][2] == {
        "name": "c",
        "kind": "removed",
        "before": "3.0",
        "after": None,
    }


def test_json_rendering_is_deterministic():
    report = detect_drift(BASELINE, CURRENT)
    assert render_json(report) == render_json(detect_drift(BASELINE, CURRENT))
