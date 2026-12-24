"""Tests for the PEP 440 solver and the lockfile drift reconciler."""

from __future__ import annotations

import json

import pytest

from repo_ready.lockfile_reconciler_l23_d01 import (
    LockfileError,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
    SpecifierError,
    UnsatisfiableError,
    VersionError,
    normalize_name,
    parse_specifier,
    parse_version,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64


# ---------------------------------------------------------------- versions


def test_version_equality_ignores_trailing_zeros() -> None:
    assert parse_version("1.0") == parse_version("1.0.0")
    assert str(parse_version("v2.0.0")) == "2.0.0"


def test_pre_post_dev_ordering() -> None:
    assert parse_version("1.0.dev1") < parse_version("1.0a1")
    assert parse_version("1.0a1") < parse_version("1.0b1")
    assert parse_version("1.0rc1") < parse_version("1.0")
    assert parse_version("1.0") < parse_version("1.0.post1")
    assert parse_version("1.0.post1") < parse_version("1.1")


def test_epoch_dominates_and_local_sorts_after_public() -> None:
    assert parse_version("1!0.1") > parse_version("9.9")
    assert parse_version("1.0+local") > parse_version("1.0")


def test_version_rejects_empty_and_malformed() -> None:
    with pytest.raises(VersionError):
        parse_version("   ")
    with pytest.raises(VersionError):
        parse_version("")
    with pytest.raises(VersionError):
        parse_version("not-a-version")
    with pytest.raises(VersionError):
        parse_version(3)  # type: ignore[arg-type]


def test_normalize_name_pep503() -> None:
    assert normalize_name("Foo_Bar.baz") == "foo-bar-baz"
    with pytest.raises(ValueError):
        normalize_name("")


# ----------------------------------------------------------- specifiers


def test_compatible_release_three_segments() -> None:
    spec = parse_specifier("~=1.4.5")
    assert spec.contains("1.4.5")
    assert spec.contains("1.4.6")
    assert spec.contains("1.4.99")
    assert not spec.contains("1.4.4")
    assert not spec.contains("1.5.0")


def test_compatible_release_two_segments() -> None:
    spec = parse_specifier("~=1.4")
    assert spec.contains("1.4")
    assert spec.contains("1.9")
    assert not spec.contains("2.0")
    assert not spec.contains("1.3")


def test_compatible_release_needs_two_segments() -> None:
    with pytest.raises(SpecifierError):
        parse_specifier("~=1")


def test_combined_specifier_and_exclusions() -> None:
    spec = parse_specifier(">=1.2, <2.0, !=1.5")
    assert spec.contains("1.2")
    assert spec.contains("1.9.3")
    assert not spec.contains("1.5")
    assert not spec.contains("2.0")
    assert not spec.contains("1.1")


def test_exclusive_upper_bound_skips_prereleases_of_bound() -> None:
    spec = parse_specifier("<2.0")
    assert spec.contains("1.9")
    assert not spec.contains("2.0a1")


def test_inclusive_and_exact_operators() -> None:
    assert parse_specifier("<=3.0").contains("3.0")
    assert not parse_specifier("<=3.0").contains("3.0.1")
    assert parse_specifier(">1.0").contains("1.0.1")
    assert not parse_specifier(">1.0").contains("1.0")
    assert parse_specifier("==1.2").contains("1.2.0")
    assert not parse_specifier("==1.2").contains("1.3")


def test_specifier_rejects_empty_and_malformed() -> None:
    for bad in ["", "   ", ">=1.0,,<2", ">=", "=1.0", "==1.*", ">=abc"]:
        with pytest.raises(SpecifierError):
            parse_specifier(bad)


def test_first_violation_reports_clause() -> None:
    spec = parse_specifier(">=1.0,<2.0")
    assert spec.first_violation(parse_version("2.5")) == "<2.0"
    assert spec.first_violation(parse_version("1.5")) is None


# ------------------------------------------------------------ resolver


def test_resolve_picks_highest_compatible() -> None:
    index = {
        "alpha": {"1.0": {}, "1.5": {}, "2.0": {}},
    }
    result = resolve({"alpha": "<2"}, index)
    assert result.as_strings() == {"alpha": "1.5"}


def test_resolve_transitive_dependencies() -> None:
    index = {
        "app": {"1.0": {"lib": ">=2"}},
        "lib": {"1.0": {}, "2.0": {"core": "~=3.1"}, "3.0": {}},
        "core": {"3.0": {}, "3.1": {}, "3.2": {}},
    }
    result = resolve({"app": "==1.0"}, index).as_strings()
    assert result == {"app": "1.0", "lib": "3.0"}
    pinned = resolve({"lib": "==2.0"}, index).as_strings()
    assert pinned == {"lib": "2.0", "core": "3.2"}


def test_diamond_conflict_backtracks_to_compatible_branch() -> None:
    index = {
        "a": {"2.0": {"c": ">=2"}, "1.0": {"c": ">=1"}},
        "b": {"1.0": {"c": "<2"}},
        "c": {"1.0": {}, "2.0": {}, "3.0": {}},
    }
    result = resolve({"a": ">=1", "b": ">=1"}, index).as_strings()
    assert result == {"a": "1.0", "b": "1.0", "c": "1.0"}


def test_unsatisfiable_diamond_explains_conflict() -> None:
    index = {
        "a": {"1.0": {"c": ">=2"}},
        "b": {"1.0": {"c": "<2"}},
        "c": {"1.0": {}, "2.0": {}, "3.0": {}},
    }
    with pytest.raises(UnsatisfiableError) as excinfo:
        resolve({"a": ">=1", "b": ">=1"}, index)
    message = str(excinfo.value)
    assert "c" in message
    assert "<2" in message or ">=2" in message


def test_missing_package_is_unsatisfiable() -> None:
    with pytest.raises(UnsatisfiableError) as excinfo:
        resolve({"ghost": ">=1"}, {})
    assert "ghost" in str(excinfo.value)


def test_resolve_rejects_malformed_requirement() -> None:
    with pytest.raises(SpecifierError):
        resolve({"alpha": ""}, {"alpha": {"1.0": {}}})


# ------------------------------------------------------------- lockfile


BASELINE_LOCK = """\
# comment line
Requests==2.31.0 --hash={a}
click==8.1.0 --hash={a}
old_pkg==1.0.0 --hash={a}
same==1.0 --hash={a}
""".format(a=HASH_A)

CURRENT_LOCK = """\
requests==2.32.0 --hash={a}
click==7.9.0 --hash={a}
new-pkg==0.1 --hash={a}
same==1.0 --hash={b}
""".format(a=HASH_A, b=HASH_B)


def test_parse_lockfile_normalises_names_and_hashes() -> None:
    pins = parse_lockfile(BASELINE_LOCK)
    assert sorted(pins) == ["click", "old-pkg", "requests", "same"]
    assert pins["requests"].version == "2.31.0"
    assert pins["requests"].hashes == (HASH_A,)


def test_parse_lockfile_continuation_lines() -> None:
    text = "pkg==1.0 \\\n    --hash=" + HASH_A + "\n"
    pins = parse_lockfile(text)
    assert pins["pkg"].hashes == (HASH_A,)


def test_parse_lockfile_rejects_bad_input() -> None:
    with pytest.raises(LockfileError):
        parse_lockfile("pkg>=1.0\n")
    with pytest.raises(LockfileError):
        parse_lockfile("pkg==1.0 --hash=md5\n")
    with pytest.raises(LockfileError):
        parse_lockfile("pkg==1.0\npkg==2.0\n")
    with pytest.raises(LockfileError):
        parse_lockfile("pkg==bogus!!\n")


def test_reconcile_classifies_every_kind() -> None:
    report = reconcile(parse_lockfile(BASELINE_LOCK), parse_lockfile(CURRENT_LOCK))
    by_name = {entry.name: entry for entry in report.entries}
    assert by_name["requests"].kind == "upgraded"
    assert by_name["click"].kind == "downgraded"
    assert by_name["new-pkg"].kind == "added"
    assert by_name["old-pkg"].kind == "removed"
    assert by_name["same"].kind == "hash_mismatch"
    assert "requests" in by_name and by_name["requests"].baseline_version == "2.31.0"
    assert report.counts() == {
        "added": 1,
        "removed": 1,
        "upgraded": 1,
        "downgraded": 1,
        "hash_mismatch": 1,
    }


def test_identical_locks_are_clean() -> None:
    pins = parse_lockfile(BASELINE_LOCK)
    report = reconcile(pins, pins)
    assert report.clean
    assert render_markdown(report) == "# Lockfile drift report\n\nNo drift detected.\n"


def test_hash_mismatch_detected_only_for_same_version() -> None:
    old = parse_lockfile("pkg==1.0 --hash=" + HASH_A + "\n")
    new = parse_lockfile("pkg==1.0 --hash=" + HASH_B + "\n")
    report = reconcile(old, new)
    assert [e.kind for e in report.entries] == ["hash_mismatch"]
    assert report.entries[0].current_version == "1.0"


def test_markdown_report_sorted_and_formatted() -> None:
    report = reconcile(parse_lockfile(BASELINE_LOCK), parse_lockfile(CURRENT_LOCK))
    text = render_markdown(report)
    lines = text.splitlines()
    assert lines[0] == "# Lockfile drift report"
    assert lines[2] == (
        "Summary: added: 1, removed: 1, upgraded: 1, downgraded: 1, hash_mismatch: 1"
    )
    rows = [
        line
        for line in lines
        if line.startswith("| ") and "Package" not in line and "---" not in line
    ]
    names = [row.split("|")[1].strip() for row in rows]
    assert names == sorted(names)
    assert rows[0].startswith("| click | downgraded | 8.1.0 | 7.9.0 |")
    assert any(row.startswith("| old-pkg | removed | 1.0.0 | - |") for row in rows)


def test_json_report_structure_and_order() -> None:
    report = reconcile(parse_lockfile(BASELINE_LOCK), parse_lockfile(CURRENT_LOCK))
    payload = json.loads(render_json(report))
    assert payload["clean"] is False
    names = [entry["name"] for entry in payload["entries"]]
    assert names == sorted(names)
    requests_entry = next(e for e in payload["entries"] if e["name"] == "requests")
    assert requests_entry == {
        "name": "requests",
        "kind": "upgraded",
        "baseline_version": "2.31.0",
        "current_version": "2.32.0",
        "detail": "",
    }
    assert render_json(report) == render_json(report)
