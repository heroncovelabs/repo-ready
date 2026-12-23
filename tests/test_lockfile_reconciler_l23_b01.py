"""Tests for the PEP 440 solver and the lockfile drift reconciler."""

from __future__ import annotations

import json

import pytest

from repo_ready.lockfile_reconciler_l23_b01 import (
    LockfileError,
    LockPin,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    InvalidSpecifierError,
    InvalidVersionError,
    PackageRelease,
    ResolutionError,
    Specifier,
    SpecifierSet,
    parse_version,
    resolve,
)

HASH_A = "a" * 64
HASH_B = "b" * 64


def _v(text: str) -> str:
    return str(parse_version(text))


# --- version parsing and ordering -------------------------------------------


def test_version_ordering_pre_post_dev() -> None:
    ordered = ["1.0.dev1", "1.0a1", "1.0b1", "1.0rc1", "1.0", "1.0.post1", "1.1"]
    versions = [parse_version(t) for t in ordered]
    assert versions == sorted(versions)
    assert parse_version("1.0") == parse_version("1.0.0")


def test_version_epoch_dominates_and_local_sorts_after() -> None:
    assert parse_version("1!0.1") > parse_version("99.0")
    assert parse_version("1.0+local") > parse_version("1.0")


def test_version_accepts_prefix_v_and_normalises_spelling() -> None:
    assert _v("v1.2-beta.3") == "1.2b3"
    assert _v("1.0-1") == "1.0.post1"


@pytest.mark.parametrize("bad", ["", "   ", "abc", "1..2", "1.0.x", None, 3])
def test_invalid_versions_raise(bad: object) -> None:
    with pytest.raises(InvalidVersionError):
        parse_version(bad)  # type: ignore[arg-type]


# --- specifiers ---------------------------------------------------------------


def test_compatible_release_operator() -> None:
    spec = Specifier.parse("~=1.4.2")
    assert spec.contains("1.4.2")
    assert spec.contains("1.4.9")
    assert not spec.contains("1.5.0")
    assert not spec.contains("1.4.1")


def test_compatible_release_two_segments() -> None:
    spec = Specifier.parse("~=2.2")
    assert spec.contains("2.9")
    assert not spec.contains("3.0")
    assert not spec.contains("2.1")


def test_compatible_release_requires_two_segments() -> None:
    with pytest.raises(InvalidSpecifierError):
        Specifier.parse("~=1")


def test_basic_comparison_operators() -> None:
    assert Specifier.parse("==1.0").contains("1.0.0")
    assert Specifier.parse("!=1.0").contains("1.0.1")
    assert not Specifier.parse("!=1.0").contains("1.0")
    assert Specifier.parse(">=2.0").contains("2.0")
    assert not Specifier.parse(">2.0").contains("2.0")
    assert Specifier.parse("<=2.0").contains("2.0")
    assert not Specifier.parse("<2.0").contains("2.0")


def test_exclusive_bounds_exclude_matching_pre_and_post_releases() -> None:
    assert not Specifier.parse(">1.0").contains("1.0.post1")
    assert Specifier.parse(">1.0").contains("1.0.1")
    assert not Specifier.parse("<2.0").contains("2.0rc1")
    assert Specifier.parse("<2.0").contains("1.9")


def test_wildcard_prefix_match() -> None:
    assert Specifier.parse("==3.1.*").contains("3.1.7")
    assert not Specifier.parse("==3.1.*").contains("3.2.0")
    assert Specifier.parse("!=3.1.*").contains("3.2.0")


def test_specifier_set_requires_all_clauses() -> None:
    spec = SpecifierSet.parse(">=1.2, <2.0")
    assert spec.contains("1.5")
    assert not spec.contains("2.0")
    assert not spec.contains("1.1")
    assert SpecifierSet.parse("").contains("0.0.1")


@pytest.mark.parametrize("bad", ["1.0", "=>1.0", ">=", ">=1.0,,<2", "~=1.0.*"])
def test_malformed_specifiers_raise(bad: str) -> None:
    with pytest.raises(InvalidSpecifierError):
        SpecifierSet.parse(bad)


# --- resolution ---------------------------------------------------------------


def _release(name: str, version: str, **requires: str) -> PackageRelease:
    return PackageRelease(name=name, version=version, requires=requires)


def test_resolve_picks_highest_compatible_version() -> None:
    index = [
        _release("alpha", "1.0"),
        _release("alpha", "1.5"),
        _release("alpha", "2.0"),
    ]
    result = resolve({"alpha": "~=1.0"}, index)
    assert result == {"alpha": parse_version("1.5")}


def test_resolve_transitive_dependencies_sorted_by_name() -> None:
    index = [
        _release("app", "1.0", Lib_Core=">=2.0"),
        _release("lib-core", "2.0", helper=">=1"),
        _release("lib-core", "1.0"),
        _release("helper", "1.3"),
    ]
    result = resolve({"app": ""}, index)
    assert list(result) == ["app", "helper", "lib-core"]
    assert result["lib-core"] == parse_version("2.0")
    assert result["helper"] == parse_version("1.3")


def test_diamond_conflict_backtracks_to_compatible_version() -> None:
    # left 2.0 needs base<1.2 and right 1.0 needs base>=1.3, so left 2.0 can
    # never coexist with right 1.0. The resolver must back off to left 1.0,
    # which accepts base 1.5 (highest base that right 1.0 also accepts).
    index = [
        _release("left", "2.0", base="<1.2"),
        _release("left", "1.0", base="<3"),
        _release("right", "1.0", base=">=1.3"),
        _release("base", "1.5"),
        _release("base", "1.0"),
    ]
    result = resolve({"left": "", "right": ""}, index)
    assert result == {
        "base": parse_version("1.5"),
        "left": parse_version("1.0"),
        "right": parse_version("1.0"),
    }


def test_unsatisfiable_constraints_explain_conflict() -> None:
    index = [
        _release("left", "1.0", base="==1.0"),
        _release("right", "1.0", base="==2.0"),
        _release("base", "1.0"),
        _release("base", "2.0"),
    ]
    with pytest.raises(ResolutionError) as info:
        resolve({"left": "", "right": ""}, index)
    message = str(info.value)
    assert "base" in message
    assert "unsatisfiable" in message


def test_missing_package_is_unsatisfiable() -> None:
    with pytest.raises(ResolutionError, match="no release of ghost"):
        resolve({"ghost": ">=1"}, [_release("other", "1.0")])


def test_resolve_rejects_non_mapping_requirements() -> None:
    with pytest.raises(ValueError):
        resolve(["alpha"], [])  # type: ignore[arg-type]


# --- lockfile parsing and drift ----------------------------------------------

LOCK_TEXT = f"""\
# comment line
Alpha_Pkg==1.0.0 --hash=sha256:{HASH_A}

beta==2.0 \\
    --hash=sha256:{HASH_B}
gamma==3.1 --hash=sha256:{HASH_A}
"""


def test_parse_lockfile_normalises_and_reads_hashes() -> None:
    pins = parse_lockfile(LOCK_TEXT)
    assert list(pins) == ["alpha-pkg", "beta", "gamma"]
    assert pins["beta"] == LockPin("beta", "2.0", (HASH_B,))
    assert pins["alpha-pkg"].hashes == (HASH_A,)


@pytest.mark.parametrize(
    "text",
    [
        "pkg>=1.0",
        "pkg==1.0 --hash=md5:abc",
        "pkg==notaversion",
        f"pkg==1.0 --hash=sha256:{HASH_A}\npkg==1.0",
    ],
)
def test_parse_lockfile_rejects_malformed_input(text: str) -> None:
    with pytest.raises(LockfileError):
        parse_lockfile(text)


def test_parse_lockfile_empty_text_gives_no_pins() -> None:
    assert parse_lockfile("") == {}
    assert parse_lockfile("# only comments\n\n") == {}


def test_detect_drift_classifies_every_kind() -> None:
    locked = {
        "down": LockPin("down", "2.0"),
        "gone": LockPin("gone", "1.0"),
        "same": LockPin("same", "1.0", (HASH_A,)),
        "up": LockPin("up", "1.0"),
    }
    current = {
        "down": LockPin("down", "1.5"),
        "fresh": LockPin("fresh", "0.1"),
        "same": LockPin("same", "1.0", (HASH_B,)),
        "up": LockPin("up", "1.1"),
    }
    report = detect_drift(locked, current)
    kinds = {e.name: e.kind for e in report.entries}
    assert kinds == {
        "down": "downgraded",
        "fresh": "added",
        "gone": "removed",
        "same": "hash_mismatch",
        "up": "upgraded",
    }
    assert [e.name for e in report.entries] == sorted(kinds)
    assert report.by_kind("hash_mismatch")[0].old_hashes == (HASH_A,)
    assert report.by_kind("hash_mismatch")[0].new_hashes == (HASH_B,)


def test_detect_drift_identical_pins_are_clean() -> None:
    locked = {"pkg": LockPin("pkg", "1.0", (HASH_A,))}
    current = {"pkg": LockPin("pkg", "1.0", (HASH_A,))}
    assert detect_drift(locked, current).is_clean


def test_by_kind_rejects_unknown_kind() -> None:
    with pytest.raises(LockfileError):
        detect_drift({}, {}).by_kind("renamed")


# --- report rendering ---------------------------------------------------------


def test_render_markdown_clean_report() -> None:
    text = render_markdown(detect_drift({}, {}))
    assert text == "# Lockfile drift report\n\nNo drift detected.\n"


def test_render_markdown_table_sorted_by_name() -> None:
    locked = {"zeta": LockPin("zeta", "1.0"), "alpha": LockPin("alpha", "1.0")}
    current = {"zeta": LockPin("zeta", "2.0")}
    text = render_markdown(detect_drift(locked, current))
    rows = text.splitlines()[-2:]
    assert rows == [
        "| alpha | removed | 1.0 | - | - -> - |",
        "| zeta | upgraded | 1.0 | 2.0 | - -> - |",
    ]


def test_render_json_is_deterministic_and_sorted() -> None:
    locked = {"b": LockPin("b", "1.0", (HASH_A,))}
    current = {"a": LockPin("a", "0.5")}
    text = render_json(detect_drift(locked, current))
    assert text == render_json(detect_drift(locked, current))
    payload = json.loads(text)
    assert payload["clean"] is False
    assert [e["name"] for e in payload["entries"]] == ["a", "b"]
    assert payload["entries"][0] == {
        "name": "a",
        "kind": "added",
        "old_version": None,
        "new_version": "0.5",
        "old_hashes": [],
        "new_hashes": [],
    }
    assert payload["entries"][1]["kind"] == "removed"
    assert payload["entries"][1]["old_hashes"] == [HASH_A]
