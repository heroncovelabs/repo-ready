"""Deterministic unit tests for repo_ready.d30a_semver_bump_044."""

from __future__ import annotations

import pytest

from repo_ready.d30a_semver_bump_044 import (
    BumpReport,
    CommitTitle,
    SemVer,
    analyze_titles,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
)


# --- parse_version -------------------------------------------------------

def test_parse_version_plain() -> None:
    v = parse_version("1.2.3")
    assert (v.major, v.minor, v.patch) == (1, 2, 3)
    assert v.prerelease == () and v.build == ()
    assert str(v) == "1.2.3"


def test_parse_version_prerelease_and_build() -> None:
    v = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
    assert v.prerelease == ("alpha", "1")
    assert v.build == ("exp", "sha", "5114f85")
    assert v.core == "1.0.0"
    assert str(v) == "1.0.0-alpha.1+exp.sha.5114f85"


def test_parse_version_zero_and_large_boundary() -> None:
    assert parse_version("0.0.0").core == "0.0.0"
    big = str(10**30)
    assert parse_version(f"{big}.0.0").major == 10**30


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "v1.2.3", " 1.2.3", "1.2.3 ",
     "1.2.3-", "1.2.3-01", "1.2.3-a..b", "1.2.3+", "1.2.3+a..b", "1.2.3-a_b", "-1.2.3"],
)
def test_parse_version_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 1, 1.0, b"1.0.0", ["1.0.0"]])
def test_parse_version_rejects_non_string(value: object) -> None:
    with pytest.raises(TypeError):
        parse_version(value)  # type: ignore[arg-type]


# --- SemVer validation ---------------------------------------------------

def test_semver_rejects_bool_and_negative_fields() -> None:
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SemVer(1, 1.0, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemVer(-1, 0, 0)


def test_semver_rejects_bad_identifier_tuples() -> None:
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, build=(1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, prerelease=("",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, prerelease=("01",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, build=("a b",))


# --- parse_commit_title --------------------------------------------------

def test_parse_commit_title_full_header() -> None:
    t = parse_commit_title("Feat(API)!:  add export  ")
    assert t == CommitTitle(type="feat", description="add export", scope="API", breaking=True)


def test_parse_commit_title_blank_scope_is_none() -> None:
    assert parse_commit_title("fix( ): patch").scope is None


@pytest.mark.parametrize("title", ["", "   ", "feat add x", "feat:", "feat: ", "(scope): x",
                                   "1feat: x", "feat(a: x", "feat: x\ny", "feat!!: x"])
def test_parse_commit_title_rejects_malformed(title: str) -> None:
    with pytest.raises(ValueError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_commit_title(b"feat: x")  # type: ignore[arg-type]


# --- CommitTitle validation ----------------------------------------------

def test_commit_title_rejects_uppercase_type() -> None:
    with pytest.raises(ValueError):
        CommitTitle(type="Feat", description="x")


def test_commit_title_rejects_padded_description() -> None:
    with pytest.raises(ValueError):
        CommitTitle(type="feat", description=" x")


def test_commit_title_rejects_wrong_field_types() -> None:
    with pytest.raises(TypeError):
        CommitTitle(type=1, description="x")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CommitTitle(type="feat", description="x", scope=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CommitTitle(type="feat", description="x", breaking=1)  # type: ignore[arg-type]


def test_commit_title_bump_mapping() -> None:
    assert CommitTitle("feat", "x").bump == "minor"
    assert CommitTitle("fix", "x").bump == "patch"
    assert CommitTitle("perf", "x").bump == "patch"
    assert CommitTitle("revert", "x").bump == "patch"
    assert CommitTitle("docs", "x").bump == "none"
    assert CommitTitle("chore", "x", breaking=True).bump == "major"


# --- analyze_titles / determine_bump -------------------------------------

def test_empty_input_gives_none() -> None:
    report = analyze_titles([])
    assert report == BumpReport(bump="none")
    assert determine_bump(iter(())) == "none"


def test_highest_bump_wins() -> None:
    assert determine_bump(["fix: a", "feat: b"]) == "minor"
    assert determine_bump(["fix: a", "feat!: b", "feat: c"]) == "major"
    assert determine_bump(["docs: a", "fix: b"]) == "patch"


def test_non_bumping_types_are_neither_counted_nor_ignored() -> None:
    report = analyze_titles(["docs: readme", "chore: deps"])
    assert report.bump == "none"
    assert report.counted == ()
    assert report.ignored == ()


def test_malformed_strings_are_ignored_in_input_order() -> None:
    report = analyze_titles(["wip", "fix: a", "Merge branch x", "feat: b"])
    assert report.bump == "minor"
    assert report.ignored == ("wip", "Merge branch x")
    assert [t.description for t in report.counted] == ["a", "b"]


def test_commit_title_objects_are_accepted() -> None:
    assert determine_bump([CommitTitle("feat", "x", breaking=True)]) == "major"


def test_analyze_titles_rejects_wrong_item_type() -> None:
    with pytest.raises(TypeError):
        analyze_titles(["fix: a", 3])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        analyze_titles([["feat: a"]])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        analyze_titles([None])  # type: ignore[list-item]


def test_analyze_titles_rejects_bad_container() -> None:
    with pytest.raises(TypeError):
        analyze_titles("feat: a")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        analyze_titles(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        analyze_titles(42)  # type: ignore[arg-type]


def test_result_is_independent_of_order() -> None:
    titles = ["fix: a", "feat!: b", "docs: c", "feat: d"]
    expected = determine_bump(titles)
    assert determine_bump(list(reversed(titles))) == expected == "major"


# --- next_version: releases ----------------------------------------------

@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["perf: a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["feat!: a"], "2.0.0"),
        ("0.1.0", ["feat!: a"], "1.0.0"),
        ("0.1.0", ["fix: a"], "0.1.1"),
        ("1.2.3", [], "1.2.3"),
        ("1.2.3", ["docs: a"], "1.2.3"),
        ("1.2.3", ["junk"], "1.2.3"),
        ("1.2.9", ["fix: a"], "1.2.10"),
        ("1.2.3+build.9", ["fix: a"], "1.2.4"),
        ("1.2.3+build.9", [], "1.2.3"),
        ("9.9.9", ["feat!: a"], "10.0.0"),
    ],
)
def test_next_version_release_bumps(current: str, titles: list[str], expected: str) -> None:
    assert next_version(current, titles) == expected


def test_next_version_accepts_semver_instance() -> None:
    assert next_version(SemVer(1, 2, 3), ["feat: a"]) == "1.3.0"


def test_next_version_order_independent() -> None:
    titles = ["fix: a", "feat: b", "chore: c"]
    assert next_version("1.0.0", titles) == next_version("1.0.0", reversed(titles)) == "1.1.0"


# --- next_version: prerelease handling -----------------------------------

def test_next_version_with_prerelease_identifier() -> None:
    assert next_version("1.2.3", ["feat: a"], prerelease="rc.1") == "1.3.0-rc.1"
    assert next_version("1.2.3", [], prerelease="alpha") == "1.2.3-alpha"


def test_next_version_prerelease_identifier_must_be_valid() -> None:
    with pytest.raises(ValueError):
        next_version("1.2.3", [], prerelease="")
    with pytest.raises(ValueError):
        next_version("1.2.3", [], prerelease="rc..1")
    with pytest.raises(ValueError):
        next_version("1.2.3", [], prerelease="01")
    with pytest.raises(TypeError):
        next_version("1.2.3", [], prerelease=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("2.0.0-rc.1", ["feat!: a"], "2.0.0"),       # major covered by pending 2.0.0
        ("2.0.0-rc.1", ["feat: a"], "2.0.0"),        # minor covered by pending 2.0.0
        ("2.0.0-rc.1", ["fix: a"], "2.0.0"),         # patch finalises pending release
        ("2.0.0-rc.1", [], "2.0.0"),                 # no bump finalises
        ("2.1.0-rc.1", ["feat: a"], "2.1.0"),        # minor covered by pending 2.1.0
        ("2.1.0-rc.1", ["feat!: a"], "3.0.0"),       # major is not covered
        ("2.1.3-rc.1", ["feat: a"], "2.2.0"),        # minor not covered when patch != 0
        ("2.1.3-rc.1", ["fix: a"], "2.1.3"),
        ("2.1.3-rc.1", ["feat!: a"], "3.0.0"),
        ("2.0.1-rc.1", ["feat!: a"], "3.0.0"),
    ],
)
def test_next_version_from_prerelease(current: str, titles: list[str], expected: str) -> None:
    assert next_version(current, titles) == expected


def test_next_version_prerelease_current_with_new_prerelease() -> None:
    assert next_version("2.0.0-rc.1", ["fix: a"], prerelease="rc.2") == "2.0.0-rc.2"


# --- next_version: invalid arguments -------------------------------------

def test_next_version_rejects_malformed_current() -> None:
    with pytest.raises(ValueError):
        next_version("v1.2.3", ["fix: a"])
    with pytest.raises(ValueError):
        next_version("1.2", [])


def test_next_version_rejects_wrong_current_type() -> None:
    with pytest.raises(TypeError):
        next_version(None, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_version(1, [])  # type: ignore[arg-type]


def test_next_version_rejects_bad_titles() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_version("1.0.0", "feat: a")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_version("1.0.0", ["feat: a", 1])  # type: ignore[list-item]


def test_large_numbers_are_handled_without_overflow() -> None:
    huge = str(10**40)
    assert next_version(f"{huge}.1.1", ["fix: a"]) == f"{huge}.1.2"
    assert next_version(f"{huge}.1.1", ["feat!: a"]) == f"{10**40 + 1}.0.0"


def test_bump_report_is_frozen() -> None:
    report = analyze_titles(["fix: a"])
    with pytest.raises(AttributeError):
        report.bump = "major"  # type: ignore[misc]
