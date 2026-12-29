"""Deterministic unit tests for repo_ready.d29a_semver_bump_204."""

from __future__ import annotations

import pytest

from repo_ready.d29a_semver_bump_204 import (
    BumpLevel,
    ConventionalCommit,
    InvalidVersionError,
    MalformedCommitError,
    SemverError,
    Version,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
)


# --- parse_version -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.0.0", Version(0, 0, 0)),
        ("1.2.3", Version(1, 2, 3)),
        ("10.20.30", Version(10, 20, 30)),
        ("1.0.0-alpha", Version(1, 0, 0, ("alpha",))),
        ("1.0.0-alpha.1", Version(1, 0, 0, ("alpha", "1"))),
        ("1.0.0-0.3.7", Version(1, 0, 0, ("0", "3", "7"))),
        ("1.0.0-x-y-z.--", Version(1, 0, 0, ("x-y-z", "--"))),
        ("1.0.0-rc.1+build.5", Version(1, 0, 0, ("rc", "1"))),
        ("1.0.0+20130313144700", Version(1, 0, 0)),
    ],
)
def test_parse_version_accepts_valid(text: str, expected: Version) -> None:
    assert parse_version(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        " 1.2.3",
        "1.2.3 ",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3+",
        "1.2.3+build..1",
        "a.b.c",
        "-1.2.3",
    ],
)
def test_parse_version_rejects_malformed(text: str) -> None:
    with pytest.raises(InvalidVersionError):
        parse_version(text)


def test_parse_version_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]


def test_str_round_trips_through_parse() -> None:
    for text in ("0.0.1", "2.3.4", "1.0.0-rc.1", "1.0.0-alpha.beta.0"):
        assert str(parse_version(text)) == text


# --- Version validation ------------------------------------------------------


@pytest.mark.parametrize(("major", "minor", "patch"), [(-1, 0, 0), (0, -1, 0), (0, 0, -1)])
def test_version_rejects_negative_parts(major: int, minor: int, patch: int) -> None:
    with pytest.raises(InvalidVersionError):
        Version(major, minor, patch)


@pytest.mark.parametrize(("major", "minor", "patch"), [(True, 0, 0), (0, 1.0, 0), (0, 0, "1")])
def test_version_rejects_non_int_parts(major: object, minor: object, patch: object) -> None:
    with pytest.raises(TypeError):
        Version(major, minor, patch)  # type: ignore[arg-type]


def test_version_rejects_list_prerelease() -> None:
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc", "1"])  # type: ignore[arg-type]


def test_version_rejects_bad_prerelease_identifier() -> None:
    with pytest.raises(InvalidVersionError):
        Version(1, 0, 0, ("01",))
    with pytest.raises(InvalidVersionError):
        Version(1, 0, 0, ("",))
    with pytest.raises(TypeError):
        Version(1, 0, 0, (1,))  # type: ignore[arg-type]


def test_version_str_without_prerelease() -> None:
    assert str(Version(1, 2, 3)) == "1.2.3"
    assert str(Version(1, 2, 3, ("beta", "2"))) == "1.2.3-beta.2"


# --- parse_commit_title ------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "commit_type", "scope", "breaking", "level"),
    [
        ("feat: add export", "feat", None, False, BumpLevel.MINOR),
        ("fix(api): handle empty", "fix", "api", False, BumpLevel.PATCH),
        ("perf: cache lookups", "perf", None, False, BumpLevel.PATCH),
        ("feat!: drop v1 endpoint", "feat", None, True, BumpLevel.MAJOR),
        ("fix(core)!: remove shim", "fix", "core", True, BumpLevel.MAJOR),
        ("docs!: rename guide", "docs", None, True, BumpLevel.MAJOR),
        ("chore: bump tooling", "chore", None, False, BumpLevel.NONE),
        ("ci(gha): pin runner", "ci", "gha", False, BumpLevel.NONE),
        ("test: add cases", "test", None, False, BumpLevel.NONE),
    ],
)
def test_parse_commit_title_happy_path(
    title: str, commit_type: str, scope: str | None, breaking: bool, level: BumpLevel
) -> None:
    commit = parse_commit_title(title)
    assert commit.commit_type == commit_type
    assert commit.scope == scope
    assert commit.breaking is breaking
    assert commit.bump_level is level


def test_parse_commit_title_keeps_description() -> None:
    assert parse_commit_title("feat: a: b (c)").description == "a: b (c)"


@pytest.mark.parametrize(
    "title",
    [
        "",
        "   ",
        "feat",
        "feat:",
        "feat:x",
        "feat : x",
        "feat:  x",
        "feat: ",
        "feat: x ",
        " feat: x",
        "Feat: x",
        "FEAT: x",
        "feat(): x",
        "feat(api: x",
        "feat(a)(b): x",
        "wat: x",
        "feat(api)!!: x",
        "feat: x\ny",
    ],
)
def test_parse_commit_title_rejects_malformed(title: str) -> None:
    with pytest.raises(MalformedCommitError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]


def test_malformed_commit_error_is_semver_and_value_error() -> None:
    assert issubclass(MalformedCommitError, SemverError)
    assert issubclass(InvalidVersionError, SemverError)
    assert issubclass(SemverError, ValueError)


def test_conventional_commit_direct_construction_validates() -> None:
    assert ConventionalCommit("fix", "x").bump_level is BumpLevel.PATCH
    with pytest.raises(MalformedCommitError):
        ConventionalCommit("nope", "x")
    with pytest.raises(MalformedCommitError):
        ConventionalCommit("fix", "  ")
    with pytest.raises(MalformedCommitError):
        ConventionalCommit("fix", "x", scope="")
    with pytest.raises(MalformedCommitError):
        ConventionalCommit("fix", "x", scope="a)b")
    with pytest.raises(TypeError):
        ConventionalCommit("fix", "x", breaking=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ConventionalCommit(1, "x")  # type: ignore[arg-type]


# --- determine_bump ----------------------------------------------------------


def test_determine_bump_empty_is_none() -> None:
    assert determine_bump([]) is BumpLevel.NONE
    assert determine_bump(()) is BumpLevel.NONE


def test_determine_bump_takes_strongest() -> None:
    assert determine_bump(["fix: a", "feat: b", "chore: c"]) is BumpLevel.MINOR
    assert determine_bump(["fix: a", "feat!: b", "feat: c"]) is BumpLevel.MAJOR
    assert determine_bump(["chore: a", "fix: b"]) is BumpLevel.PATCH


def test_determine_bump_is_order_independent() -> None:
    titles = ["docs: a", "fix: b", "feat: c", "fix!: d"]
    expected = determine_bump(titles)
    assert determine_bump(list(reversed(titles))) is expected
    assert determine_bump(sorted(titles)) is expected


def test_determine_bump_rejects_bare_string() -> None:
    with pytest.raises(TypeError):
        determine_bump("feat: a")  # type: ignore[arg-type]


def test_determine_bump_rejects_malformed_element() -> None:
    with pytest.raises(MalformedCommitError):
        determine_bump(["feat: ok", "not a commit"])


# --- next_version: core bumps ------------------------------------------------


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["perf: a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["fix: a", "feat!: b"], "2.0.0"),
        ("0.2.3", ["feat!: b"], "1.0.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("0.9.9", ["feat: a"], "0.10.0"),
        ("9.9.9", ["fix: a"], "9.9.10"),
    ],
)
def test_next_version_core_bumps(current: str, titles: list[str], expected: str) -> None:
    assert str(next_version(current, titles)) == expected


def test_next_version_accepts_version_object() -> None:
    assert next_version(Version(1, 2, 3), ["feat: a"]) == Version(1, 3, 0)


def test_next_version_without_releasable_commits_is_unchanged() -> None:
    assert next_version("1.2.3", []) == Version(1, 2, 3)
    assert next_version("1.2.3", ["chore: a", "docs: b"]) == Version(1, 2, 3)
    assert next_version("1.2.3-rc.1", []) == Version(1, 2, 3, ("rc", "1"))


def test_next_version_accepts_any_iterable() -> None:
    assert str(next_version("1.0.0", (t for t in ["fix: a"]))) == "1.0.1"


def test_next_version_is_deterministic() -> None:
    titles = ["feat: a", "fix!: b", "docs: c"]
    first = next_version("1.1.1", titles)
    assert next_version("1.1.1", list(reversed(titles))) == first


# --- next_version: prerelease handling ---------------------------------------


@pytest.mark.parametrize(
    ("current", "titles", "label", "expected"),
    [
        ("1.2.0", ["feat: a"], "rc", "1.3.0-rc.1"),
        ("1.2.0", ["fix: a"], "rc", "1.2.1-rc.1"),
        ("1.2.0", ["feat!: a"], "alpha", "2.0.0-alpha.1"),
        ("1.3.0-rc.1", ["feat: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", ["fix: a"], "rc", "1.3.0-rc.10"),
        ("1.3.0-rc.1", ["fix: a"], "beta", "1.3.0-beta.1"),
        ("1.3.0-rc.1", ["feat: a"], None, "1.3.0"),
    ],
)
def test_next_version_with_prerelease_label(
    current: str, titles: list[str], label: str | None, expected: str
) -> None:
    assert str(next_version(current, titles, prerelease=label)) == expected


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.3.0-rc.2", ["fix: a"], "1.3.0"),
        ("1.3.0-rc.2", ["feat: a"], "1.3.0"),
        ("1.2.3-rc.1", ["feat: a"], "1.3.0"),
        ("1.2.3-rc.1", ["fix: a"], "1.2.3"),
        ("1.2.3-rc.1", ["feat!: a"], "2.0.0"),
        ("1.0.0-rc.1", ["feat!: a"], "1.0.0"),
        ("1.0.0-rc.1", ["feat: a"], "1.0.0"),
        ("1.0.1-rc.1", ["feat!: a"], "2.0.0"),
    ],
)
def test_next_version_graduates_prerelease(current: str, titles: list[str], expected: str) -> None:
    assert str(next_version(current, titles)) == expected


def test_next_version_prerelease_label_resets_on_core_change() -> None:
    assert str(next_version("1.2.3-rc.4", ["feat: a"], prerelease="rc")) == "1.3.0-rc.1"


def test_next_version_prerelease_label_on_other_prerelease_label() -> None:
    # A different existing label is not incremented; numbering restarts at 1.
    assert str(next_version("1.2.3-alpha.4", ["fix: a"], prerelease="rc")) == "1.2.3-rc.1"


def test_next_version_non_numeric_prerelease_suffix_restarts_numbering() -> None:
    assert str(next_version("1.2.3-rc.beta", ["fix: a"], prerelease="rc")) == "1.2.3-rc.1"


def test_next_version_without_releasable_commits_ignores_label() -> None:
    assert next_version("1.2.0", ["docs: a"], prerelease="rc") == Version(1, 2, 0)


# --- next_version: validation ------------------------------------------------


@pytest.mark.parametrize("label", ["", "1", "01", "rc.1", "a+b", " rc", "rc ", "r c", "9.9"])
def test_next_version_rejects_invalid_prerelease_label(label: str) -> None:
    with pytest.raises(InvalidVersionError):
        next_version("1.0.0", ["fix: a"], prerelease=label)


def test_next_version_rejects_non_str_prerelease() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


def test_next_version_rejects_malformed_current() -> None:
    with pytest.raises(InvalidVersionError):
        next_version("v1.0.0", ["fix: a"])


def test_next_version_rejects_wrong_current_type() -> None:
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])  # type: ignore[arg-type]


def test_next_version_rejects_malformed_title() -> None:
    with pytest.raises(MalformedCommitError):
        next_version("1.0.0", ["fix: a", "bogus"])


def test_next_version_rejects_bare_string_titles() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")  # type: ignore[arg-type]


def test_next_version_validates_before_releasing_nothing() -> None:
    # Invalid label is reported even when there is nothing to release.
    with pytest.raises(InvalidVersionError):
        next_version("1.0.0", [], prerelease="01")
