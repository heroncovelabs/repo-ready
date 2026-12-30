"""Deterministic tests for repo_ready.d30b_semver_bump_164."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d30b_semver_bump_164 import (
    BumpLevel,
    ConventionalCommit,
    SemVer,
    bump_version,
    commit_bump_level,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


# --- parse_version -------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.0.0", SemVer(0, 0, 0)),
        ("1.2.3", SemVer(1, 2, 3)),
        ("1.0.0-alpha", SemVer(1, 0, 0, ("alpha",))),
        ("1.0.0-alpha.1", SemVer(1, 0, 0, ("alpha", "1"))),
        ("1.0.0+build.5", SemVer(1, 0, 0, (), ("build", "5"))),
        ("1.0.0-rc.1+exp.sha.5114f85", SemVer(1, 0, 0, ("rc", "1"), ("exp", "sha", "5114f85"))),
        ("10.20.30", SemVer(10, 20, 30)),
    ],
)
def test_parse_version_accepts_valid(text, expected):
    assert parse_version(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.-3",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3+",
        "1.2.3+a..b",
        "1.2.3\n",
        " 1.2.3",
        "a.b.c",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


def test_parse_version_rejects_non_str():
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]


def test_str_round_trips():
    for text in ["0.0.0", "1.2.3-rc.1", "1.2.3+build.9", "1.2.3-alpha.beta+x.y"]:
        assert str(parse_version(text)) == text


# --- SemVer validation ---------------------------------------------------

def test_semver_is_frozen():
    version = SemVer(1, 2, 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        version.major = 2  # type: ignore[misc]


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_semver_rejects_negative(field):
    kwargs = {"major": 1, "minor": 1, "patch": 1, field: -1}
    with pytest.raises(ValueError):
        SemVer(**kwargs)


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_semver_rejects_non_int(field):
    kwargs = {"major": 1, "minor": 1, "patch": 1, field: "1"}
    with pytest.raises(TypeError):
        SemVer(**kwargs)


def test_semver_rejects_bool_component():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)  # type: ignore[arg-type]


def test_semver_rejects_list_identifiers():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]


def test_semver_rejects_bad_identifier():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, ("rc.1",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, ("",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, (), ("bad id",))


def test_semver_rejects_numeric_prerelease_leading_zero():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, ("01",))
    assert str(SemVer(1, 0, 0, ("0",))) == "1.0.0-0"


# --- ordering ------------------------------------------------------------

def test_sort_versions_follows_semver_precedence():
    ordered = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "2.0.0",
        "2.1.0",
        "2.1.1",
    ]
    shuffled = list(reversed(ordered))
    assert [str(v) for v in sort_versions(shuffled)] == ordered


def test_sort_versions_accepts_semver_objects_and_empty():
    assert sort_versions([]) == []
    assert [str(v) for v in sort_versions([SemVer(2, 0, 0), "1.0.0"])] == ["1.0.0", "2.0.0"]


def test_sort_versions_ignores_build_metadata_for_precedence():
    ordered = sort_versions(["1.0.0+b", "1.0.0"])
    assert ordered == sorted(ordered, key=SemVer.sort_key)
    assert SemVer(1, 0, 0, (), ("a",)) == SemVer(1, 0, 0, (), ("a",))
    assert not (SemVer(1, 0, 0, (), ("a",)) < SemVer(1, 0, 0, (), ("b",)))
    assert not (SemVer(1, 0, 0, (), ("b",)) < SemVer(1, 0, 0, (), ("a",)))


def test_lt_with_non_semver_returns_not_implemented():
    assert SemVer(1, 0, 0).__lt__("1.0.0") is NotImplemented


def test_sort_versions_rejects_invalid_items():
    with pytest.raises(ValueError):
        sort_versions(["1.0"])
    with pytest.raises(TypeError):
        sort_versions([1])  # type: ignore[list-item]


# --- parse_commit_title --------------------------------------------------

def test_parse_commit_title_basic():
    commit = parse_commit_title("feat(api): add endpoint")
    assert commit == ConventionalCommit("feat", "api", "add endpoint", False)


def test_parse_commit_title_without_scope_and_lowercases_type():
    commit = parse_commit_title("FIX: handle nulls")
    assert commit.type == "fix"
    assert commit.scope is None
    assert commit.description == "handle nulls"
    assert commit.breaking is False


def test_parse_commit_title_bang_marks_breaking():
    assert parse_commit_title("refactor!: drop v1").breaking is True
    assert parse_commit_title("chore(core)!: drop v1").breaking is True


def test_parse_commit_title_breaking_footer_in_body():
    body = "Some text\n\nBREAKING CHANGE: the config format changed"
    assert parse_commit_title("fix: x", body).breaking is True
    assert parse_commit_title("fix: x", "BREAKING-CHANGE: y").breaking is True


def test_parse_commit_title_footer_must_be_at_line_start_with_text():
    assert parse_commit_title("fix: x", "not BREAKING CHANGE: y").breaking is False
    assert parse_commit_title("fix: x", "BREAKING CHANGE:").breaking is False


@pytest.mark.parametrize(
    "title",
    [
        "",
        "just some words",
        "feat add thing",
        "feat:nospace",
        "feat: ",
        "feat:  ",
        "feat(): empty scope",
        "feat(   ): blank scope",
        "1feat: digits",
        "feat: line\nbreak",
        "feat: trailing ",
        "(scope): no type",
    ],
)
def test_parse_commit_title_rejects_malformed(title):
    with pytest.raises(ValueError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_wrong_types():
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_commit_title("feat: x", None)  # type: ignore[arg-type]


def test_conventional_commit_is_frozen():
    commit = ConventionalCommit("fix", None, "x", False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        commit.breaking = True  # type: ignore[misc]


# --- commit_bump_level / determine_bump ----------------------------------

@pytest.mark.parametrize(
    "title, level",
    [
        ("feat: x", BumpLevel.MINOR),
        ("fix: x", BumpLevel.PATCH),
        ("perf: x", BumpLevel.PATCH),
        ("docs: x", BumpLevel.NONE),
        ("chore: x", BumpLevel.NONE),
        ("ci: x", BumpLevel.NONE),
        ("feat!: x", BumpLevel.MAJOR),
        ("docs!: x", BumpLevel.MAJOR),
    ],
)
def test_commit_bump_level(title, level):
    assert commit_bump_level(parse_commit_title(title)) is level


def test_commit_bump_level_rejects_non_commit():
    with pytest.raises(TypeError):
        commit_bump_level("feat: x")  # type: ignore[arg-type]


def test_determine_bump_empty_is_none():
    assert determine_bump([]) is BumpLevel.NONE
    assert determine_bump(iter(())) is BumpLevel.NONE


def test_determine_bump_takes_highest_and_is_order_independent():
    titles = ["fix: a", "feat: b", "docs: c"]
    assert determine_bump(titles) is BumpLevel.MINOR
    assert determine_bump(list(reversed(titles))) is BumpLevel.MINOR
    assert determine_bump(["docs: a", "fix: b", "feat!: c", "feat: d"]) is BumpLevel.MAJOR


def test_determine_bump_accepts_commit_objects():
    commit = ConventionalCommit("fix", None, "x", True)
    assert determine_bump([commit]) is BumpLevel.MAJOR


def test_determine_bump_rejects_bad_items():
    with pytest.raises(ValueError):
        determine_bump(["fix: ok", "garbage"])
    with pytest.raises(TypeError):
        determine_bump([1])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        determine_bump(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        determine_bump("fix: x")


def test_bump_level_ordering():
    assert BumpLevel.NONE < BumpLevel.PATCH < BumpLevel.MINOR < BumpLevel.MAJOR


# --- bump_version --------------------------------------------------------

@pytest.mark.parametrize(
    "current, level, expected",
    [
        ("1.2.3", BumpLevel.PATCH, "1.2.4"),
        ("1.2.3", BumpLevel.MINOR, "1.3.0"),
        ("1.2.3", BumpLevel.MAJOR, "2.0.0"),
        ("0.9.9", BumpLevel.MAJOR, "1.0.0"),
        ("0.0.0", BumpLevel.PATCH, "0.0.1"),
        ("1.2.3+build.7", BumpLevel.PATCH, "1.2.4"),
        ("1.2.3-rc.1", BumpLevel.PATCH, "1.2.3"),
        ("1.2.0-rc.1", BumpLevel.MINOR, "1.2.0"),
        ("1.2.1-rc.1", BumpLevel.MINOR, "1.3.0"),
        ("1.0.0-rc.1", BumpLevel.MAJOR, "1.0.0"),
        ("1.2.0-rc.1", BumpLevel.MAJOR, "2.0.0"),
        ("1.2.3", BumpLevel.MINOR, "1.3.0"),
    ],
)
def test_bump_version_stable(current, level, expected):
    assert str(bump_version(current, level)) == expected


def test_bump_version_accepts_semver_object():
    assert bump_version(SemVer(1, 2, 3), BumpLevel.PATCH) == SemVer(1, 2, 4)


@pytest.mark.parametrize(
    "current, level, label, expected",
    [
        ("1.2.0", BumpLevel.MINOR, "rc", "1.3.0-rc.1"),
        ("1.2.0", BumpLevel.PATCH, "alpha", "1.2.1-alpha.1"),
        ("1.2.0-rc.1", BumpLevel.PATCH, "rc", "1.2.0-rc.2"),
        ("1.2.0-rc.2", BumpLevel.MAJOR, "rc", "1.2.0-rc.3"),
        ("1.2.0-rc", BumpLevel.PATCH, "rc", "1.2.0-rc.1"),
        ("1.2.0-rc.x", BumpLevel.PATCH, "rc", "1.2.0-rc.x.1"),
        ("1.2.0-alpha.1", BumpLevel.PATCH, "rc", "1.2.1-rc.1"),
        ("1.2.0-rc.9", BumpLevel.MINOR, "rc", "1.2.0-rc.10"),
    ],
)
def test_bump_version_prerelease(current, level, label, expected):
    assert str(bump_version(current, level, prerelease=label)) == expected


def test_bump_version_rejects_none_level():
    with pytest.raises(ValueError):
        bump_version("1.0.0", BumpLevel.NONE)


def test_bump_version_rejects_non_level():
    with pytest.raises(TypeError):
        bump_version("1.0.0", 2)  # type: ignore[arg-type]


def test_bump_version_rejects_bad_current():
    with pytest.raises(ValueError):
        bump_version("1.0", BumpLevel.PATCH)
    with pytest.raises(TypeError):
        bump_version(1, BumpLevel.PATCH)  # type: ignore[arg-type]


@pytest.mark.parametrize("label", ["", "rc.1", "1", "bad label"])
def test_bump_version_rejects_bad_prerelease_label(label):
    with pytest.raises(ValueError):
        bump_version("1.0.0", BumpLevel.PATCH, prerelease=label)


def test_bump_version_rejects_non_str_prerelease():
    with pytest.raises(TypeError):
        bump_version("1.0.0", BumpLevel.PATCH, prerelease=1)  # type: ignore[arg-type]


def test_bump_version_large_numbers():
    big = 10**30
    assert str(bump_version(f"{big}.0.0", BumpLevel.MAJOR)) == f"{big + 1}.0.0"


# --- next_version --------------------------------------------------------

def test_next_version_happy_paths():
    assert next_version("1.2.3", ["fix: a"]) == "1.2.4"
    assert next_version("1.2.3", ["fix: a", "feat: b"]) == "1.3.0"
    assert next_version("1.2.3", ["feat!: a", "fix: b"]) == "2.0.0"
    assert next_version(SemVer(1, 2, 3), ["perf(x): y"]) == "1.2.4"


def test_next_version_no_release_worthy_commits_returns_current():
    assert next_version("1.2.3", []) == "1.2.3"
    assert next_version("1.2.3", ["docs: a", "chore: b"]) == "1.2.3"
    assert next_version("1.2.3+meta", ["ci: a"]) == "1.2.3+meta"


def test_next_version_with_prerelease():
    assert next_version("1.2.0", ["feat: a"], prerelease="rc") == "1.3.0-rc.1"
    assert next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc") == "1.3.0-rc.2"
    assert next_version("1.3.0-rc.1", ["fix: a"]) == "1.3.0"


def test_next_version_no_release_ignores_prerelease_request():
    assert next_version("1.2.0", ["docs: a"], prerelease="rc") == "1.2.0"


def test_next_version_accepts_commit_objects():
    commit = ConventionalCommit("feat", None, "x", False)
    assert next_version("0.1.0", [commit]) == "0.2.0"


def test_next_version_rejects_bad_inputs():
    with pytest.raises(ValueError):
        next_version("nope", ["fix: a"])
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        next_version("1.0.0", ["not conventional"])
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a"], prerelease="")


def test_next_version_is_deterministic():
    titles = ["docs: a", "fix: b", "feat(core): c", "fix!: d"]
    results = {next_version("3.4.5", titles, prerelease="beta") for _ in range(5)}
    assert results == {"4.0.0-beta.1"}
