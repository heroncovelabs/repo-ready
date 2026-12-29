"""Deterministic unit tests for repo_ready.d29a_semver_bump_234."""

from __future__ import annotations

import pytest

from repo_ready.d29a_semver_bump_234 import (
    BumpLevel,
    ConventionalCommit,
    SemVer,
    compare_versions,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
)


# --- parse_version -----------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.0.0", SemVer(0, 0, 0)),
        ("1.2.3", SemVer(1, 2, 3)),
        ("10.20.30", SemVer(10, 20, 30)),
        ("1.0.0-alpha", SemVer(1, 0, 0, ("alpha",))),
        ("1.0.0-rc.1", SemVer(1, 0, 0, ("rc", 1))),
        ("1.0.0-0.3.7", SemVer(1, 0, 0, (0, 3, 7))),
        ("1.0.0-x.7.z.92", SemVer(1, 0, 0, ("x", 7, "z", 92))),
        ("1.0.0-x-y-z.--", SemVer(1, 0, 0, ("x-y-z", "--"))),
        ("1.0.0+20130313144700", SemVer(1, 0, 0, build=("20130313144700",))),
        ("1.0.0-beta+exp.sha.5114f85", SemVer(1, 0, 0, ("beta",), ("exp", "sha", "5114f85"))),
    ],
)
def test_parse_version_valid(text: str, expected: SemVer) -> None:
    assert parse_version(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1.2",
        "1.2.3.4",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "v1.2.3",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-rc..1",
        "1.2.3+",
        "1.2.3+build..1",
        "1.2.3 ",
        " 1.2.3",
        "1.2.3\n",
        "-1.2.3",
        "a.b.c",
    ],
)
def test_parse_version_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        parse_version(text)


def test_parse_version_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]


def test_str_round_trip() -> None:
    for text in ["0.0.1", "1.2.3-rc.1", "1.2.3-alpha.beta", "1.2.3+build.9", "1.0.0-x+y.z"]:
        assert str(parse_version(text)) == text


# --- SemVer validation -------------------------------------------------------

@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_semver_rejects_negative_component(field: str) -> None:
    kwargs = {"major": 1, "minor": 1, "patch": 1, field: -1}
    with pytest.raises(ValueError):
        SemVer(**kwargs)


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_semver_rejects_non_int_component(field: str) -> None:
    kwargs = {"major": 1, "minor": 1, "patch": 1, field: "1"}
    with pytest.raises(TypeError):
        SemVer(**kwargs)  # type: ignore[arg-type]


def test_semver_rejects_bool_component() -> None:
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)  # type: ignore[arg-type]


def test_semver_rejects_bad_prerelease() -> None:
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, (1.5,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, (-1,))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, ("01",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, ("a b",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, ("",))


def test_semver_rejects_bad_build() -> None:
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, build=(1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, build=("a+b",))
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, build=["x"])  # type: ignore[arg-type]


def test_semver_core_property() -> None:
    assert SemVer(1, 2, 3, ("rc", 1)).core == (1, 2, 3)


# --- parse_commit ------------------------------------------------------------

@pytest.mark.parametrize(
    "message, expected",
    [
        ("feat: add x", ConventionalCommit("feat", None, "add x", False)),
        ("FIX(api): handle y", ConventionalCommit("fix", "api", "handle y", False)),
        ("feat(core)!: drop z", ConventionalCommit("feat", "core", "drop z", True)),
        ("chore!: bump", ConventionalCommit("chore", None, "bump", True)),
        ("docs: spaced  ", ConventionalCommit("docs", None, "spaced", False)),
        ("  fix: padded  ", ConventionalCommit("fix", None, "padded", False)),
        ("feat: a\n\nBREAKING CHANGE: gone", ConventionalCommit("feat", None, "a", True)),
        ("feat: a\n\nBREAKING-CHANGE: gone", ConventionalCommit("feat", None, "a", True)),
        ("fix: a\nbody\nBREAKING CHANGE: x", ConventionalCommit("fix", None, "a", True)),
        ("fix: a\n\nsee BREAKING CHANGE: not a footer", ConventionalCommit("fix", None, "a", False)),
    ],
)
def test_parse_commit_valid(message: str, expected: ConventionalCommit) -> None:
    assert parse_commit(message) == expected


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "Merge branch 'main'",
        "feat add thing",
        "feat:",
        "feat:   ",
        "feat:x",
        "feat(: x",
        "feat(): x",
        "1feat: x",
        "feat(a)(b): x",
        "\n feat: after blank line",
    ],
)
def test_parse_commit_rejects_malformed(message: str) -> None:
    with pytest.raises(ValueError):
        parse_commit(message)


def test_parse_commit_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


def test_commit_bump_mapping() -> None:
    assert ConventionalCommit("feat", None, "x", False).bump is BumpLevel.MINOR
    assert ConventionalCommit("fix", None, "x", False).bump is BumpLevel.PATCH
    assert ConventionalCommit("perf", None, "x", False).bump is BumpLevel.PATCH
    assert ConventionalCommit("docs", None, "x", False).bump is BumpLevel.NONE
    assert ConventionalCommit("docs", None, "x", True).bump is BumpLevel.MAJOR


# --- determine_bump ----------------------------------------------------------

def test_determine_bump_empty_is_none() -> None:
    assert determine_bump([]) is BumpLevel.NONE


def test_determine_bump_picks_highest() -> None:
    commits = [parse_commit(m) for m in ["fix: a", "feat: b", "docs: c"]]
    assert determine_bump(commits) is BumpLevel.MINOR
    commits.append(parse_commit("refactor!: d"))
    assert determine_bump(commits) is BumpLevel.MAJOR


def test_determine_bump_rejects_non_commit() -> None:
    with pytest.raises(TypeError):
        determine_bump(["fix: a"])  # type: ignore[list-item]


def test_bump_level_ordering() -> None:
    assert BumpLevel.NONE.value < BumpLevel.PATCH.value < BumpLevel.MINOR.value < BumpLevel.MAJOR.value


# --- compare_versions --------------------------------------------------------

@pytest.mark.parametrize(
    "left, right, expected",
    [
        ("1.0.0", "1.0.0", 0),
        ("1.0.0", "2.0.0", -1),
        ("1.10.0", "1.9.0", 1),
        ("1.0.1", "1.0.0", 1),
        ("1.0.0-alpha", "1.0.0", -1),
        ("1.0.0-alpha", "1.0.0-alpha.1", -1),
        ("1.0.0-alpha.1", "1.0.0-alpha.beta", -1),
        ("1.0.0-alpha.beta", "1.0.0-beta", -1),
        ("1.0.0-beta", "1.0.0-beta.2", -1),
        ("1.0.0-beta.2", "1.0.0-beta.11", -1),
        ("1.0.0-beta.11", "1.0.0-rc.1", -1),
        ("1.0.0-rc.1", "1.0.0", -1),
        ("1.0.0-2", "1.0.0-10", -1),
        ("1.0.0-1", "1.0.0-a", -1),
        ("1.0.0+build.1", "1.0.0+build.2", 0),
    ],
)
def test_compare_versions(left: str, right: str, expected: int) -> None:
    assert compare_versions(parse_version(left), parse_version(right)) == expected


def test_compare_versions_rejects_non_semver() -> None:
    with pytest.raises(TypeError):
        compare_versions("1.0.0", SemVer(1, 0, 0))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compare_versions(SemVer(1, 0, 0), None)  # type: ignore[arg-type]


# --- next_version: releases --------------------------------------------------

@pytest.mark.parametrize(
    "current, messages, expected",
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["perf(x): a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["feat!: a", "feat: b"], "2.0.0"),
        ("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
        ("1.2.3", ["docs: a", "chore: b"], "1.2.3"),
        ("1.2.3", [], "1.2.3"),
        ("0.9.9", ["feat: a"], "0.10.0"),
        ("0.1.0", ["feat!: a"], "1.0.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("9.9.9", ["fix!: a"], "10.0.0"),
        ("1.2.3+meta", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version_release(current: str, messages: list[str], expected: str) -> None:
    assert str(next_version(current, messages)) == expected


def test_next_version_accepts_semver_instance() -> None:
    assert next_version(SemVer(1, 2, 3), ["feat: x"]) == SemVer(1, 3, 0)


def test_next_version_accepts_generator_and_tuple() -> None:
    assert str(next_version("1.0.0", (m for m in ["fix: a"]))) == "1.0.1"
    assert str(next_version("1.0.0", ("fix: a",))) == "1.0.1"


def test_next_version_no_commits_returns_same_core() -> None:
    result = next_version("1.2.3", [])
    assert result == SemVer(1, 2, 3)


# --- next_version: prerelease ------------------------------------------------

def test_next_version_starts_prerelease() -> None:
    assert str(next_version("1.2.3", ["feat: a"], prerelease="rc")) == "1.3.0-rc.1"
    assert str(next_version("1.2.3", ["fix!: a"], prerelease="beta")) == "2.0.0-beta.1"


def test_next_version_increments_existing_prerelease_counter() -> None:
    assert str(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")) == "1.3.0-rc.2"
    assert str(next_version("1.3.0-rc.9", [], prerelease="rc")) == "1.3.0-rc.10"


def test_next_version_prerelease_keeps_core_of_pending_release() -> None:
    # A pending prerelease names the release in progress; its core is not bumped again.
    assert str(next_version("1.3.0-rc.1", ["feat!: a"], prerelease="rc")) == "1.3.0-rc.2"


def test_next_version_new_prerelease_tag_restarts_counter() -> None:
    assert str(next_version("1.3.0-rc.4", [], prerelease="beta")) == "1.3.0-beta.1"


def test_next_version_prerelease_same_tag_keeps_pending_core() -> None:
    assert str(next_version("1.2.3-rc.5", ["feat: a"], prerelease="rc")) == "1.2.3-rc.6"


def test_next_version_finalises_prerelease() -> None:
    assert str(next_version("1.3.0-rc.3", [])) == "1.3.0"
    assert str(next_version("2.0.0-beta.1", ["fix: a"])) == "2.0.0"


def test_next_version_drops_build_metadata() -> None:
    assert str(next_version("1.2.3+build.5", [], prerelease="rc")) == "1.2.3-rc.1"


def test_next_version_prerelease_result_orders_before_release() -> None:
    rc = next_version("1.2.3", ["feat: a"], prerelease="rc")
    final = next_version(rc, [])
    assert compare_versions(rc, final) == -1


# --- next_version: errors ----------------------------------------------------

@pytest.mark.parametrize("bad", ["1.2", "v1.2.3", "", "1.2.3-01"])
def test_next_version_rejects_malformed_current(bad: str) -> None:
    with pytest.raises(ValueError):
        next_version(bad, ["fix: a"])


def test_next_version_rejects_wrong_current_type() -> None:
    with pytest.raises(TypeError):
        next_version(123, ["fix: a"])  # type: ignore[arg-type]


def test_next_version_rejects_malformed_message() -> None:
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: ok", "Merge branch 'x'"])


def test_next_version_rejects_non_string_message() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: ok", None])  # type: ignore[list-item]


def test_next_version_rejects_single_string_messages() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")


@pytest.mark.parametrize("bad", ["", "rc!", "01", "a b", "rc.1", 3])
def test_next_version_rejects_invalid_prerelease(bad: object) -> None:
    exc = TypeError if not isinstance(bad, str) else ValueError
    with pytest.raises(exc):
        next_version("1.0.0", ["fix: a"], prerelease=bad)  # type: ignore[arg-type]


def test_next_version_rejects_non_str_prerelease() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", [], prerelease=1)  # type: ignore[arg-type]
