"""Deterministic tests for repo_ready.d28f_semver_bump_174."""

from __future__ import annotations

import pytest

from repo_ready.d28f_semver_bump_174 import (
    CommitBump,
    SemverBumpError,
    Version,
    bump_level,
    bump_version,
    next_version,
    parse_commit,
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
        ("1.0.0-x.7.z.92", Version(1, 0, 0, ("x", "7", "z", "92"))),
        ("1.0.0-rc-1", Version(1, 0, 0, ("rc-1",))),
        ("1.0.0+build.5", Version(1, 0, 0)),
        ("1.0.0-rc.1+sha.abc", Version(1, 0, 0, ("rc", "1"))),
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
        "1.2.-3",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3-alpha_1",
        "1.2.3+",
        "1.2.3+build..1",
        "1.2.3\n",
    ],
)
def test_parse_version_rejects_malformed(text: str) -> None:
    with pytest.raises(SemverBumpError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.2, b"1.2.3"])
def test_parse_version_rejects_non_str(value: object) -> None:
    with pytest.raises(TypeError):
        parse_version(value)  # type: ignore[arg-type]


def test_version_str_round_trip() -> None:
    assert str(Version(1, 2, 3)) == "1.2.3"
    assert str(Version(1, 0, 0, ("rc", "1"))) == "1.0.0-rc.1"
    assert str(parse_version("2.0.1-beta+meta")) == "2.0.1-beta"


# --- Version validation ------------------------------------------------------


def test_version_rejects_negative_fields() -> None:
    with pytest.raises(SemverBumpError):
        Version(-1, 0, 0)
    with pytest.raises(SemverBumpError):
        Version(0, -1, 0)
    with pytest.raises(SemverBumpError):
        Version(0, 0, -1)


@pytest.mark.parametrize("field", [True, 1.0, "1", None])
def test_version_rejects_non_int_fields(field: object) -> None:
    with pytest.raises(TypeError):
        Version(field, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Version(0, field, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Version(0, 0, field)  # type: ignore[arg-type]


@pytest.mark.parametrize("prerelease", [["rc"], ("",), ("01",), ("a.b",), (1,)])
def test_version_rejects_bad_prerelease_parts(prerelease: object) -> None:
    with pytest.raises((SemverBumpError, TypeError)):
        Version(1, 0, 0, prerelease)  # type: ignore[arg-type]


# --- parse_commit ------------------------------------------------------------


def test_parse_commit_feat_is_minor() -> None:
    assert parse_commit("feat: add export") == CommitBump(
        commit_type="feat",
        scope=None,
        description="add export",
        breaking=False,
        level="minor",
    )


def test_parse_commit_fix_with_scope_is_patch() -> None:
    result = parse_commit("fix(parser): handle empty input")
    assert result.commit_type == "fix"
    assert result.scope == "parser"
    assert result.level == "patch"
    assert result.breaking is False


def test_parse_commit_other_types_have_no_bump() -> None:
    for title in ("docs: readme", "chore(ci): pin", "refactor: split", "test: add"):
        assert parse_commit(title).level is None


def test_parse_commit_type_is_case_insensitive() -> None:
    assert parse_commit("FEAT: loud").level == "minor"
    assert parse_commit("Fix: quiet").commit_type == "fix"


def test_parse_commit_bang_is_major() -> None:
    result = parse_commit("feat(api)!: drop v1 endpoints")
    assert result.breaking is True
    assert result.level == "major"
    assert result.scope == "api"


def test_parse_commit_bang_on_non_feature_is_major() -> None:
    assert parse_commit("chore!: drop py3.8").level == "major"


@pytest.mark.parametrize(
    "message",
    [
        "fix: bug\n\nBREAKING CHANGE: config keys renamed",
        "fix: bug\n\nBREAKING-CHANGE: config keys renamed",
        "docs: text\n\nbody\nBREAKING CHANGE: x",
    ],
)
def test_parse_commit_breaking_footer_is_major(message: str) -> None:
    result = parse_commit(message)
    assert result.breaking is True
    assert result.level == "major"


def test_parse_commit_breaking_footer_needs_text_and_line_start() -> None:
    assert parse_commit("fix: bug\n\nBREAKING CHANGE:").level == "patch"
    assert parse_commit("fix: bug\n\nsee BREAKING CHANGE: x").level == "patch"
    assert parse_commit("fix: bug\n\nBREAKING CHANGE:x").breaking is False


def test_parse_commit_strips_description_and_crlf() -> None:
    result = parse_commit("feat:   spaced out  \r\n\r\nbody")
    assert result.description == "spaced out"
    assert result.level == "minor"


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "\n",
        "Merge branch 'main'",
        "no colon here",
        "feat:",
        "feat: ",
        "feat:nospace",
        "feat(): empty scope",
        "feat(a)(b): double scope",
        "1feat: digits",
        "feat(scope: unclosed",
    ],
)
def test_parse_commit_rejects_malformed(message: str) -> None:
    with pytest.raises(SemverBumpError):
        parse_commit(message)


@pytest.mark.parametrize("message", [None, 5, b"feat: x"])
def test_parse_commit_rejects_non_str(message: object) -> None:
    with pytest.raises(TypeError):
        parse_commit(message)  # type: ignore[arg-type]


# --- bump_level --------------------------------------------------------------


def test_bump_level_empty_is_none() -> None:
    assert bump_level([]) is None


def test_bump_level_picks_strongest_regardless_of_order() -> None:
    fix, feat, brk = "fix: a", "feat: b", "chore!: c"
    for messages in ([fix, feat], [feat, fix], [fix, feat, brk], [brk, fix, feat]):
        expected = "major" if brk in messages else "minor"
        assert bump_level(messages) == expected


def test_bump_level_no_releasable_commits_is_none() -> None:
    assert bump_level(["docs: a", "chore: b"]) is None


def test_bump_level_accepts_generator() -> None:
    assert bump_level(m for m in ["fix: a", "feat: b"]) == "minor"


def test_bump_level_rejects_bare_string() -> None:
    with pytest.raises(TypeError):
        bump_level("feat: x")  # type: ignore[arg-type]


def test_bump_level_propagates_malformed_message() -> None:
    with pytest.raises(SemverBumpError):
        bump_level(["feat: ok", "garbage"])


def test_bump_level_rejects_non_str_item() -> None:
    with pytest.raises(TypeError):
        bump_level(["feat: ok", None])  # type: ignore[list-item]


# --- bump_version ------------------------------------------------------------


def test_bump_version_major_resets_minor_and_patch() -> None:
    assert bump_version("1.2.3", "major") == Version(2, 0, 0)


def test_bump_version_minor_resets_patch() -> None:
    assert bump_version("1.2.3", "minor") == Version(1, 3, 0)


def test_bump_version_patch() -> None:
    assert bump_version("1.2.3", "patch") == Version(1, 2, 4)


def test_bump_version_from_zero() -> None:
    assert str(bump_version("0.0.0", "patch")) == "0.0.1"
    assert str(bump_version("0.0.0", "minor")) == "0.1.0"
    assert str(bump_version("0.9.9", "major")) == "1.0.0"


def test_bump_version_accepts_version_instance() -> None:
    assert bump_version(Version(4, 5, 6), "minor") == Version(4, 6, 0)


def test_bump_version_clears_existing_prerelease() -> None:
    assert str(bump_version("1.0.0-rc.2", "patch")) == "1.0.1"


def test_bump_version_none_level_keeps_version() -> None:
    assert str(bump_version("1.2.3-rc.1", None)) == "1.2.3-rc.1"
    assert bump_version("1.2.3", None) == Version(1, 2, 3)


def test_bump_version_prerelease_append() -> None:
    assert str(bump_version("1.2.3", "minor", "rc.1")) == "1.3.0-rc.1"
    assert str(bump_version("1.2.3", None, "beta")) == "1.2.3-beta"


def test_bump_version_rejects_unknown_level() -> None:
    with pytest.raises(SemverBumpError):
        bump_version("1.2.3", "huge")  # type: ignore[arg-type]


@pytest.mark.parametrize("prerelease", ["", "01", "rc..1", "rc_1", ".rc", "rc."])
def test_bump_version_rejects_bad_prerelease(prerelease: str) -> None:
    with pytest.raises(SemverBumpError):
        bump_version("1.2.3", "patch", prerelease)


def test_bump_version_rejects_non_str_prerelease() -> None:
    with pytest.raises(TypeError):
        bump_version("1.2.3", "patch", 1)  # type: ignore[arg-type]


def test_bump_version_rejects_malformed_current() -> None:
    with pytest.raises(SemverBumpError):
        bump_version("1.2", "patch")


def test_bump_version_large_numbers() -> None:
    big = 10**30
    assert bump_version(Version(big, big, big), "patch") == Version(big, big, big + 1)


# --- next_version ------------------------------------------------------------


def test_next_version_feature_release() -> None:
    assert next_version("1.4.2", ["feat(ui): dark mode", "fix: typo"]) == "1.5.0"


def test_next_version_fix_only() -> None:
    assert next_version("1.4.2", ["fix: a", "fix(core): b"]) == "1.4.3"


def test_next_version_breaking_wins() -> None:
    assert next_version("1.4.2", ["feat!: x", "fix: y"]) == "2.0.0"


def test_next_version_empty_input_returns_current() -> None:
    assert next_version("1.4.2", []) == "1.4.2"


def test_next_version_no_releasable_commits_returns_current() -> None:
    assert next_version("3.0.0-rc.1", ["docs: a"]) == "3.0.0-rc.1"


def test_next_version_with_prerelease() -> None:
    assert next_version("1.4.2", ["feat: x"], prerelease="rc.1") == "1.5.0-rc.1"


def test_next_version_accepts_version_instance() -> None:
    assert next_version(Version(0, 1, 0), ["fix: a"]) == "0.1.1"


def test_next_version_from_zero_major_breaking() -> None:
    assert next_version("0.9.0", ["feat!: x"]) == "1.0.0"


def test_next_version_rejects_malformed_current() -> None:
    with pytest.raises(SemverBumpError):
        next_version("v1.2.3", ["fix: a"])


def test_next_version_rejects_bare_string_messages() -> None:
    with pytest.raises(TypeError):
        next_version("1.2.3", "fix: a")  # type: ignore[arg-type]


def test_next_version_rejects_malformed_message() -> None:
    with pytest.raises(SemverBumpError):
        next_version("1.2.3", ["not conventional"])


def test_next_version_is_deterministic_across_orderings() -> None:
    messages = ["fix: a", "feat: b", "docs: c", "feat!: d"]
    results = {next_version("1.0.0", list(p)) for p in (messages, messages[::-1])}
    assert results == {"2.0.0"}
