"""Tests for the Conventional Commits changelog builder."""

from __future__ import annotations

import pytest

from repo_ready.changelog_builder_d24a6_274 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_commit():
    assert parse_commit("Feat(api): add endpoint") == Commit("feat", "add endpoint", "api")


def test_parse_unscoped_and_bang():
    assert parse_commit("fix: a bug") == Commit("fix", "a bug")
    assert parse_commit("refactor(core)!: drop x") == Commit(
        "refactor", "drop x", "core", True
    )


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_parse_breaking_footer(token):
    commit = parse_commit(
        f"fix: x\n\nBody text.\n\n{token}: old flag\nwas removed\nRefs: #1"
    )
    assert commit.breaking is True
    assert commit.breaking_changes == ("old flag was removed",)


def test_parse_multiple_footers_and_crlf():
    commit = parse_commit("feat: x\r\n\r\nBREAKING CHANGE: a\r\nBREAKING-CHANGE: b\r\n")
    assert commit.breaking_changes == ("a", "b")


def test_footer_without_text_is_still_breaking():
    commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
    assert commit.breaking is True
    assert commit.breaking_changes == ()


@pytest.mark.parametrize(
    "message",
    [
        "fix: x\nBREAKING CHANGE: no blank line before",
        "fix: x\n\nThis is not a BREAKING CHANGE: really",
        "fix: x\n\nbreaking change: lower case",
    ],
)
def test_not_a_breaking_footer(message):
    assert parse_commit(message).breaking is False


@pytest.mark.parametrize(
    "header",
    ["Update README", "Merge branch 'main'", "feat:missing space", "feat(): empty scope"],
)
def test_non_conventional_commit(header):
    commit = parse_commit(header)
    assert commit == Commit(None, header)
    assert commit.conventional is False


def test_non_conventional_breaking_footer_is_kept():
    commit = parse_commit("Rework API\n\nBREAKING CHANGE: new shape")
    assert commit == Commit(None, "Rework API", None, True, ("new shape",))


@pytest.mark.parametrize("message", ["", "  \n "])
def test_blank_message_rejected(message):
    with pytest.raises(ValueError):
        parse_commit(message)


def test_non_string_message_rejected():
    with pytest.raises(TypeError):
        parse_commit(None)


@pytest.mark.parametrize(
    ("base", "commits", "expected"),
    [
        ("1.2.3", ["fix: a", "feat!: b"], "2.0.0"),
        ("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["docs: a", "random words"], "1.2.4"),
        ("1.2.3", [], "1.2.3"),
        ("0.4.2", ["feat!: a"], "0.5.0"),
        ("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
        ("0.4.2", ["feat: a"], "0.5.0"),
        ("0.4.2", ["fix: a"], "0.4.3"),
        ("0.0.1", ["chore: a"], "0.0.2"),
        ("v1.2.3-rc.1+build.5", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version(base, commits, expected):
    assert next_version(base, commits) == expected


@pytest.mark.parametrize("base", ["1.2", "01.2.3", "one", "", None])
def test_invalid_base_version(base):
    with pytest.raises(ValueError):
        next_version(base, [])


@pytest.mark.parametrize("commits", ["feat: a", [1]])
def test_invalid_commits(commits):
    with pytest.raises(TypeError):
        next_version("1.0.0", commits)


def test_render_grouped_in_order():
    commits = [
        "chore: tidy",
        "fix(cli): crash",
        "feat: search",
        "Update README",
        "feat(api)!: new auth\n\nBREAKING CHANGE: tokens\nexpire",
        "fix: typo",
    ]
    assert render_release_notes("2.0.0", commits) == (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n"
        "- **api:** new auth\n"
        "  - tokens expire\n\n"
        "### Features\n\n"
        "- search\n\n"
        "### Fixes\n\n"
        "- **cli:** crash\n"
        "- typo\n\n"
        "### Other Changes\n\n"
        "- tidy\n"
        "- Update README\n"
    )


def test_render_empty():
    assert render_release_notes("1.0.0", []) == "## 1.0.0\n\n_No notable changes._\n"


def test_render_blank_version_rejected():
    with pytest.raises(ValueError):
        render_release_notes(" ", [])


def test_build_release_accepts_generator():
    release = build_release("0.1.0", (message for message in ["feat: a"]))
    assert release.version == "0.2.0"
    assert release.notes == "## 0.2.0\n\n### Features\n\n- a\n"
