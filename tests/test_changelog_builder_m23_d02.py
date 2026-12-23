"""Tests for the Conventional Commits changelog builder."""

from __future__ import annotations

import pytest

from repo_ready.changelog_builder_m23_d02 import (
    ChangelogResult,
    ParsedCommit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_commit():
    assert parse_commit("Feat(api): add search") == ParsedCommit(
        type="feat", subject="add search", scope="api"
    )


def test_parse_bang_marks_breaking():
    commit = parse_commit("refactor(core)!: drop legacy loader")
    assert commit.breaking
    assert commit.scope == "core"
    assert commit.breaking_description is None


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_parse_breaking_footer(token):
    message = f"fix: tidy\n\nBody text.\n\n{token}: config key\nwas renamed\nRefs: #12"
    commit = parse_commit(message)
    assert commit.breaking
    assert commit.breaking_description == "config key was renamed"


def test_breaking_footer_after_other_footer_with_crlf():
    commit = parse_commit("fix: a\r\n\r\nRefs #3\r\nBREAKING CHANGE: gone\r\n")
    assert commit.breaking_description == "gone"


@pytest.mark.parametrize(
    "message",
    [
        "fix: a\n\nThis is not a BREAKING CHANGE: really",
        "fix: a\n\nSome body\nBREAKING CHANGE: inside body paragraph",
        "fix: a\nBREAKING CHANGE: no blank line",
        "fix: a\n\nbreaking change: lower case",
    ],
)
def test_text_that_is_not_a_breaking_footer(message):
    assert not parse_commit(message).breaking


@pytest.mark.parametrize("header", ["Update readme", "feat:no space", "feat(): x", "feat: "])
def test_parse_non_conventional(header):
    commit = parse_commit(header)
    assert not commit.conventional
    assert commit.subject == header.strip()
    assert commit.group == "Other Changes"


def test_non_conventional_with_breaking_footer():
    commit = parse_commit("Rewrite\n\nBREAKING CHANGE: new format")
    assert not commit.conventional
    assert commit.breaking


@pytest.mark.parametrize(
    ("base", "messages", "expected"),
    [
        ("1.2.3", ["fix: a", "feat!: b"], "2.0.0"),
        ("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["Merge branch"], "1.2.4"),
        ("1.2.3", [], "1.2.3"),
        ("0.4.2", ["feat!: b"], "0.5.0"),
        ("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
        ("0.4.2", ["feat: b"], "0.5.0"),
        ("0.4.2", ["fix: a"], "0.4.3"),
        ("0.0.1", ["feat!: b"], "0.1.0"),
        ("v1.2.3-rc.1+build.5", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version(base, messages, expected):
    assert next_version(base, messages) == expected


@pytest.mark.parametrize("bad", ["", "1.2", "01.2.3", "1.2.3\n", " 1.2.3", "1.2.3-01", None])
def test_invalid_version(bad):
    with pytest.raises(ValueError):
        next_version(bad, ["fix: a"])
    with pytest.raises(ValueError):
        render_release_notes(bad, [])


@pytest.mark.parametrize("bad", ["fix: a", [None], [b"fix: a"]])
def test_invalid_message_types(bad):
    with pytest.raises(TypeError):
        next_version("1.0.0", bad)


def test_blank_message():
    with pytest.raises(ValueError):
        parse_commit(" \n ")


def test_render_groups_in_order():
    messages = [
        "docs: explain",
        "fix(cli): exit code",
        "feat: search",
        "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
        "Bump things",
        "perf: faster scan",
    ]
    assert render_release_notes("v2.0.0", messages) == (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** new auth\n"
        "  - tokens expire\n"
        "\n"
        "### Features\n"
        "\n"
        "- search\n"
        "\n"
        "### Fixes\n"
        "\n"
        "- **cli:** exit code\n"
        "- faster scan\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- explain\n"
        "- Bump things\n"
    )


def test_build_changelog_accepts_a_generator():
    result = build_changelog("0.1.0", (message for message in ["feat: a"]))
    assert result == ChangelogResult("0.2.0", "## 0.2.0\n\n### Features\n\n- a\n")


def test_build_changelog_without_commits():
    assert build_changelog("1.0.0", []) == ChangelogResult(
        "1.0.0", "## 1.0.0\n\n_No notable changes._\n"
    )
