"""Tests for the Conventional Commits changelog and next-version builder."""

from __future__ import annotations

import pytest

from repo_ready.changelog_builder_d25o2_071 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_breaking_header():
    assert parse_commit("Feat(api)!: drop v1") == Commit(
        type="feat", subject="drop v1", scope="api", breaking=True
    )


def test_parse_plain_and_blank_scope():
    assert parse_commit("fix: bug") == Commit(type="fix", subject="bug")
    assert parse_commit("fix(): bug").scope is None


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_parse_breaking_footer(token):
    commit = parse_commit(f"fix: x\n\nBody text.\n\n{token}: config moved\nto a new file\nRefs: #1")
    assert commit.breaking is True
    assert commit.breaking_note == "config moved to a new file"


def test_breaking_footer_after_other_footer_with_crlf():
    commit = parse_commit("fix: x\r\n\r\nRefs #12\r\nBREAKING CHANGE: gone\r\n")
    assert (commit.breaking, commit.breaking_note) == (True, "gone")


@pytest.mark.parametrize(
    "message",
    [
        "fix: x\n\nThis is not a\nBREAKING CHANGE: mid paragraph",
        "fix: x\n\nbreaking change: lower case",
        "fix: x\nBREAKING CHANGE: no blank line",
    ],
)
def test_not_a_breaking_footer(message):
    assert parse_commit(message).breaking is False


@pytest.mark.parametrize("header", ["Merge branch 'main'", "feat:missing space", "update docs"])
def test_parse_non_conventional(header):
    assert parse_commit(header) == Commit(type=None, subject=header)


def test_non_conventional_breaking_footer_is_honoured():
    assert parse_commit("rework\n\nBREAKING CHANGE: api").breaking is True


@pytest.mark.parametrize(
    ("base", "commits", "expected"),
    [
        ("1.2.3", ["feat!: x", "feat: y"], "2.0.0"),
        ("1.2.3", ["fix: x\n\nBREAKING CHANGE: y"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat(ui): b"], "1.3.0"),
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["Merge branch 'main'"], "1.2.4"),
        ("1.2.3", [], "1.2.3"),
        ("0.4.2", ["feat!: x"], "0.5.0"),
        ("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"], "0.5.0"),
        ("0.4.2", ["feat: x"], "0.5.0"),
        ("0.4.2", ["fix: x"], "0.4.3"),
        ("0.0.1", ["chore: x"], "0.0.2"),
        ("v1.2.3-rc.1+build.5", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version(base, commits, expected):
    assert next_version(base, commits) == expected


def test_next_version_accepts_parsed_commits_and_generators():
    assert next_version("1.0.0", (parse_commit(m) for m in ["feat: a"])) == "1.1.0"


@pytest.mark.parametrize("version", ["", "1.2", "01.2.3", "1.2.3.4", "x1.2.3"])
def test_invalid_version(version):
    with pytest.raises(ValueError):
        next_version(version, [])
    with pytest.raises(ValueError):
        render_release_notes(version, [])


@pytest.mark.parametrize(
    ("version", "commits"),
    [(None, []), ("1.0.0", "feat: a"), ("1.0.0", [None])],
)
def test_wrong_types(version, commits):
    with pytest.raises(TypeError):
        next_version(version, commits)


def test_blank_message():
    with pytest.raises(ValueError):
        parse_commit(" \n ")


def test_render_grouped_in_order():
    commits = [
        "docs: readme",
        "fix(cli): crash",
        "feat: search",
        "Merge branch 'main'",
        "feat(api)!: drop v1\n\nBREAKING CHANGE: use v2",
        "perf: faster",
    ]
    expected = (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n"
        "- **api:** drop v1\n"
        "  - use v2\n\n"
        "### Features\n\n"
        "- search\n\n"
        "### Fixes\n\n"
        "- **cli:** crash\n"
        "- faster\n\n"
        "### Other Changes\n\n"
        "- readme\n"
        "- Merge branch 'main'\n"
    )
    assert render_release_notes("v2.0.0", commits) == expected
    assert render_release_notes("2.0.0", commits) == expected


def test_render_empty():
    assert render_release_notes("1.0.0", []) == "## 1.0.0\n\n_No notable changes._\n"
