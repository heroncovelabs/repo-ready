"""Tests for the Conventional Commits changelog and version builder."""

from __future__ import annotations

import pytest

from repo_ready.changelog_builder_m23_d02 import (
    ParsedCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_commit() -> None:
    assert parse_commit("Feat(api): add endpoint") == ParsedCommit(
        subject="add endpoint", type="feat", scope="api"
    )


def test_parse_bang_and_blank_scope() -> None:
    commit = parse_commit("refactor()!: drop legacy path")
    assert commit.breaking is True
    assert commit.scope is None
    assert commit.breaking_description is None


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_parse_breaking_footer(token: str) -> None:
    message = f"fix: tidy\n\nBody text.\n\nRefs: #1\n{token}: config moved\nto a new file\nReviewed-by: A"
    commit = parse_commit(message)
    assert commit.breaking is True
    assert commit.breaking_description == "config moved to a new file"
    assert commit.subject == "tidy"


@pytest.mark.parametrize(
    "message",
    [
        "fix: a\n\nThis is not a\nBREAKING CHANGE: just prose",
        "fix: a\nBREAKING CHANGE: no blank line",
        "fix: a\n\nbreaking change: lower case",
    ],
)
def test_non_footer_text_is_not_breaking(message: str) -> None:
    assert parse_commit(message).breaking is False


@pytest.mark.parametrize("header", ["Update readme", "feat:no space", "Merge branch 'x'"])
def test_parse_non_conventional(header: str) -> None:
    commit = parse_commit(header)
    assert commit == ParsedCommit(subject=header)
    assert commit.conventional is False
    assert commit.group == "Other Changes"


def test_parse_errors() -> None:
    with pytest.raises(ValueError):
        parse_commit(" \n ")
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("base", "commits", "expected"),
    [
        ("1.2.3", ["feat!: x", "feat: y"], "2.0.0"),
        ("1.2.3", ["fix: x", "feat: y"], "1.3.0"),
        ("1.2.3", ["fix: x"], "1.2.4"),
        ("1.2.3", ["random words"], "1.2.4"),
        ("0.2.3", ["feat!: x"], "0.3.0"),
        ("0.2.3", ["fix: x\n\nBREAKING CHANGE: y"], "0.3.0"),
        ("0.2.3", ["feat: x"], "0.3.0"),
        ("0.2.3", ["fix: x"], "0.2.4"),
        ("0.0.0", ["chore: x"], "0.0.1"),
        ("v1.2.3-rc.1+build.5", [], "1.2.3"),
    ],
)
def test_next_version(base: str, commits: list[str], expected: str) -> None:
    assert next_version(base, commits) == expected


@pytest.mark.parametrize("base", ["", "1.2", "01.2.3", "1.2.3.4"])
def test_next_version_rejects_invalid_base(base: str) -> None:
    with pytest.raises(ValueError):
        next_version(base, [])


def test_wrong_argument_types() -> None:
    with pytest.raises(TypeError):
        next_version(1, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_version("1.0.0", "feat: x")
    with pytest.raises(TypeError):
        render_release_notes("1.0.0", [3])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        render_release_notes(" ", [])


def test_render_groups_in_order() -> None:
    commits = [
        "docs: explain",
        "fix(cli): exit code",
        "feat: search",
        "Loose message",
        "feat(db)!: new schema\n\nBREAKING CHANGE: run migrations",
    ]
    assert render_release_notes("2.0.0", commits) == (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n- **db:** new schema\n  - run migrations\n\n"
        "### Features\n\n- search\n\n"
        "### Fixes\n\n- **cli:** exit code\n\n"
        "### Other Changes\n\n- explain\n- Loose message\n"
    )


def test_render_empty() -> None:
    assert render_release_notes("1.0.0", []) == "## 1.0.0\n\n_No notable changes._\n"


def test_build_release_consumes_iterator_once() -> None:
    release = build_release("0.1.0", iter(["feat: a"]))
    assert release.version == "0.2.0"
    assert release.notes == "## 0.2.0\n\n### Features\n\n- a\n"
