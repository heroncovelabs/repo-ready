"""Tests for the Conventional Commits changelog builder."""

from __future__ import annotations

import pytest

from repo_ready.changelog_builder_d25o1_176 import (
    Changelog,
    ParsedCommit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_commit() -> None:
    assert parse_commit("Feat(api): add search") == ParsedCommit(
        type="feat", scope="api", subject="add search"
    )


def test_parse_blank_scope_and_bang() -> None:
    assert parse_commit("fix()!: drop field") == ParsedCommit(
        type="fix", subject="drop field", breaking=True
    )


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_parse_breaking_footer(token: str) -> None:
    message = f"refactor: rework\r\n\r\nBody text.\r\n\r\n{token}: config moved\r\nto TOML\r\nRefs: #1"
    commit = parse_commit(message)
    assert commit.breaking
    assert commit.breaking_notes == ("config moved to TOML",)


def test_parse_footer_after_other_footer_and_multiple_notes() -> None:
    commit = parse_commit("fix: x\n\nRefs #2\nBREAKING CHANGE: one\nBREAKING CHANGE: two")
    assert commit.breaking_notes == ("one", "two")


def test_empty_footer_value_is_still_breaking() -> None:
    commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
    assert commit.breaking
    assert commit.breaking_notes == ()


@pytest.mark.parametrize(
    "body",
    [
        "\n\nThis is not a BREAKING CHANGE: really",
        "\n\nSome prose\nBREAKING CHANGE: mid paragraph",
        "\n\nbreaking change: lower case",
    ],
)
def test_body_text_is_not_a_breaking_footer(body: str) -> None:
    assert not parse_commit("fix: x" + body).breaking


@pytest.mark.parametrize("header", ["Merge branch 'main'", "feat:no space", "feat: "])
def test_parse_non_conventional(header: str) -> None:
    assert parse_commit(header) == ParsedCommit(type=None, subject=header.strip())


def test_non_conventional_with_breaking_footer() -> None:
    commit = parse_commit("Rewrite\n\nBREAKING CHANGE: all new")
    assert commit.type is None
    assert commit.breaking


def test_parse_errors() -> None:
    with pytest.raises(ValueError):
        parse_commit(" \n ")
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("base", "commits", "expected"),
    [
        ("1.2.3", ["feat!: x", "feat: y"], "2.0.0"),
        ("1.2.3", ["fix: y\n\nBREAKING CHANGE: z"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["update stuff"], "1.2.4"),
        ("1.2.3", [], "1.2.3"),
        ("0.4.2", ["feat!: x"], "0.5.0"),
        ("0.4.2", ["fix: y\n\nBREAKING CHANGE: z"], "0.5.0"),
        ("0.4.2", ["feat: b"], "0.5.0"),
        ("0.4.2", ["fix: a"], "0.4.3"),
        ("0.0.0", ["chore: a"], "0.0.1"),
        ("v1.2.3-rc.1+build.5", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version(base: str, commits: list[str], expected: str) -> None:
    assert next_version(base, commits) == expected


@pytest.mark.parametrize("base", ["1.2", "01.2.3", "", None])
def test_next_version_rejects_bad_base(base: str) -> None:
    with pytest.raises(ValueError):
        next_version(base, [])


@pytest.mark.parametrize("commits", ["feat: a", [1]])
def test_wrongly_typed_commits(commits: object) -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", commits)  # type: ignore[arg-type]


def test_render_groups_in_order() -> None:
    commits = [
        "chore: tidy",
        "fix(cli): exit code",
        "Merge branch 'x'",
        "feat: search",
        "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
        "perf: faster",
    ]
    assert render_release_notes("2.0.0", commits) == (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
        "### Features\n\n- search\n\n"
        "### Fixes\n\n- **cli:** exit code\n- faster\n\n"
        "### Other Changes\n\n- tidy\n- Merge branch 'x'\n"
    )


def test_render_empty_and_blank_version() -> None:
    assert render_release_notes("1.0.0", []) == "## 1.0.0\n\n_No notable changes._\n"
    with pytest.raises(ValueError):
        render_release_notes("  ", [])


def test_build_changelog_accepts_generator() -> None:
    result = build_changelog("0.1.0", (message for message in ["feat: a"]))
    assert result == Changelog(version="0.2.0", notes="## 0.2.0\n\n### Features\n\n- a\n")
