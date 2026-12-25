"""Tests for the Conventional Commits changelog and next-version builder."""

from __future__ import annotations

import pytest

from repo_ready.changelog_builder_d24e1_138 import (
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_and_bang_commits() -> None:
    assert parse_commit("Feat(api): add endpoint") == Commit(
        subject="add endpoint", type="feat", scope="api"
    )
    assert parse_commit("refactor(core)!: drop legacy") == Commit(
        subject="drop legacy", type="refactor", scope="core", breaking=True
    )
    assert parse_commit("fix(): typo").scope is None


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_parse_breaking_footer(token: str) -> None:
    message = f"fix: adjust\n\nSome body.\n\n{token}: config key\n  renamed\nRefs #12"
    commit = parse_commit(message)
    assert commit.breaking
    assert commit.breaking_notes == ("config key renamed",)


def test_parse_multiple_footers_after_other_footer() -> None:
    message = "feat: x\r\n\r\nRefs: 1\r\nBREAKING CHANGE: one\r\nBREAKING CHANGE: two"
    assert parse_commit(message).breaking_notes == ("one", "two")


@pytest.mark.parametrize(
    "message",
    [
        "fix: a\n\nbreaking change: lower case",
        "fix: a\nBREAKING CHANGE: no blank line",
        "fix: a\n\nThis mentions BREAKING CHANGE: inline",
    ],
)
def test_parse_ignores_non_footers(message: str) -> None:
    assert not parse_commit(message).breaking


@pytest.mark.parametrize("message", ["Update readme", "feat:missing space", "Merge branch 'x'"])
def test_parse_non_conventional(message: str) -> None:
    assert parse_commit(message) == Commit(subject=message)


def test_parse_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("base", "commits", "expected"),
    [
        ("1.2.3", ["feat!: x", "feat: y"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat: y"], "1.3.0"),
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["Update readme"], "1.2.4"),
        ("1.2.3", ["chore: a\n\nBREAKING CHANGE: b"], "2.0.0"),
        ("0.4.2", ["feat!: x"], "0.5.0"),
        ("0.4.2", ["feat: x"], "0.5.0"),
        ("0.4.2", ["fix: x"], "0.4.3"),
        ("0.0.1", ["fix: x\n\nBREAKING CHANGE: y"], "0.1.0"),
        ("v1.2.3-rc.1+build.5", [], "1.2.3"),
        ("1.2.3", ["", "  \n"], "1.2.3"),
    ],
)
def test_next_version(base: str, commits: list[str], expected: str) -> None:
    assert next_version(base, commits) == expected


@pytest.mark.parametrize("base", ["1.2", "01.2.3", "1.2.3-01", "latest", None])
def test_next_version_rejects_bad_base(base: object) -> None:
    with pytest.raises(ValueError):
        next_version(base, [])  # type: ignore[arg-type]


def test_single_string_commit_list_rejected() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", "feat: x")


def test_render_groups_in_order() -> None:
    commits = [
        "docs: guide",
        "fix(cli): exit code",
        "Tidy up",
        "feat: search",
        "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
    ]
    assert render_release_notes("2.0.0", commits) == (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
        "### Features\n\n- search\n\n"
        "### Fixes\n\n- **cli:** exit code\n\n"
        "### Other Changes\n\n- guide\n- Tidy up\n"
    )


def test_render_empty_and_blank_version() -> None:
    assert render_release_notes("1.0.0", []) == "## 1.0.0\n\n_No notable changes._\n"
    with pytest.raises(ValueError):
        render_release_notes(" ", [])


def test_build_changelog_accepts_generator() -> None:
    version, notes = build_changelog("0.1.0", (m for m in ["feat: a"]))
    assert version == "0.2.0"
    assert notes == "## 0.2.0\n\n### Features\n\n- a\n"
