"""Tests for the Conventional Commits changelog builder."""

from __future__ import annotations

import pytest

from repo_ready.changelog_builder_m23_c02 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def test_parse_scoped_breaking_commit():
    assert parse_commit("Feat(api)!: drop v1") == Commit(
        type="feat", subject="drop v1", scope="api", breaking=True
    )


def test_parse_plain_and_blank_scope():
    assert parse_commit("fix: handle empty") == Commit(type="fix", subject="handle empty")
    assert parse_commit("fix( ): x").scope is None


@pytest.mark.parametrize("token", ["BREAKING CHANGE", "BREAKING-CHANGE"])
def test_breaking_footer(token):
    commit = parse_commit(f"fix: x\n\nbody text\n\n{token}: config moved\nto TOML\nRefs #12")
    assert commit.breaking
    assert commit.breaking_notes == ("config moved to TOML",)


def test_breaking_footer_after_other_footer():
    commit = parse_commit("fix: x\n\nRefs: #1\nBREAKING CHANGE: gone")
    assert commit.breaking_notes == ("gone",)


@pytest.mark.parametrize(
    "message",
    [
        "fix: x\n\nThis is not a BREAKING CHANGE: really",
        "fix: x\n\nsome body\nBREAKING CHANGE: mid-paragraph",
        "fix: x\n\nbreaking change: lower case",
    ],
)
def test_text_that_is_not_a_breaking_footer(message):
    assert not parse_commit(message).breaking


@pytest.mark.parametrize("message", ["Update README", "feat:missing space", "Merge branch 'x'"])
def test_non_conventional(message):
    commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
    assert commit == Commit(type=None, subject=message)
    assert not commit.conventional
    assert commit.group == "Other Changes"


@pytest.mark.parametrize(
    ("base", "messages", "expected"),
    [
        ("1.2.3", ["fix: a", "feat!: b"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["Update README"], "1.2.4"),
        ("1.2.3", [], "1.2.3"),
        ("0.4.2", ["feat!: b"], "0.5.0"),
        ("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
        ("0.4.2", ["feat: b"], "0.5.0"),
        ("0.4.2", ["fix: a"], "0.4.3"),
        ("0.0.1", ["fix!: a"], "0.1.0"),
        ("v1.2.3-rc.1+build.5", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version(base, messages, expected):
    assert next_version(base, messages) == expected


@pytest.mark.parametrize("base", ["1.2", "01.2.3", "1.2.3.4", "", "latest"])
def test_invalid_base_version(base):
    with pytest.raises(ValueError):
        next_version(base, [])


def test_input_errors():
    with pytest.raises(TypeError):
        next_version(123, [])
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")
    with pytest.raises(TypeError):
        parse_commit(None)
    with pytest.raises(ValueError):
        parse_commit("  \n ")
    with pytest.raises(ValueError):
        render_release_notes(" ", [])
    with pytest.raises(TypeError):
        render_release_notes(None, [])


def test_render_group_order_and_input_order():
    messages = [
        "Update README",
        "fix: first fix",
        "feat(cli): add flag",
        "refactor!: remove old\n\nBREAKING CHANGE: use new",
        "fix: second fix",
    ]
    assert render_release_notes("2.0.0", messages) == (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n- remove old\n  - use new\n\n"
        "### Features\n\n- **cli:** add flag\n\n"
        "### Fixes\n\n- first fix\n- second fix\n\n"
        "### Other Changes\n\n- Update README\n"
    )


def test_render_empty():
    assert render_release_notes("1.0.0", []) == "## 1.0.0\n\n_No notable changes._\n"


def test_build_release_accepts_generator():
    release = build_release("0.1.0", (m for m in ["feat: a"]))
    assert release.version == "0.2.0"
    assert release.notes == "## 0.2.0\n\n### Features\n\n- a\n"
