from __future__ import annotations

import pytest

from repo_ready.changelog_builder_m23_d02 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


# --- parse_commit -----------------------------------------------------------


def test_parse_plain_subject() -> None:
    commit = parse_commit("fix: handle empty input")
    assert commit == ConventionalCommit(type="fix", description="handle empty input")
    assert commit.breaking is False
    assert commit.scope is None
    assert commit.group == "Fixes"


def test_parse_scope_and_type_is_lowercased() -> None:
    commit = parse_commit("Feat(parser):  add footers ")
    assert commit is not None
    assert commit.type == "feat"
    assert commit.scope == "parser"
    assert commit.description == "add footers"
    assert commit.group == "Features"


def test_parse_blank_scope_becomes_none() -> None:
    commit = parse_commit("chore( ): tidy")
    assert commit is not None
    assert commit.scope is None


def test_parse_bang_marks_breaking() -> None:
    commit = parse_commit("feat(api)!: drop v1 endpoints")
    assert commit is not None
    assert commit.breaking is True
    assert commit.breaking_note is None
    assert commit.group == "Breaking Changes"


def test_parse_breaking_change_footer() -> None:
    message = "fix: rework config\n\nBody text.\n\nBREAKING CHANGE: the key was renamed"
    commit = parse_commit(message)
    assert commit is not None
    assert commit.breaking is True
    assert commit.breaking_note == "the key was renamed"
    assert commit.description == "rework config"


def test_parse_breaking_hyphen_footer_with_continuation() -> None:
    message = "feat: x\n\nBREAKING-CHANGE: first line\n  second line\n"
    commit = parse_commit(message)
    assert commit is not None
    assert commit.breaking is True
    assert commit.breaking_note == "first line second line"


def test_parse_footer_must_be_uppercase() -> None:
    commit = parse_commit("fix: x\n\nbreaking change: nope")
    assert commit is not None
    assert commit.breaking is False


def test_parse_footer_in_subject_is_not_a_footer() -> None:
    commit = parse_commit("fix: BREAKING CHANGE: inline")
    assert commit is not None
    assert commit.breaking is False


def test_parse_empty_footer_still_breaking() -> None:
    commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
    assert commit is not None
    assert commit.breaking is True
    assert commit.breaking_note == ""


def test_parse_crlf_message() -> None:
    commit = parse_commit("fix(core): y\r\n\r\nBREAKING CHANGE: z\r\n")
    assert commit is not None
    assert commit.scope == "core"
    assert commit.breaking_note == "z"


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "just a sentence",
        "Merge branch 'main'",
        "fix:no-space",
        "fix:",
        "fix(scope: missing close",
        "1fix: starts with digit",
    ],
)
def test_parse_non_conventional_returns_none(message: str) -> None:
    assert parse_commit(message) is None


def test_parse_non_string_raises() -> None:
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


# --- next_version -----------------------------------------------------------


def test_next_version_no_commits_unchanged() -> None:
    assert next_version("1.2.3", []) == "1.2.3"


def test_next_version_only_non_conventional_unchanged() -> None:
    assert next_version("1.2.3", ["Merge branch 'x'", "wip"]) == "1.2.3"


def test_next_version_patch_for_other_types() -> None:
    assert next_version("1.2.3", ["fix: a", "docs: b"]) == "1.2.4"


def test_next_version_minor_for_feature() -> None:
    assert next_version("1.2.3", ["fix: a", "feat(ui): b"]) == "1.3.0"


def test_next_version_major_for_breaking_footer() -> None:
    assert next_version("1.2.3", ["feat: a", "fix: b\n\nBREAKING CHANGE: c"]) == "2.0.0"


def test_next_version_major_for_bang() -> None:
    assert next_version("1.2.3", ["chore!: drop py3.8"]) == "2.0.0"


def test_next_version_accepts_v_prefix_and_drops_prerelease() -> None:
    assert next_version("v1.2.3-rc.1+build", ["fix: a"]) == "1.2.4"


@pytest.mark.parametrize("base", ["", "1.2", "1.2.3.4", "a.b.c", "01.2.3", None])
def test_next_version_invalid_base_raises(base) -> None:
    with pytest.raises(ValueError):
        next_version(base, ["fix: a"])


def test_next_version_messages_string_raises() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")


def test_next_version_non_string_message_raises() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a", None])  # type: ignore[list-item]


# --- 0.x pre-1.0 rules ------------------------------------------------------


def test_zero_breaking_bumps_minor_not_major() -> None:
    assert next_version("0.4.7", ["feat!: rewrite"]) == "0.5.0"


def test_zero_breaking_footer_bumps_minor() -> None:
    assert next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: b"]) == "0.5.0"


def test_zero_feature_bumps_minor() -> None:
    assert next_version("0.4.7", ["feat: a", "fix: b"]) == "0.5.0"


def test_zero_fix_bumps_patch() -> None:
    assert next_version("0.4.7", ["fix: a"]) == "0.4.8"


def test_zero_other_bumps_patch() -> None:
    assert next_version("0.0.0", ["chore: a"]) == "0.0.1"


def test_zero_never_reaches_one_automatically() -> None:
    assert next_version("0.9.9", ["feat!: a"]) == "0.10.0"


def test_zero_unchanged_without_commits() -> None:
    assert next_version("0.4.7", []) == "0.4.7"


# --- render_release_notes ---------------------------------------------------


def test_render_groups_in_fixed_order_and_is_deterministic() -> None:
    messages = [
        "chore: bump deps",
        "fix(core): null check",
        "feat: add export",
        "docs: readme",
        "feat!: remove legacy",
        "perf: faster",
        "fix: typo",
    ]
    expected = (
        "## [2.0.0] - 2026-01-02\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- remove legacy\n"
        "\n"
        "### Features\n"
        "\n"
        "- add export\n"
        "\n"
        "### Fixes\n"
        "\n"
        "- **core:** null check\n"
        "- typo\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- bump deps\n"
        "- readme\n"
        "- faster\n"
    )
    first = render_release_notes("2.0.0", messages, "2026-01-02")
    assert first == expected
    assert render_release_notes("2.0.0", messages, "2026-01-02") == first


def test_render_breaking_footer_note_is_listed() -> None:
    text = render_release_notes("1.0.0", ["fix(api): x\n\nBREAKING CHANGE: gone"])
    assert text == (
        "## [1.0.0]\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** x\n"
        "  - gone\n"
    )


def test_render_without_date_or_commits() -> None:
    assert render_release_notes("0.1.0", []) == (
        "## [0.1.0]\n\n_No notable changes._\n"
    )


def test_render_ignores_non_conventional() -> None:
    text = render_release_notes("0.1.1", ["Merge branch 'x'"])
    assert "Other Changes" not in text
    assert "No notable changes" in text


@pytest.mark.parametrize("version", ["", "   ", None])
def test_render_blank_version_raises(version) -> None:
    with pytest.raises(ValueError):
        render_release_notes(version, [])  # type: ignore[arg-type]


@pytest.mark.parametrize("date", ["2026-13-01", "2026-02-30", "26-01-01", "", 20260101])
def test_render_invalid_date_raises(date) -> None:
    with pytest.raises(ValueError):
        render_release_notes("1.0.0", [], date)  # type: ignore[arg-type]


def test_render_messages_string_raises() -> None:
    with pytest.raises(TypeError):
        render_release_notes("1.0.0", "fix: a")
