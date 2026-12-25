import pytest

from repo_ready.changelog_builder_d24e1_377 import (
    ConventionalCommit,
    build_release_notes,
    determine_bump,
    next_version,
    parse_commit,
)


def test_parse_simple_feature():
    assert parse_commit("feat: add login") == ConventionalCommit(
        type="feat", scope=None, subject="add login", breaking=False
    )


def test_parse_scoped_commit_and_lowercases_type():
    commit = parse_commit("Fix(api): handle empty body")
    assert commit.type == "fix"
    assert commit.scope == "api"
    assert commit.subject == "handle empty body"
    assert commit.breaking is False


def test_parse_bang_marks_breaking_without_footer():
    commit = parse_commit("refactor(core)!: drop py3.8")
    assert commit.breaking is True
    assert commit.breaking_description is None


def test_parse_breaking_change_footer():
    message = "feat: new auth\n\nbody text\n\nBREAKING CHANGE: tokens are now opaque"
    commit = parse_commit(message)
    assert commit.breaking is True
    assert commit.breaking_description == "tokens are now opaque"
    assert commit.subject == "new auth"


def test_parse_breaking_change_hyphen_footer_with_continuation():
    message = "fix: x\n\nBREAKING-CHANGE: first line\nsecond line\nSigned-off-by: a"
    commit = parse_commit(message)
    assert commit.breaking is True
    assert commit.breaking_description == "first line\nsecond line"


def test_parse_crlf_and_surrounding_whitespace():
    commit = parse_commit("\r\n  feat(ui): button\r\n\r\n")
    assert commit.type == "feat"
    assert commit.scope == "ui"


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "just some text",
        "feat:missing-space",
        "feat(): empty scope",
        "feat add",
        "Merge branch 'main'",
    ],
)
def test_non_conventional_messages_return_none(message):
    assert parse_commit(message) is None


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit(None)


def test_next_version_patch_for_fix():
    assert next_version("1.2.3", ["fix: a"]) == "1.2.4"


def test_next_version_minor_for_feature():
    assert next_version("1.2.3", ["feat(x): a", "fix: b"]) == "1.3.0"


def test_next_version_major_for_breaking_footer():
    assert next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]) == "2.0.0"


def test_next_version_major_for_bang_breaking_overrides_feature():
    assert next_version("1.2.3", ["feat: a", "chore!: b"]) == "2.0.0"


def test_next_version_no_release_for_other_types_returns_base():
    assert next_version("1.2.3", ["chore: tidy", "docs: x", "random text"]) == "1.2.3"


def test_next_version_no_commits_returns_base():
    assert next_version("0.4.1", []) == "0.4.1"


def test_next_version_accepts_v_prefix():
    assert next_version("v1.0.0", ["fix: a"]) == "1.0.1"


@pytest.mark.parametrize(
    "base, commits, expected",
    [
        ("0.1.0", ["feat: a"], "0.1.1"),
        ("0.1.0", ["fix: a"], "0.1.1"),
        ("0.1.5", ["feat!: a"], "0.2.0"),
        ("0.1.5", ["fix: a\n\nBREAKING CHANGE: x"], "0.2.0"),
        ("0.0.3", ["feat: a"], "0.0.4"),
        ("0.0.3", ["feat!: a"], "0.1.0"),
        ("0.9.9", [], "0.9.9"),
    ],
)
def test_pre_1_0_bumps(base, commits, expected):
    assert next_version(base, commits) == expected


def test_determine_bump_levels():
    assert determine_bump("1.0.0", ["feat!: a"]) == "major"
    assert determine_bump("1.0.0", ["feat: a"]) == "minor"
    assert determine_bump("1.0.0", ["fix: a"]) == "patch"
    assert determine_bump("1.0.0", ["chore: a"]) is None
    assert determine_bump("0.3.0", ["feat!: a"]) == "minor"
    assert determine_bump("0.3.0", ["feat: a"]) == "patch"


@pytest.mark.parametrize("bad", ["1.2", "1.2.x", "01.2.3", "1.2.3-rc.1", "", "a.b.c"])
def test_invalid_base_version_raises(bad):
    with pytest.raises(ValueError):
        next_version(bad, ["fix: a"])


def test_invalid_base_version_type_raises():
    with pytest.raises(ValueError):
        next_version(None, [])


def test_non_string_commit_raises_type_error():
    with pytest.raises(TypeError):
        build_release_notes([None])


def test_release_notes_grouped_and_ordered():
    commits = [
        "chore: bump deps",
        "fix(db): close conn",
        "feat: add export",
        "Update readme without convention",
        "feat(api)!: rename endpoint\n\nBREAKING CHANGE: /v1 removed",
        "fix: typo",
    ]
    expected = (
        "## [2.0.0]\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api**: rename endpoint\n"
        "  - BREAKING CHANGE: /v1 removed\n"
        "\n"
        "### Features\n"
        "\n"
        "- add export\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **db**: close conn\n"
        "- typo\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- bump deps\n"
        "- Update readme without convention\n"
    )
    assert build_release_notes(commits, version="2.0.0") == expected


def test_release_notes_are_deterministic():
    commits = ["feat: a", "fix: b", "chore: c"]
    assert build_release_notes(commits) == build_release_notes(list(commits))


def test_release_notes_unreleased_heading_default():
    assert build_release_notes(["fix: a"]).startswith("## [Unreleased]\n")


def test_release_notes_empty_has_no_notable_changes():
    assert build_release_notes([]) == "## [Unreleased]\n\nNo notable changes.\n"


def test_release_notes_skip_blank_messages():
    assert build_release_notes(["", "   "]) == "## [Unreleased]\n\nNo notable changes.\n"
