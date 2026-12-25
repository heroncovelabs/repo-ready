import pytest

from repo_ready.changelog_builder_d24e1_289 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


# --- parse_commit -----------------------------------------------------------


def test_parse_basic_type_and_subject():
    commit = parse_commit("feat: add login")
    assert commit.type == "feat"
    assert commit.scope is None
    assert commit.subject == "add login"
    assert commit.breaking is False
    assert commit.conventional is True


def test_parse_scope_and_type_is_lowercased():
    commit = parse_commit("Fix(api): handle nulls")
    assert commit.type == "fix"
    assert commit.scope == "api"
    assert commit.subject == "handle nulls"


def test_parse_breaking_bang():
    commit = parse_commit("feat(core)!: drop python 3.8")
    assert commit.breaking is True
    assert commit.scope == "core"
    assert commit.breaking_description is None


def test_parse_breaking_change_footer():
    message = "feat: new config\n\nBody text.\n\nBREAKING CHANGE: config keys renamed"
    commit = parse_commit(message)
    assert commit.breaking is True
    assert commit.breaking_description == "config keys renamed"
    assert commit.subject == "new config"


def test_parse_breaking_change_hyphen_footer_token():
    commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
    assert commit.breaking is True
    assert commit.breaking_description == "removed y"


def test_parse_multiline_breaking_footer_continuation():
    message = "feat: a\n\nBREAKING CHANGE: first line\nsecond line\nRefs: #12"
    commit = parse_commit(message)
    assert commit.breaking_description == "first line\nsecond line"
    assert ("Refs", "#12") in commit.footers


def test_parse_non_breaking_footer_does_not_mark_breaking():
    commit = parse_commit("fix: a\n\nReviewed-by: Z")
    assert commit.breaking is False
    assert commit.footers == (("Reviewed-by", "Z"),)


def test_parse_crlf_message():
    commit = parse_commit("feat(ui): Button\r\n\r\nBREAKING CHANGE: gone\r\n")
    assert commit.type == "feat"
    assert commit.scope == "ui"
    assert commit.breaking is True
    assert commit.breaking_description == "gone"


def test_parse_non_conventional_message():
    commit = parse_commit("Update README badges")
    assert commit.type is None
    assert commit.scope is None
    assert commit.breaking is False
    assert commit.conventional is False
    assert commit.subject == "Update README badges"


def test_parse_non_conventional_with_bad_separator():
    commit = parse_commit("feat-add thing")
    assert commit.conventional is False
    assert commit.subject == "feat-add thing"


def test_parse_colon_without_space_is_not_conventional():
    assert parse_commit("feat:no space").conventional is False


def test_parse_empty_scope_and_empty_subject_are_not_conventional():
    assert parse_commit("feat(): x").scope == ""
    assert parse_commit("feat: ").conventional is False


def test_parse_empty_message_is_non_conventional():
    commit = parse_commit("")
    assert commit.conventional is False
    assert commit.subject == ""


def test_parse_non_string_raises_type_error():
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


def test_commit_is_frozen_dataclass():
    commit = parse_commit("fix: x")
    assert isinstance(commit, ConventionalCommit)
    with pytest.raises(Exception):
        commit.subject = "y"  # type: ignore[misc]


# --- next_version -----------------------------------------------------------


def test_patch_bump_for_fix():
    assert next_version("1.2.3", ["fix: a"]) == "1.2.4"


def test_minor_bump_for_feature():
    assert next_version("1.2.3", ["feat: a", "fix: b"]) == "1.3.0"


def test_major_bump_for_breaking_bang():
    assert next_version("1.2.3", ["feat!: a", "feat: b"]) == "2.0.0"


def test_major_bump_for_breaking_footer():
    assert next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]) == "2.0.0"


def test_scoped_commits_bump_like_unscoped():
    assert next_version("1.0.0", ["feat(api): x"]) == "1.1.0"
    assert next_version("1.0.0", ["fix(api): x"]) == "1.0.1"
    assert next_version("1.0.0", ["refactor(api)!: x"]) == "2.0.0"


def test_non_conventional_commits_do_not_bump():
    assert next_version("1.2.3", ["Update docs", "WIP"]) == "1.2.3"


def test_other_types_do_not_bump():
    assert next_version("1.2.3", ["docs: x", "chore: y"]) == "1.2.3"


def test_no_commits_returns_base():
    assert next_version("0.4.1", []) == "0.4.1"


def test_leading_v_is_accepted_and_dropped():
    assert next_version("v1.0.0", ["fix: x"]) == "1.0.1"


@pytest.mark.parametrize(
    "commits, expected",
    [
        (["feat!: drop api"], "0.2.0"),
        (["fix: a\n\nBREAKING CHANGE: b"], "0.2.0"),
        (["feat: new"], "0.2.0"),
        (["fix: a"], "0.1.3"),
        (["docs: x"], "0.1.2"),
    ],
)
def test_zero_x_bumps(commits, expected):
    assert next_version("0.1.2", commits) == expected


def test_zero_x_breaking_resets_patch():
    assert next_version("0.3.7", ["feat!: x"]) == "0.4.0"


def test_zero_zero_breaking_bumps_minor_not_major():
    assert next_version("0.0.5", ["fix!: x"]) == "0.1.0"


def test_bump_level_ranks_highest():
    assert bump_level(["fix: a", "feat: b"]) == "minor"
    assert bump_level(["feat: b", "fix!: a"]) == "major"
    assert bump_level(["docs: a"]) is None
    assert bump_level([]) is None


def test_accepts_parsed_commits():
    commits = [parse_commit("feat: a")]
    assert next_version("1.0.0", commits) == "1.1.0"


@pytest.mark.parametrize(
    "base",
    ["1.2", "1.2.3.4", "a.b.c", "01.2.3", "1.02.3", "1.2.3-rc1", "", "-1.0.0", "1.-2.0"],
)
def test_invalid_base_version_raises(base):
    with pytest.raises(ValueError):
        next_version(base, ["fix: x"])


def test_non_string_base_version_raises():
    with pytest.raises(ValueError):
        next_version(None, [])  # type: ignore[arg-type]


# --- render_release_notes ---------------------------------------------------


def test_render_groups_in_order():
    commits = [
        "docs: readme",
        "fix: crash",
        "feat: login",
        "feat!: drop v1",
        "Random message",
    ]
    notes = render_release_notes("2.0.0", commits, date="2026-01-02")
    assert notes == (
        "## [2.0.0] - 2026-01-02\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- drop v1\n"
        "\n"
        "### Features\n"
        "\n"
        "- login\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Random message\n"
        "- readme\n"
    )


def test_render_scope_prefix_and_breaking_footer_listed_once():
    commits = ["feat(api): new endpoint\n\nBREAKING CHANGE: v1 removed"]
    notes = render_release_notes("1.0.0", commits)
    assert notes.count("new endpoint") == 1
    assert "### Breaking Changes" in notes
    assert "### Features" not in notes
    assert "- **api:** new endpoint" in notes


def test_render_is_order_independent():
    commits = ["fix: b", "feat: a", "fix(x): a", "chore: z"]
    first = render_release_notes("1.0.0", commits)
    second = render_release_notes("1.0.0", list(reversed(commits)))
    assert first == second


def test_render_omits_empty_sections():
    notes = render_release_notes("0.1.1", ["fix: only"])
    assert "### Features" not in notes
    assert "### Breaking Changes" not in notes
    assert "### Bug Fixes" in notes
    assert notes.endswith("- only\n")


def test_render_without_commits_has_heading_only():
    assert render_release_notes("1.0.0", []) == "## [1.0.0]\n"


def test_render_without_date_has_no_date_suffix():
    assert render_release_notes("1.0.0", []).startswith("## [1.0.0]\n")


def test_render_accepts_v_prefixed_version():
    assert render_release_notes("v1.0.0", []) == "## [1.0.0]\n"


@pytest.mark.parametrize("date", ["2026-02-30", "26-01-01", "2026/01/01", "", "2026-1-01"])
def test_render_rejects_invalid_date(date):
    with pytest.raises(ValueError):
        render_release_notes("1.0.0", [], date=date)


def test_render_rejects_invalid_version():
    with pytest.raises(ValueError):
        render_release_notes("1.0", [])


def test_render_breaking_zero_x_notes():
    notes = render_release_notes("0.2.0", ["feat!: remove flag"], date="2026-03-04")
    assert notes.startswith("## [0.2.0] - 2026-03-04\n")
    assert "### Breaking Changes\n\n- remove flag\n" in notes
