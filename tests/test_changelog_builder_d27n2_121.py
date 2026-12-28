from __future__ import annotations

import pytest

from repo_ready.changelog_builder_d27n2_121 import (
    ParsedCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


# C1: parsing ---------------------------------------------------------------

def test_parses_type_scope_and_subject():
    c = parse_commit("feat(parser): add footer support")
    assert c.conventional is True
    assert c.type == "feat"
    assert c.scope == "parser"
    assert c.subject == "add footer support"
    assert c.breaking is False
    assert c.breaking_notes == ()


def test_type_is_lowercased_and_scope_optional():
    c = parse_commit("FIX: handle empty input")
    assert c.type == "fix"
    assert c.scope is None
    assert c.subject == "handle empty input"


def test_breaking_bang_marker_sets_breaking_without_footer():
    c = parse_commit("refactor(api)!: drop legacy endpoint")
    assert c.breaking is True
    assert c.type == "refactor"
    assert c.scope == "api"
    assert c.breaking_notes == ()


def test_body_and_footers_are_separated_from_subject():
    msg = "fix(core): correct offset\n\nLonger body text.\n\nReviewed-by: Ann\nRefs: #12"
    c = parse_commit(msg)
    assert c.subject == "correct offset"
    assert c.body == "Longer body text."
    assert c.footers == (("Reviewed-by", "Ann"), ("Refs", "#12"))


def test_non_conventional_message_is_not_raised_on():
    c = parse_commit("Update the readme\n\nSome details.")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.subject == "Update the readme"
    assert c.breaking is False
    assert c.body == "Some details."


def test_crlf_line_endings_are_normalized():
    c = parse_commit("feat: one\r\n\r\nBREAKING CHANGE: two\r\n")
    assert c.type == "feat"
    assert c.breaking is True
    assert c.breaking_notes == ("two",)


# C4: breaking footers ------------------------------------------------------

def test_breaking_change_footer_marks_commit_breaking():
    c = parse_commit("feat: new auth\n\nBREAKING CHANGE: tokens are now opaque")
    assert c.breaking is True
    assert c.breaking_notes == ("tokens are now opaque",)


def test_breaking_hyphen_footer_is_accepted():
    c = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old removed")
    assert c.breaking is True
    assert c.breaking_notes == ("--old removed",)


def test_multiline_breaking_footer_keeps_continuation_lines():
    msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
    c = parse_commit(msg)
    assert c.breaking_notes == ("first line\nsecond line",)


def test_breaking_footer_text_in_body_paragraph_is_not_a_footer():
    msg = "feat: x\n\nBREAKING CHANGE: mentioned\n\nThis paragraph follows."
    c = parse_commit(msg)
    assert c.breaking is False
    assert c.breaking_notes == ()


def test_non_breaking_footer_does_not_mark_breaking():
    c = parse_commit("feat: x\n\nRefs: #5")
    assert c.breaking is False


# C4: scoped commits --------------------------------------------------------

def test_scoped_commit_renders_scope_prefix():
    notes = render_release_notes("1.1.0", ["feat(cli): add --json"])
    assert "- **cli:** add --json" in notes


def test_unscoped_commit_renders_without_prefix():
    notes = render_release_notes("1.1.0", ["feat: add thing"])
    assert "- add thing" in notes
    assert "**" not in notes


def test_empty_scope_is_treated_as_no_scope():
    c = parse_commit("fix(): tidy")
    assert c.scope is None


# C4: non-conventional commits ----------------------------------------------

def test_non_conventional_commit_does_not_bump_version():
    assert next_version("1.2.3", ["Merge branch 'main'"]) == "1.2.3"


def test_non_conventional_commit_goes_to_other_changes():
    notes = render_release_notes("1.2.4", ["misc cleanup", "fix: real fix"])
    other = notes.split("### Other Changes")[1]
    assert "- misc cleanup" in other


def test_non_conventional_breaking_text_is_not_breaking():
    c = parse_commit("BREAKING CHANGE: nothing parsed here")
    assert c.conventional is False
    assert c.breaking is False


# C2: SemVer bumps -----------------------------------------------------------

@pytest.mark.parametrize(
    "base, commits, expected",
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["feat!: a"], "2.0.0"),
        ("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
        ("1.2.3", ["docs: a", "chore: b"], "1.2.3"),
        ("1.2.3", [], "1.2.3"),
        ("v1.2.3", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version_for_stable_releases(base, commits, expected):
    assert next_version(base, commits) == expected


# C2 / C4: 0.x pre-1.0 rules -------------------------------------------------

def test_zero_x_breaking_change_bumps_minor_and_resets_patch():
    assert next_version("0.2.3", ["feat!: remove thing"]) == "0.3.0"


def test_zero_x_breaking_footer_bumps_minor():
    assert next_version("0.2.3", ["fix: x\n\nBREAKING CHANGE: y"]) == "0.3.0"


def test_zero_x_feature_bumps_patch_not_minor():
    assert next_version("0.2.3", ["feat: new"]) == "0.2.4"


def test_zero_x_fix_bumps_patch():
    assert next_version("0.2.3", ["fix: patch"]) == "0.2.4"


def test_zero_x_no_releasable_commits_is_unchanged():
    assert next_version("0.2.3", ["docs: readme"]) == "0.2.3"


def test_one_zero_zero_breaking_bumps_major():
    assert next_version("1.0.0", ["feat!: x"]) == "2.0.0"


def test_next_version_accepts_parsed_commits():
    commits = [parse_commit("feat: a"), parse_commit("fix: b")]
    assert next_version("1.0.0", commits) == "1.1.0"


def test_parse_version_rejects_invalid_input():
    with pytest.raises(ValueError):
        parse_version("1.2")
    with pytest.raises(ValueError):
        parse_version("01.2.3")


# C3: release notes ----------------------------------------------------------

def test_release_notes_group_order_is_breaking_features_fixes_other():
    commits = [
        "docs: update guide",
        "fix: fix bug",
        "feat: add feature",
        "feat!: break api",
        "misc change",
    ]
    notes = render_release_notes("2.0.0", commits)
    i_break = notes.index("### Breaking Changes")
    i_feat = notes.index("### Features")
    i_fix = notes.index("### Fixes")
    i_other = notes.index("### Other Changes")
    assert i_break < i_feat < i_fix < i_other


def test_breaking_commit_appears_once_under_breaking_section():
    notes = render_release_notes("2.0.0", ["feat!: break api"])
    assert notes.count("break api") == 1
    assert "### Features" not in notes
    assert "### Breaking Changes" in notes


def test_release_notes_are_order_independent():
    commits = ["fix: b", "feat: z", "feat: a", "chore: q"]
    assert render_release_notes("1.0.1", commits) == render_release_notes(
        "1.0.1", list(reversed(commits))
    )


def test_release_notes_heading_with_date_and_empty_sections_omitted():
    notes = render_release_notes("1.0.1", ["fix: a"], date="2024-01-31")
    assert notes.startswith("## 1.0.1 - 2024-01-31\n")
    assert "### Features" not in notes
    assert "### Fixes\n\n- a\n" in notes


def test_release_notes_without_commits_states_no_changes():
    notes = render_release_notes("1.0.0", [])
    assert notes == "## 1.0.0\n\n_No notable changes._\n"


def test_parsed_commit_is_frozen():
    c = parse_commit("fix: a")
    assert isinstance(c, ParsedCommit)
    with pytest.raises(Exception):
        c.type = "feat"  # type: ignore[misc]
