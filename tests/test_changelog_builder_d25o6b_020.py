from __future__ import annotations

import pytest

from repo_ready.changelog_builder_d25o6b_020 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


# --- C1: parsing -----------------------------------------------------------

def test_parse_plain_header_extracts_type_and_subject():
    commit = parse_commit("feat: add export button")
    assert commit.conventional
    assert commit.type == "feat"
    assert commit.scope is None
    assert commit.subject == "add export button"
    assert commit.breaking is False
    assert commit.breaking_description is None


def test_parse_header_with_bang_marks_breaking():
    commit = parse_commit("refactor!: drop legacy loader")
    assert commit.type == "refactor"
    assert commit.breaking is True
    assert commit.breaking_description is None


def test_parse_body_and_footers_are_separated_from_subject():
    message = "fix: handle empty input\n\nLonger explanation here.\n\nRefs: #12\nReviewed-by: Ann"
    commit = parse_commit(message)
    assert commit.subject == "handle empty input"
    assert commit.body == "Longer explanation here."
    assert commit.footers == (("Refs", "#12"), ("Reviewed-by", "Ann"))


# --- Breaking footers ------------------------------------------------------

def test_breaking_change_footer_marks_commit_breaking_with_description():
    message = "feat: new config format\n\nBREAKING CHANGE: config.yaml keys are renamed"
    commit = parse_commit(message)
    assert commit.type == "feat"
    assert commit.breaking is True
    assert commit.breaking_description == "config.yaml keys are renamed"


def test_breaking_change_footer_accepts_hyphenated_token():
    commit = parse_commit("fix: tighten parser\n\nBREAKING-CHANGE: strict mode is default")
    assert commit.breaking is True
    assert commit.breaking_description == "strict mode is default"


def test_breaking_footer_multiline_value_is_kept():
    message = "feat: api\n\nBREAKING CHANGE: the old call\nno longer works"
    commit = parse_commit(message)
    assert commit.breaking_description == "the old call\nno longer works"


def test_breaking_footer_without_header_bang_is_still_major_bump():
    commit = parse_commit("fix: x\n\nBREAKING CHANGE: gone")
    assert bump_level([commit]) == "major"
    assert next_version("2.3.4", [commit]) == "3.0.0"


def test_breaking_footer_in_body_paragraph_is_not_a_footer():
    # Without a blank line before the footer section, the text is body, not a footer.
    commit = parse_commit("fix: x\nBREAKING CHANGE: nope")
    assert commit.breaking is False
    assert commit.breaking_description is None
    assert commit.footers == ()


# --- Scoped commits --------------------------------------------------------

def test_scoped_commit_extracts_scope():
    commit = parse_commit("fix(parser): reject NUL bytes")
    assert commit.type == "fix"
    assert commit.scope == "parser"
    assert commit.subject == "reject NUL bytes"


def test_scoped_breaking_commit_has_scope_and_breaking_flag():
    commit = parse_commit("feat(api)!: rename endpoint")
    assert commit.type == "feat"
    assert commit.scope == "api"
    assert commit.breaking is True


def test_scoped_commit_renders_scope_in_notes():
    notes = render_release_notes("1.0.1", [parse_commit("fix(cli): exit code")])
    assert "- **cli:** exit code" in notes


def test_type_is_normalized_to_lowercase():
    commit = parse_commit("Feat(Core): Capitalized type")
    assert commit.type == "feat"
    assert commit.scope == "Core"


# --- Non-conventional commits ----------------------------------------------

def test_non_conventional_message_is_kept_not_rejected():
    commit = parse_commit("Update readme\n\nSome details")
    assert commit.conventional is False
    assert commit.type is None
    assert commit.subject == "Update readme"
    assert commit.breaking is False


def test_non_conventional_message_does_not_trigger_release():
    commits = [parse_commit("misc cleanup"), parse_commit("WIP")]
    assert bump_level(commits) is None
    assert next_version("1.4.2", commits) == "1.4.2"


def test_non_conventional_message_listed_under_other_changes():
    notes = render_release_notes("1.4.3", [parse_commit("Tidy imports")])
    assert "### Other Changes" in notes
    assert "- Tidy imports" in notes


def test_non_conventional_breaking_footer_text_is_not_treated_as_breaking():
    commit = parse_commit("just a sentence\n\nBREAKING CHANGE: ignored")
    assert commit.conventional is False
    assert commit.breaking is False


# --- C2: SemVer bumps ------------------------------------------------------

def test_fix_bumps_patch_on_stable_version():
    assert next_version("1.2.3", [parse_commit("fix: x")]) == "1.2.4"


def test_feat_bumps_minor_and_resets_patch():
    assert next_version("1.2.3", [parse_commit("fix: x"), parse_commit("feat: y")]) == "1.3.0"


def test_breaking_bumps_major_and_resets_minor_and_patch():
    commits = [parse_commit("feat: y"), parse_commit("feat!: z")]
    assert next_version("1.2.3", commits) == "2.0.0"


def test_v_prefixed_base_is_accepted():
    assert next_version("v1.2.3", [parse_commit("fix: x")]) == "1.2.4"


def test_non_releasing_types_leave_version_unchanged():
    commits = [parse_commit("docs: readme"), parse_commit("chore: deps")]
    assert next_version("1.2.3", commits) == "1.2.3"


def test_perf_bumps_patch():
    assert next_version("1.2.3", [parse_commit("perf: faster")]) == "1.2.4"


def test_invalid_base_version_raises():
    with pytest.raises(ValueError):
        next_version("1.2", [parse_commit("fix: x")])


# --- C2: 0.x pre-1.0 rules -------------------------------------------------

def test_zero_x_breaking_bumps_minor_not_major():
    assert next_version("0.4.2", [parse_commit("feat!: drop flag")]) == "0.5.0"


def test_zero_x_feature_bumps_patch_not_minor():
    assert next_version("0.4.2", [parse_commit("feat: add flag")]) == "0.4.3"


def test_zero_x_fix_bumps_patch():
    assert next_version("0.4.2", [parse_commit("fix: edge case")]) == "0.4.3"


def test_zero_x_breaking_footer_bumps_minor_and_resets_patch():
    commit = parse_commit("fix: x\n\nBREAKING CHANGE: gone")
    assert next_version("0.4.9", [commit]) == "0.5.0"


def test_zero_x_breaking_plus_feature_still_single_minor_bump():
    commits = [parse_commit("feat: a"), parse_commit("feat!: b"), parse_commit("fix: c")]
    assert next_version("0.1.7", commits) == "0.2.0"


# --- C3: release notes ------------------------------------------------------

def test_release_notes_order_breaking_features_fixes_other():
    commits = [
        parse_commit("chore: bump tooling"),
        parse_commit("fix: fix crash"),
        parse_commit("feat: add thing"),
        parse_commit("refactor!: rework core"),
    ]
    notes = render_release_notes("2.0.0", commits)
    headings = [line for line in notes.splitlines() if line.startswith("### ")]
    assert headings == [
        "### Breaking Changes",
        "### Features",
        "### Bug Fixes",
        "### Other Changes",
    ]
    assert notes.index("rework core") < notes.index("add thing")
    assert notes.index("add thing") < notes.index("fix crash")
    assert notes.index("fix crash") < notes.index("bump tooling")


def test_breaking_commit_appears_once_with_description():
    commit = parse_commit("feat(api): new auth\n\nBREAKING CHANGE: tokens replace cookies")
    notes = render_release_notes("3.0.0", [commit])
    assert notes.count("new auth") == 1
    assert "### Features" not in notes
    assert "  - BREAKING CHANGE: tokens replace cookies" in notes


def test_empty_sections_are_omitted_and_heading_has_date():
    notes = render_release_notes("1.0.1", [parse_commit("fix: one")], date="2024-05-01")
    assert notes.startswith("## 1.0.1 (2024-05-01)\n")
    assert "### Breaking Changes" not in notes
    assert "### Features" not in notes
    assert "### Other Changes" not in notes
    assert notes.endswith("- one\n")


def test_release_notes_are_deterministic():
    messages = ["feat: a", "fix(x): b", "docs: c", "feat!: d"]
    first = render_release_notes("1.0.0", [parse_commit(m) for m in messages])
    second = render_release_notes("1.0.0", [parse_commit(m) for m in messages])
    assert first == second


# --- C4 supporting checks ---------------------------------------------------

def test_bump_level_ignores_non_conventional_and_returns_none_for_empty():
    assert bump_level([]) is None
    assert bump_level([ConventionalCommit(raw="x", type=None, subject="x")]) is None
