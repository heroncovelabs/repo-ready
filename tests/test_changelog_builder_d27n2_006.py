from __future__ import annotations

import pytest

from repo_ready.changelog_builder_d27n2_006 import (
    ParsedCommit,
    Version,
    build_release,
    compute_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


# --- C1: parsing -----------------------------------------------------------


def test_parse_plain_type_and_subject() -> None:
    c = parse_commit("fix: handle empty input")
    assert c.conventional
    assert c.type == "fix"
    assert c.scope is None
    assert c.subject == "handle empty input"
    assert c.breaking is False
    assert c.breaking_note is None


def test_parse_scope_is_extracted() -> None:
    c = parse_commit("feat(parser): add lookahead")
    assert c.type == "feat"
    assert c.scope == "parser"
    assert c.subject == "add lookahead"


def test_parse_bang_marks_breaking_without_footer() -> None:
    c = parse_commit("refactor(api)!: drop legacy endpoint")
    assert c.type == "refactor"
    assert c.scope == "api"
    assert c.breaking is True
    assert c.breaking_note is None


def test_parse_body_and_footers_are_separated_from_subject() -> None:
    msg = "feat: add export\n\nLonger body text.\n\nReviewed-by: Ann\nRefs: #12"
    c = parse_commit(msg)
    assert c.subject == "add export"
    assert c.body == "Longer body text."
    assert c.footers == (("Reviewed-by", "Ann"), ("Refs", "#12"))
    assert c.breaking is False


def test_parse_crlf_messages_are_normalised() -> None:
    c = parse_commit("fix: one\r\n\r\nbody line\r\n")
    assert c.subject == "one"
    assert c.body == "body line"


# --- C4: breaking footers ----------------------------------------------------


def test_breaking_change_footer_marks_breaking() -> None:
    msg = "feat: new auth flow\n\nBREAKING CHANGE: tokens are now opaque"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_note == "tokens are now opaque"
    assert c.type == "feat"


def test_breaking_hyphen_footer_token_marks_breaking() -> None:
    c = parse_commit("fix: thing\n\nBREAKING-CHANGE: config keys renamed")
    assert c.breaking is True
    assert c.breaking_note == "config keys renamed"


def test_breaking_footer_continuation_lines_are_kept() -> None:
    msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
    c = parse_commit(msg)
    assert c.breaking_note == "first line\nsecond line"


def test_lowercase_breaking_change_is_not_a_footer() -> None:
    # The spec requires the upper-case token; a lower-case one is ordinary text.
    c = parse_commit("fix: x\n\nbreaking change: maybe")
    assert c.breaking is False


def test_breaking_footer_in_body_paragraph_without_blank_line_is_not_footer() -> None:
    # A trailer must sit in its own paragraph; it is not picked out of body text.
    c = parse_commit("fix: x\n\nSome prose\nBREAKING CHANGE: not a trailer")
    assert c.breaking is False


# --- C1/C4: scoped and non-conventional commits -------------------------------


def test_scoped_commit_keeps_scope_on_entry() -> None:
    c = parse_commit("fix(http client): retry on 503")
    assert c.scope == "http client"


def test_non_conventional_message_is_not_parsed_as_typed() -> None:
    c = parse_commit("Update README badges")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.breaking is False
    assert c.subject == "Update README badges"


def test_non_conventional_message_with_colon_but_bad_type_is_not_typed() -> None:
    # Missing space after colon: not a valid header.
    c = parse_commit("feat:no space")
    assert c.conventional is False


def test_non_conventional_message_never_bumps() -> None:
    assert next_version("1.2.3", ["Update docs", "misc cleanup"]) == Version(1, 2, 3)
    assert compute_bump(Version(1, 2, 3), [parse_commit("chore: tidy")]) is None


def test_non_conventional_message_goes_to_other_changes() -> None:
    notes = render_release_notes("1.0.1", ["Update README badges"])
    assert "### Other Changes" in notes
    assert "- Update README badges" in notes


def test_empty_message_is_non_conventional() -> None:
    c = parse_commit("")
    assert c.conventional is False
    assert c.subject == ""


# --- C2: SemVer bumps ---------------------------------------------------------


def test_fix_bumps_patch() -> None:
    assert next_version("1.2.3", ["fix: a"]) == Version(1, 2, 4)


def test_feat_bumps_minor_and_resets_patch() -> None:
    assert next_version("1.2.3", ["feat: a", "fix: b"]) == Version(1, 3, 0)


def test_breaking_bumps_major_and_resets_lower_parts() -> None:
    assert next_version("1.2.3", ["feat!: a", "feat: b"]) == Version(2, 0, 0)


def test_breaking_footer_bumps_major_post_1_0() -> None:
    msg = "fix: a\n\nBREAKING CHANGE: gone"
    assert next_version("1.2.3", [msg]) == Version(2, 0, 0)


def test_zero_x_breaking_bumps_minor_not_major() -> None:
    assert next_version("0.4.2", ["feat!: drop v1"]) == Version(0, 5, 0)


def test_zero_x_breaking_footer_bumps_minor_not_major() -> None:
    msg = "fix: a\n\nBREAKING CHANGE: changed"
    assert next_version("0.4.2", [msg]) == Version(0, 5, 0)


def test_zero_x_feat_bumps_minor() -> None:
    assert next_version("0.4.2", ["feat(ui): new button"]) == Version(0, 5, 0)


def test_zero_x_fix_bumps_patch() -> None:
    assert next_version("0.4.2", ["fix: crash"]) == Version(0, 4, 3)


def test_zero_x_breaking_and_feat_together_bump_minor_once() -> None:
    assert next_version("0.4.2", ["feat: a", "feat!: b"]) == Version(0, 5, 0)


def test_one_zero_zero_breaking_bumps_to_two() -> None:
    # 1.x is not pre-1.0, so the major rule applies to 1.0.0 as well.
    assert next_version("1.0.0", ["fix!: x"]) == Version(2, 0, 0)


def test_no_releasable_commits_returns_base_unchanged() -> None:
    assert next_version("0.4.2", ["docs: readme", "chore: ci"]) == Version(0, 4, 2)


def test_empty_commit_list_returns_base() -> None:
    assert next_version("3.1.4", []) == Version(3, 1, 4)


def test_next_version_accepts_parsed_commits() -> None:
    commits = [parse_commit("feat: x")]
    assert next_version(Version(1, 0, 0), commits) == Version(1, 1, 0)


def test_next_version_is_independent_of_commit_order() -> None:
    msgs = ["fix: a", "feat!: b", "feat: c"]
    assert next_version("1.0.0", msgs) == next_version("1.0.0", list(reversed(msgs)))


def test_base_with_v_prefix_and_prerelease_is_accepted() -> None:
    assert parse_version("v1.2.3") == Version(1, 2, 3)
    assert parse_version("1.2.3-rc.1+build.5") == Version(1, 2, 3)


@pytest.mark.parametrize("bad", ["1.2", "01.2.3", "a.b.c", "", "1.2.3.4"])
def test_invalid_base_version_raises(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_version(bad)


def test_next_version_rejects_invalid_base() -> None:
    with pytest.raises(ValueError):
        next_version("not-a-version", ["fix: a"])


# --- C3: rendering -------------------------------------------------------------


def test_release_sections_are_ordered_breaking_features_fixes_other() -> None:
    commits = [
        "chore: tidy",
        "fix: crash",
        "feat: button",
        "feat!: remove flag",
    ]
    notes = render_release_notes("2.0.0", commits, date="2024-05-01")
    order = [
        notes.index("### Breaking Changes"),
        notes.index("### Features"),
        notes.index("### Bug Fixes"),
        notes.index("### Other Changes"),
    ]
    assert order == sorted(order)


def test_breaking_commit_appears_only_in_breaking_section() -> None:
    notes = render_release_notes("2.0.0", ["feat!: remove flag"])
    assert notes.count("remove flag") == 1
    assert "### Features" not in notes


def test_empty_sections_are_omitted() -> None:
    notes = render_release_notes("1.0.1", ["fix: crash"])
    assert "### Features" not in notes
    assert "### Breaking Changes" not in notes
    assert "### Bug Fixes" in notes


def test_heading_with_and_without_date() -> None:
    assert render_release_notes("1.0.0", ["fix: a"], date="2024-01-02").startswith(
        "## [1.0.0] - 2024-01-02\n"
    )
    assert render_release_notes("1.0.0", ["fix: a"]).startswith("## [1.0.0]\n")


def test_invalid_date_is_rejected() -> None:
    with pytest.raises(ValueError):
        render_release_notes("1.0.0", ["fix: a"], date="2024-13-40")


def test_scoped_entries_render_bold_scope_prefix() -> None:
    notes = render_release_notes("1.1.0", ["feat(cli): add flag"])
    assert "- **cli:** add flag" in notes


def test_entries_sorted_deterministically_within_section() -> None:
    commits = ["fix(b): two", "fix(a): one", "fix: zeta", "fix: alpha"]
    notes = render_release_notes("1.0.1", commits)
    lines = [ln for ln in notes.splitlines() if ln.startswith("- ")]
    assert lines == ["- alpha", "- zeta", "- **a:** one", "- **b:** two"]


def test_rendering_is_stable_across_input_order() -> None:
    commits = ["feat: a", "fix: b", "feat!: c", "misc"]
    assert render_release_notes("1.0.0", commits) == render_release_notes(
        "1.0.0", list(reversed(commits))
    )


def test_each_commit_appears_in_exactly_one_section() -> None:
    commits = ["feat!: x", "feat: y", "fix: z", "docs: w"]
    notes = render_release_notes("1.0.0", commits)
    for subject in ("x", "y", "z", "w"):
        assert notes.count(f"- {subject}\n") + notes.count(f": {subject}\n") == 1


def test_rendered_notes_end_with_single_newline() -> None:
    notes = render_release_notes("1.0.0", ["fix: a"])
    assert notes.endswith("- a\n")
    assert not notes.endswith("\n\n")


# --- build_release ---------------------------------------------------------------


def test_build_release_combines_version_bump_and_notes() -> None:
    result = build_release("0.4.2", ["feat!: drop v1", "fix: crash"], date="2024-02-03")
    assert result.version == Version(0, 5, 0)
    assert result.bump == "minor"
    assert result.markdown.startswith("## [0.5.0] - 2024-02-03\n")
    assert "### Breaking Changes" in result.markdown


def test_build_release_without_releasable_commits_keeps_version() -> None:
    result = build_release("1.0.0", ["docs: x"])
    assert result.version == Version(1, 0, 0)
    assert result.bump is None


def test_parsed_commit_dataclass_conventional_property() -> None:
    assert ParsedCommit(raw="x", type=None, scope=None, subject="x", breaking=False).conventional is False
    assert parse_commit("docs: x").conventional is True
