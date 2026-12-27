import pytest

from repo_ready.changelog_builder_d27o10c_006 import (
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


# C1: parsing ---------------------------------------------------------------

def test_parse_simple_type_and_subject():
    c = parse_commit("fix: handle empty input")
    assert c.conventional is True
    assert c.type == "fix"
    assert c.scope is None
    assert c.description == "handle empty input"
    assert c.breaking is False
    assert c.body == ""
    assert c.footers == ()


def test_parse_body_and_generic_footer():
    msg = "feat: add export\n\nLonger explanation.\n\nReviewed-by: Ana"
    c = parse_commit(msg)
    assert c.type == "feat"
    assert c.body == "Longer explanation."
    assert c.footers == (("Reviewed-by", "Ana"),)
    assert c.breaking is False


def test_parse_type_is_lowercased_and_crlf_normalized():
    c = parse_commit("Feat(ui): new button\r\n\r\nBody line")
    assert c.type == "feat"
    assert c.description == "new button"
    assert c.body == "Body line"


def test_parse_rejects_empty_message():
    with pytest.raises(ValueError):
        parse_commit("   \n")


# Scoped commits -------------------------------------------------------------

def test_scoped_commit_keeps_scope():
    c = parse_commit("feat(parser): support nested groups")
    assert c.conventional is True
    assert c.type == "feat"
    assert c.scope == "parser"
    assert c.description == "support nested groups"


def test_scoped_commit_renders_scope_in_entry():
    notes = render_release_notes([parse_commit("fix(cli): exit 2 on bad flag")])
    assert "- **cli:** exit 2 on bad flag" in notes


def test_empty_scope_is_not_conventional():
    c = parse_commit("fix(): nothing")
    assert c.conventional is False


def test_scoped_bang_breaking_marker():
    c = parse_commit("refactor(api)!: drop v1 routes")
    assert c.scope == "api"
    assert c.breaking is True
    assert c.breaking_notes == ()


# Breaking footers -----------------------------------------------------------

def test_breaking_change_footer_marks_breaking():
    msg = "feat(auth): switch tokens\n\nBREAKING CHANGE: tokens are now opaque"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_notes == ("tokens are now opaque",)
    assert c.type == "feat"


def test_breaking_hyphen_footer_marks_breaking():
    c = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old removed")
    assert c.breaking is True
    assert c.breaking_notes == ("--old removed",)


def test_breaking_footer_multiline_value_is_kept():
    msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
    c = parse_commit(msg)
    assert c.breaking_notes == ("first line\nsecond line",)


def test_lowercase_breaking_change_token_is_not_breaking():
    c = parse_commit("fix: x\n\nbreaking change: lowercase is not the token")
    assert c.breaking is False


def test_breaking_footer_forces_major_bump():
    commits = [parse_commit("fix: a\n\nBREAKING CHANGE: b")]
    assert determine_bump(commits) == "major"
    assert next_version("2.3.4", commits) == "3.0.0"


# Non-conventional commits ---------------------------------------------------

def test_non_conventional_subject_is_kept_as_description():
    c = parse_commit("Merge branch 'main' into dev")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.description == "Merge branch 'main' into dev"
    assert c.breaking is False


def test_non_conventional_missing_space_after_colon_is_not_parsed():
    assert parse_commit("feat:no space").conventional is False


def test_non_conventional_commit_does_not_bump():
    commits = [parse_commit("Update readme"), parse_commit("wip")]
    assert determine_bump(commits) == "none"
    assert next_version("1.2.3", commits) == "1.2.3"


def test_non_conventional_commit_goes_to_other_changes():
    notes = render_release_notes([parse_commit("Update readme")], "1.0.1")
    assert "### Other Changes\n\n- Update readme" in notes


def test_non_conventional_breaking_footer_text_is_ignored_for_bump():
    c = parse_commit("misc change\n\nBREAKING CHANGE: nope")
    assert c.conventional is False
    assert determine_bump([c]) == "none"


# C2: SemVer next version ----------------------------------------------------

def test_feat_bumps_minor_and_resets_patch():
    commits = [parse_commit("feat: a"), parse_commit("fix: b")]
    assert next_version("1.2.3", commits) == "1.3.0"


def test_fix_bumps_patch():
    assert next_version("1.2.3", [parse_commit("fix: a")]) == "1.2.4"


def test_perf_bumps_patch():
    assert next_version("1.2.3", [parse_commit("perf: a")]) == "1.2.4"


def test_chore_only_keeps_version():
    assert next_version("1.2.3", [parse_commit("chore: deps")]) == "1.2.3"


def test_empty_commit_list_keeps_version():
    assert next_version("1.2.3", []) == "1.2.3"


def test_v_prefixed_base_is_accepted():
    assert next_version("v1.2.3", [parse_commit("fix: a")]) == "1.2.4"


def test_major_bump_from_stable_version():
    commits = [parse_commit("feat!: remove legacy api")]
    assert next_version("1.9.9", commits) == "2.0.0"


def test_invalid_base_version_raises():
    with pytest.raises(ValueError):
        next_version("1.2", [])
    with pytest.raises(ValueError):
        next_version("1.2.3-rc.1", [])


# 0.x pre-1.0 bumps ----------------------------------------------------------

def test_breaking_change_in_0x_bumps_minor_not_major():
    commits = [parse_commit("feat!: drop old config")]
    assert next_version("0.4.2", commits) == "0.5.0"


def test_breaking_footer_in_0x_bumps_minor():
    commits = [parse_commit("fix: a\n\nBREAKING CHANGE: b")]
    assert next_version("0.4.2", commits) == "0.5.0"


def test_feat_in_0x_bumps_minor():
    assert next_version("0.4.2", [parse_commit("feat: a")]) == "0.5.0"


def test_fix_in_0x_bumps_patch():
    assert next_version("0.4.2", [parse_commit("fix: a")]) == "0.4.3"


def test_breaking_plus_feat_in_0x_bumps_minor_once():
    commits = [parse_commit("feat: a"), parse_commit("fix!: b")]
    assert next_version("0.4.2", commits) == "0.5.0"


def test_0x_no_release_keeps_version():
    assert next_version("0.4.2", [parse_commit("docs: x")]) == "0.4.2"


def test_breaking_change_at_1x_bumps_major():
    # Once the major is at least 1, a breaking change bumps major again.
    assert next_version("1.0.0", [parse_commit("feat!: x")]) == "2.0.0"


# C3: release notes ----------------------------------------------------------

def test_sections_are_ordered_breaking_features_fixes_other():
    messages = [
        "docs: update guide",
        "fix: crash on start",
        "feat: add search",
        "feat!: remove v1 endpoints",
        "Misc tidy",
    ]
    notes = render_release_notes([parse_commit(m) for m in messages], "2.0.0")
    order = [
        notes.index("### Breaking Changes"),
        notes.index("### Features"),
        notes.index("### Bug Fixes"),
        notes.index("### Other Changes"),
    ]
    assert order == sorted(order)
    assert notes.startswith("## 2.0.0\n")


def test_breaking_commit_listed_only_in_breaking_section():
    notes = render_release_notes([parse_commit("feat!: x")], "1.0.0")
    assert notes.count("- x") == 1
    assert "### Features" not in notes


def test_empty_sections_are_omitted():
    notes = render_release_notes([parse_commit("fix: a")], "1.0.1")
    assert "### Features" not in notes
    assert "### Breaking Changes" not in notes
    assert "### Bug Fixes\n\n- a" in notes


def test_no_commits_renders_placeholder():
    assert render_release_notes([], "1.0.0") == "## 1.0.0\n\nNo notable changes.\n"


def test_unversioned_heading_is_unreleased():
    assert render_release_notes([parse_commit("fix: a")]).startswith("## Unreleased\n")


def test_rendering_is_deterministic_and_keeps_input_order():
    commits = [parse_commit("fix: second"), parse_commit("fix: first")]
    a = render_release_notes(commits, "1.0.1")
    b = render_release_notes(commits, "1.0.1")
    assert a == b
    assert a.index("second") < a.index("first")


def test_build_release_returns_version_and_notes():
    version, notes = build_release("0.4.2", ["feat(core): new mode", "fix: typo"])
    assert version == "0.5.0"
    assert "## 0.5.0" in notes
    assert "- **core:** new mode" in notes
    assert "- typo" in notes

