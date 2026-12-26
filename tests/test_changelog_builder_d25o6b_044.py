import pytest

from repo_ready.changelog_builder_d25o6b_044 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


# C1: parsing ---------------------------------------------------------------

def test_parse_plain_type_and_subject():
    c = parse_commit("feat: add export")
    assert c.conventional is True
    assert c.type == "feat"
    assert c.scope is None
    assert c.subject == "add export"
    assert c.breaking is False


def test_parse_type_is_lowercased_and_subject_stripped():
    c = parse_commit("FIX:   trim spaces   ")
    assert c.type == "fix"
    assert c.subject == "trim spaces"


def test_parse_scope_is_captured():
    c = parse_commit("fix(parser): handle empty input")
    assert c.type == "fix"
    assert c.scope == "parser"
    assert c.subject == "handle empty input"
    assert c.breaking is False


def test_parse_bang_marks_breaking_without_footer():
    c = parse_commit("refactor(api)!: drop v1 endpoints")
    assert c.breaking is True
    assert c.breaking_description is None
    assert c.scope == "api"
    assert c.subject == "drop v1 endpoints"


def test_parse_breaking_change_footer_sets_description():
    msg = "feat(auth): switch tokens\n\nBody text here.\n\nBREAKING CHANGE: tokens are now opaque"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "tokens are now opaque"
    assert c.body == "Body text here."
    assert c.footers == (("BREAKING CHANGE", "tokens are now opaque"),)


def test_parse_breaking_hyphen_footer_and_multiline_value():
    msg = (
        "feat: new config\n\n"
        "BREAKING-CHANGE: config file moved\n"
        "to ~/.config/tool\n"
        "Reviewed-by: someone"
    )
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "config file moved to ~/.config/tool"
    assert ("Reviewed-by", "someone") in c.footers


def test_parse_lowercase_breaking_change_is_not_breaking():
    c = parse_commit("feat: thing\n\nbreaking change: not a real footer")
    assert c.breaking is False


def test_parse_non_conventional_message_is_flagged_not_raised():
    c = parse_commit("Merge branch 'main' into dev\n\nmore detail")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.breaking is False
    assert c.subject == "Merge branch 'main' into dev"


@pytest.mark.parametrize(
    "msg",
    ["just some words", "feat add x", "feat(): empty scope", "feat:nospace", "feat: ", ": no type"],
)
def test_parse_malformed_headers_are_non_conventional(msg):
    assert parse_commit(msg).conventional is False


# C2: SemVer next-version computation ----------------------------------------

def test_parse_version_accepts_v_prefix_and_rejects_garbage():
    assert parse_version("v1.2.3") == (1, 2, 3)
    with pytest.raises(ValueError):
        parse_version("1.2")
    with pytest.raises(ValueError):
        parse_version("1.2.3-rc1")


def test_patch_bump_for_fix_on_stable_version():
    assert next_version("1.2.3", ["fix: x"]) == "1.2.4"


def test_minor_bump_for_feat_on_stable_version_resets_patch():
    assert next_version("1.2.3", ["fix: x", "feat: y"]) == "1.3.0"


def test_major_bump_for_breaking_on_stable_version_resets_lower_parts():
    assert next_version("1.2.3", ["feat!: y", "fix: x"]) == "2.0.0"


def test_major_bump_for_breaking_footer_on_stable_version():
    msg = "fix: x\n\nBREAKING CHANGE: gone"
    assert next_version("3.4.5", [msg]) == "4.0.0"


def test_no_releasable_commits_keeps_base_version():
    assert next_version("1.2.3", ["docs: readme", "chore: bump deps", "random text"]) == "1.2.3"
    assert bump_level(["docs: readme"]) == "none"


def test_zero_x_breaking_bumps_minor_not_major():
    assert next_version("0.2.3", ["feat!: remove flag"]) == "0.3.0"
    assert next_version("0.2.3", ["fix: x\n\nBREAKING CHANGE: moved"]) == "0.3.0"


def test_zero_x_feature_bumps_patch_not_minor():
    assert next_version("0.2.3", ["feat(ui): add button"]) == "0.2.4"


def test_zero_x_fix_bumps_patch():
    assert next_version("0.2.3", ["fix: crash"]) == "0.2.4"


def test_zero_x_breaking_and_feature_together_bump_minor_once():
    assert next_version("0.2.3", ["feat: a", "feat!: b", "fix: c"]) == "0.3.0"


def test_zero_x_breaking_at_high_minor_still_bumps_minor():
    # Breaking changes on 0.x never jump to 1.0.0; moving to 1.0.0 is an explicit decision.
    assert next_version("0.9.9", ["feat!: x"]) == "0.10.0"


def test_non_conventional_commits_do_not_bump():
    assert next_version("1.0.0", ["Merge pull request #3", "wip"]) == "1.0.0"


def test_bump_level_accepts_raw_strings_and_parsed_commits():
    assert bump_level(["feat: a"]) == "minor"
    assert bump_level([parse_commit("fix: a")]) == "patch"


# C3: grouped deterministic release notes ------------------------------------

def test_release_notes_group_order_breaking_features_fixes_other():
    commits = [
        "chore: update ci",
        "fix: crash on start",
        "feat: add export",
        "feat(api)!: remove legacy route",
        "docs: typo",
        "fix(db): timeout\n\nBREAKING CHANGE: pool size now required",
    ]
    notes = render_release_notes(commits, version="2.0.0")
    assert notes == (
        "## 2.0.0\n"
        "\n"
        "### BREAKING CHANGES\n"
        "\n"
        "- **api:** remove legacy route\n"
        "- **db:** pool size now required\n"
        "\n"
        "### Features\n"
        "\n"
        "- add export\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on start\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- update ci\n"
        "- typo\n"
    )


def test_release_notes_scoped_entries_render_scope_prefix():
    notes = render_release_notes(["feat(cli): add flag"])
    assert "- **cli:** add flag" in notes


def test_release_notes_non_conventional_go_to_other_changes():
    notes = render_release_notes(["Initial import"], version="0.1.0")
    assert notes == "## 0.1.0\n\n### Other Changes\n\n- Initial import\n"


def test_release_notes_omit_empty_sections_and_have_no_version_heading_when_none():
    notes = render_release_notes(["fix: a"])
    assert "BREAKING" not in notes
    assert "Features" not in notes
    assert notes == "### Bug Fixes\n\n- a\n"


def test_release_notes_empty_input_renders_empty_string():
    assert render_release_notes([]) == ""


def test_release_notes_are_deterministic_and_preserve_input_order():
    commits = ["fix: b", "fix: a", "feat: z", "feat: y"]
    first = render_release_notes(commits, version="1.0.0")
    assert first == render_release_notes(list(commits), version="1.0.0")
    assert first.index("- z") < first.index("- y")
    assert first.index("- b") < first.index("- a")


def test_each_commit_appears_in_exactly_one_section():
    notes = render_release_notes(["feat!: gone"])
    assert notes.count("gone") == 1
    assert "Features" not in notes


# C4 is covered by the tests above: breaking footers, scoped commits,
# non-conventional commits and 0.x version bumps each have dedicated tests.
