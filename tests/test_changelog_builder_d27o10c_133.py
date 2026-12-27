import datetime as dt

import pytest

from repo_ready.changelog_builder_d27o10c_133 import (
    determine_bump,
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
    assert c.breaking_description is None


def test_parse_type_is_lowercased():
    assert parse_commit("FIX: crash").type == "fix"


def test_parse_scope_is_captured():
    c = parse_commit("fix(parser): handle empty input")
    assert c.type == "fix"
    assert c.scope == "parser"
    assert c.subject == "handle empty input"


def test_parse_bang_marks_breaking_with_subject_as_description():
    c = parse_commit("feat(api)!: drop v1 endpoints")
    assert c.breaking is True
    assert c.scope == "api"
    assert c.breaking_description == "drop v1 endpoints"


def test_parse_breaking_change_footer_sets_breaking_and_description():
    msg = "feat: new config\n\nLonger body text.\n\nBREAKING CHANGE: config file moved to TOML"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "config file moved to TOML"
    assert c.subject == "new config"
    assert c.body == "Longer body text."
    assert ("BREAKING CHANGE", "config file moved to TOML") in c.footers


def test_parse_breaking_change_hyphen_footer_and_continuation_lines():
    msg = "fix: x\n\nBREAKING-CHANGE: first line\ncontinued line"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "first line\ncontinued line"


def test_parse_other_footers_are_kept_but_not_breaking():
    msg = "fix: bug\n\nReviewed-by: Z\nRefs #123"
    c = parse_commit(msg)
    assert c.breaking is False
    assert c.footers == (("Reviewed-by", "Z"), ("Refs", "123"))


def test_parse_crlf_and_trailing_newline_are_normalized():
    c = parse_commit("feat(ui): button\r\n\r\nBREAKING CHANGE: gone\r\n")
    assert c.subject == "button"
    assert c.breaking_description == "gone"


# C4 (non-conventional commits) ----------------------------------------------

@pytest.mark.parametrize(
    "msg",
    [
        "Update README",
        "Merge branch 'main' into dev",
        "feat:",
        "feat: ",
        "feat add thing",
        "(scope): nothing",
    ],
)
def test_non_conventional_messages_are_flagged(msg):
    c = parse_commit(msg)
    assert c.conventional is False
    assert c.type is None
    assert c.breaking is False


def test_non_conventional_message_never_breaking_even_with_footer_text():
    c = parse_commit("Update things\n\nBREAKING CHANGE: nope")
    assert c.conventional is False
    assert c.breaking is False


def test_non_conventional_message_is_other_change_in_notes():
    notes = render_release_notes("1.0.1", ["Update README"])
    assert "### Other Changes" in notes
    assert "- Update README" in notes


# C2: next version ----------------------------------------------------------

def test_parse_version_accepts_v_prefix_and_rejects_garbage():
    assert parse_version("v1.2.3") == (1, 2, 3)
    with pytest.raises(ValueError):
        parse_version("1.2")
    with pytest.raises(ValueError):
        parse_version("1.2.3-rc1")


def test_fix_bumps_patch():
    assert next_version("1.2.3", ["fix: a"]) == "1.2.4"


def test_feat_bumps_minor_and_resets_patch():
    assert next_version("1.2.3", ["fix: a", "feat: b"]) == "1.3.0"


def test_breaking_bumps_major_and_resets_minor_patch():
    assert next_version("1.2.3", ["feat!: b", "fix: a"]) == "2.0.0"
    assert next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]) == "2.0.0"


def test_no_release_worthy_commits_keeps_base_version():
    assert next_version("1.2.3", ["docs: typo", "Update README"]) == "1.2.3"
    assert next_version("v1.2.3", []) == "1.2.3"


def test_determine_bump_levels():
    assert determine_bump(["chore: x"]) is None
    assert determine_bump(["fix: x"]) == "patch"
    assert determine_bump(["fix: x", "feat: y"]) == "minor"
    assert determine_bump(["feat: y", "feat!: z"]) == "major"


def test_pre_1_0_breaking_change_bumps_minor_not_major():
    assert next_version("0.4.2", ["feat!: remove flag"]) == "0.5.0"
    assert next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]) == "0.5.0"


def test_pre_1_0_feat_bumps_minor():
    assert next_version("0.4.2", ["feat: add"]) == "0.5.0"


def test_pre_1_0_fix_bumps_patch():
    assert next_version("0.4.2", ["fix: add"]) == "0.4.3"


def test_pre_1_0_breaking_resets_patch():
    assert next_version("0.0.9", ["feat!: x"]) == "0.1.0"


def test_one_point_zero_breaking_bumps_major():
    assert next_version("1.0.0", ["feat!: x"]) == "2.0.0"


# C3: rendering -------------------------------------------------------------

def test_sections_are_ordered_breaking_features_fixes_other():
    commits = [
        "chore: tidy",
        "fix: crash",
        "feat: export",
        "docs: readme",
        "feat!: drop api",
    ]
    notes = render_release_notes("2.0.0", commits, date="2024-05-01")
    order = [
        notes.index("### Breaking Changes"),
        notes.index("### Features"),
        notes.index("### Fixes"),
        notes.index("### Other Changes"),
    ]
    assert order == sorted(order)
    assert notes.startswith("## 2.0.0 (2024-05-01)\n")


def test_breaking_entries_listed_once_under_breaking_section():
    notes = render_release_notes("2.0.0", ["feat(core)!: rename\n\nBREAKING CHANGE: Foo is now Bar"])
    assert notes.count("Foo is now Bar") == 1
    assert "- **core:** Foo is now Bar" in notes
    assert "### Features" not in notes


def test_scoped_entries_render_with_scope_prefix():
    notes = render_release_notes("1.1.0", ["feat(cli): add flag", "fix: crash"])
    assert "- **cli:** add flag" in notes
    assert "- crash" in notes


def test_empty_sections_are_omitted():
    notes = render_release_notes("1.0.1", ["fix: crash"])
    assert "### Breaking Changes" not in notes
    assert "### Features" not in notes
    assert "### Other Changes" not in notes
    assert "### Fixes" in notes


def test_rendering_is_deterministic_and_keeps_input_order():
    commits = ["fix: b", "fix: a", "feat: z", "feat: y"]
    first = render_release_notes("1.1.0", commits)
    assert first == render_release_notes("1.1.0", list(commits))
    assert first.index("- b") < first.index("- a")
    assert first.index("- z") < first.index("- y")


def test_date_accepts_date_object():
    notes = render_release_notes("1.0.0", ["feat: x"], date=dt.date(2025, 1, 2))
    assert notes.splitlines()[0] == "## 1.0.0 (2025-01-02)"


def test_no_date_gives_plain_heading():
    notes = render_release_notes("1.0.0", ["feat: x"])
    assert notes.splitlines()[0] == "## 1.0.0"
