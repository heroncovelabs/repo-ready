import pytest

from repo_ready.changelog_builder_d26o7b_132 import (
    bump_level,
    next_version,
    parse_commit,
    parse_semver,
    render_release_notes,
)


# C1: parsing ---------------------------------------------------------------

def test_parse_plain_type_and_subject():
    c = parse_commit("fix: handle empty input")
    assert c.conventional is True
    assert c.type == "fix"
    assert c.scope is None
    assert c.description == "handle empty input"
    assert c.breaking is False


def test_parse_type_is_lowercased_and_subject_stripped():
    c = parse_commit("FEAT:   add thing  ")
    assert c.type == "feat"
    assert c.description == "add thing"


def test_parse_scope_is_captured():
    c = parse_commit("feat(parser): support tabs")
    assert c.type == "feat"
    assert c.scope == "parser"
    assert c.description == "support tabs"
    assert c.breaking is False


def test_parse_bang_marks_breaking_without_footer():
    c = parse_commit("refactor(api)!: drop v1 endpoints")
    assert c.breaking is True
    assert c.breaking_description is None
    assert c.scope == "api"


def test_parse_breaking_change_footer_sets_breaking_and_text():
    msg = "feat: new output\n\nSome body text.\n\nBREAKING CHANGE: output is now JSON"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "output is now JSON"
    assert c.description == "new output"
    assert "Some body text." in c.body


def test_parse_breaking_hyphen_footer_is_accepted():
    c = parse_commit("fix: x\n\nBREAKING-CHANGE: config keys renamed")
    assert c.breaking is True
    assert c.breaking_description == "config keys renamed"


def test_parse_crlf_message():
    c = parse_commit("fix(core): crlf\r\n\r\nBREAKING CHANGE: gone\r\n")
    assert c.type == "fix"
    assert c.scope == "core"
    assert c.breaking is True


# Breaking footers -----------------------------------------------------------

def test_breaking_footer_forces_major_bump_from_1x():
    commits = ["fix: a\n\nBREAKING CHANGE: removed b"]
    assert bump_level(commits, "1.2.3") == "major"
    assert next_version("1.2.3", commits) == "2.0.0"


def test_breaking_footer_on_non_feat_type_is_still_breaking():
    commits = ["chore(deps): bump\n\nBREAKING CHANGE: py3.8 dropped"]
    assert bump_level(commits, "2.0.0") == "major"


def test_bang_breaking_forces_major_bump():
    assert next_version("3.4.5", ["docs!: rewrite"]) == "4.0.0"


def test_breaking_footer_in_body_only_when_at_line_start():
    c = parse_commit("fix: x\n\nthis is not BREAKING CHANGE: nope")
    assert c.breaking is False


# C1 / C4: scoped and non-conventional commits -------------------------------

def test_non_conventional_message_is_not_an_error():
    c = parse_commit("Merge branch 'main' into dev")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.breaking is False
    assert c.description == "Merge branch 'main' into dev"


def test_empty_scope_is_non_conventional():
    c = parse_commit("fix(): nothing")
    assert c.conventional is False


def test_missing_space_after_colon_is_non_conventional():
    c = parse_commit("feat:no space")
    assert c.conventional is False


def test_non_conventional_commit_does_not_bump_version():
    assert bump_level(["Update readme", "wip"], "1.0.0") is None
    assert next_version("1.0.0", ["Update readme"]) == "1.0.0"


def test_scoped_commit_bumps_like_unscoped():
    assert next_version("1.0.0", ["feat(ui): button"]) == "1.1.0"
    assert next_version("1.0.0", ["fix(db): index"]) == "1.0.1"


def test_scoped_commit_renders_scope_in_notes():
    notes = render_release_notes("1.1.0", ["feat(ui): button"], date="2024-01-02")
    assert "- **ui:** button" in notes


def test_non_conventional_commit_goes_to_other_changes():
    notes = render_release_notes("1.0.1", ["Tidy stuff"])
    assert "### Other Changes" in notes
    assert "- Tidy stuff" in notes


# C2 / C4: SemVer bumps, including 0.x rules ----------------------------------

def test_parse_semver_accepts_v_prefix_and_rejects_garbage():
    assert parse_semver("v1.2.3") == (1, 2, 3)
    with pytest.raises(ValueError):
        parse_semver("1.2")
    with pytest.raises(ValueError):
        parse_semver("01.2.3")


@pytest.mark.parametrize(
    "commits, expected",
    [
        (["fix: a"], "1.0.1"),
        (["perf: a"], "1.0.1"),
        (["feat: a", "fix: b"], "1.1.0"),
        (["feat: a", "feat!: b"], "2.0.0"),
        (["fix: a", "docs: b"], "1.0.1"),
    ],
)
def test_bumps_from_1x(commits, expected):
    assert next_version("1.0.0", commits) == expected


def test_0x_feat_bumps_minor_not_major():
    assert next_version("0.4.2", ["feat: new"]) == "0.5.0"


def test_0x_fix_bumps_patch():
    assert next_version("0.4.2", ["fix: small"]) == "0.4.3"


def test_0x_breaking_bumps_minor_not_major():
    assert next_version("0.4.2", ["feat!: break"]) == "0.5.0"
    assert next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]) == "0.5.0"


def test_0x_breaking_resets_patch_to_zero():
    assert next_version("0.9.7", ["fix!: rewrite"]) == "0.10.0"


def test_1x_breaking_resets_minor_and_patch():
    assert next_version("1.9.7", ["fix!: rewrite"]) == "2.0.0"


def test_0x_bump_level_reports_minor_for_breaking():
    assert bump_level(["feat!: x"], "0.1.0") == "minor"
    assert bump_level(["feat!: x"], "1.0.0") == "major"


def test_highest_level_wins_regardless_of_order():
    commits = ["fix: a", "feat!: b", "feat: c"]
    assert next_version("0.2.0", commits) == "0.3.0"
    assert next_version("0.2.0", list(reversed(commits))) == "0.3.0"


def test_no_releasable_commits_keeps_base_version():
    assert next_version("0.4.2", ["docs: readme", "chore: ci"]) == "0.4.2"


def test_next_version_accepts_v_prefixed_base():
    assert next_version("v0.4.2", ["fix: a"]) == "0.4.3"


# C3: deterministic grouped release notes ------------------------------------

def test_sections_are_ordered_breaking_features_fixes_other():
    commits = [
        "chore: tooling",
        "fix: bug one",
        "feat: feature one",
        "feat!: removed thing",
    ]
    notes = render_release_notes("2.0.0", commits, date="2024-05-06")
    order = [
        notes.index("### BREAKING CHANGES"),
        notes.index("### Features"),
        notes.index("### Bug Fixes"),
        notes.index("### Other Changes"),
    ]
    assert order == sorted(order)
    assert notes.startswith("## 2.0.0 - 2024-05-06\n")


def test_breaking_entry_appears_once_under_breaking_section():
    notes = render_release_notes("2.0.0", ["feat: new\n\nBREAKING CHANGE: gone"])
    assert notes.count("new") == 1
    assert "### BREAKING CHANGES" in notes
    assert "### Features" not in notes
    assert "  - gone" in notes


def test_empty_sections_are_omitted():
    notes = render_release_notes("0.1.1", ["fix: only"])
    assert "### Bug Fixes" in notes
    assert "BREAKING" not in notes
    assert "### Features" not in notes
    assert "### Other Changes" not in notes


def test_entries_sorted_independent_of_input_order():
    a = ["fix(b): two", "fix(a): one", "fix: zero"]
    assert render_release_notes("1.0.1", a) == render_release_notes("1.0.1", list(reversed(a)))


def test_render_without_date_and_with_v_prefix():
    notes = render_release_notes("v1.0.1", ["fix: x"])
    assert notes.splitlines()[0] == "## 1.0.1"


def test_render_is_deterministic_and_ends_with_newline():
    commits = ["feat: a", "fix: b"]
    first = render_release_notes("0.2.0", commits, date="2024-01-01")
    assert first == render_release_notes("0.2.0", commits, date="2024-01-01")
    assert first.endswith("\n") and not first.endswith("\n\n")
