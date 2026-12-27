import pytest

from repo_ready.changelog_builder_d27o10c_170 import (
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


# --- C1: parsing -----------------------------------------------------------


def test_parse_plain_conventional_commit_fields():
    commit = parse_commit("feat: add export")
    assert commit.conventional is True
    assert commit.type == "feat"
    assert commit.scope is None
    assert commit.subject == "add export"
    assert commit.breaking is False


def test_parse_type_is_lowercased():
    assert parse_commit("FIX: spacing").type == "fix"


def test_parse_body_and_footers_are_separated_from_subject():
    message = "fix: handle empty input\n\nLonger explanation\nspanning lines.\n\nRefs: #12\nReviewed-by: Z"
    commit = parse_commit(message)
    assert commit.subject == "handle empty input"
    assert commit.body == "Longer explanation\nspanning lines."
    assert commit.footers == (("Refs", "#12"), ("Reviewed-by", "Z"))


# --- breaking footers ------------------------------------------------------


def test_breaking_change_footer_marks_commit_breaking():
    commit = parse_commit("feat: new api\n\nBREAKING CHANGE: old api removed")
    assert commit.breaking is True
    assert commit.breaking_descriptions == ("old api removed",)
    assert determine_bump([commit]) == "major"


def test_breaking_hyphen_footer_token_is_recognised():
    commit = parse_commit("fix: rename\n\nBREAKING-CHANGE: config key renamed")
    assert commit.breaking is True
    assert commit.breaking_descriptions == ("config key renamed",)


def test_bang_marker_marks_commit_breaking_without_footer():
    commit = parse_commit("refactor!: drop python 3.8")
    assert commit.breaking is True
    assert commit.breaking_bang is True
    assert commit.breaking_descriptions == ()
    assert determine_bump([commit]) == "major"


def test_breaking_footer_in_body_text_is_not_a_footer():
    commit = parse_commit("chore: note\n\nThe text BREAKING CHANGE: appears mid-line here.")
    assert commit.breaking is False


def test_breaking_footer_is_reported_in_breaking_section_with_footer_text():
    notes = render_release_notes(
        "2.0.0",
        [parse_commit("feat(core): new loader\n\nBREAKING CHANGE: loader signature changed")],
    )
    assert "### Breaking changes" in notes
    assert "- **core:** loader signature changed" in notes
    assert "### Features" not in notes


# --- scoped commits --------------------------------------------------------


def test_scoped_commit_parses_scope():
    commit = parse_commit("fix(parser): handle tabs")
    assert commit.type == "fix"
    assert commit.scope == "parser"
    assert commit.subject == "handle tabs"


def test_scoped_breaking_bang_parses_scope_and_breaking():
    commit = parse_commit("feat(api)!: remove v1 routes")
    assert commit.scope == "api"
    assert commit.breaking_bang is True
    assert commit.breaking is True


def test_scoped_feature_renders_scope_prefix_in_features_section():
    notes = render_release_notes("1.1.0", [parse_commit("feat(cli): add --json")])
    assert notes == "## 1.1.0\n\n### Features\n\n- **cli:** add --json\n"


# --- non-conventional commits ----------------------------------------------


def test_non_conventional_message_is_not_parsed_as_conventional():
    commit = parse_commit("Update the readme")
    assert commit.conventional is False
    assert commit.type is None
    assert commit.scope is None
    assert commit.subject == "Update the readme"
    assert commit.breaking is False


def test_empty_subject_after_colon_is_non_conventional():
    assert parse_commit("feat: ").conventional is False


def test_non_conventional_commits_never_bump_version():
    commits = [parse_commit("misc work"), parse_commit("Merge branch 'main'")]
    assert determine_bump(commits) is None
    assert next_version("1.4.2", commits) == "1.4.2"


def test_non_conventional_commits_are_listed_under_other_changes():
    notes = render_release_notes("1.4.3", [parse_commit("misc work")])
    assert notes == "## 1.4.3\n\n### Other changes\n\n- misc work\n"


def test_non_conventional_breaking_footer_text_does_not_trigger_major_bump():
    commit = parse_commit("misc work\n\nBREAKING CHANGE: not a real footer")
    assert commit.conventional is False
    assert determine_bump([commit]) is None


# --- C2: SemVer next version -----------------------------------------------


def test_fix_bumps_patch_on_stable_version():
    assert next_version("1.2.3", [parse_commit("fix: x")]) == "1.2.4"


def test_feat_bumps_minor_and_resets_patch_on_stable_version():
    assert next_version("1.2.3", [parse_commit("feat: x"), parse_commit("fix: y")]) == "1.3.0"


def test_breaking_bumps_major_and_resets_on_stable_version():
    commits = [parse_commit("feat: x"), parse_commit("fix!: y")]
    assert next_version("1.2.3", commits) == "2.0.0"


def test_other_types_do_not_bump_version():
    commits = [parse_commit("docs: x"), parse_commit("chore(ci): y")]
    assert determine_bump(commits) is None
    assert next_version("3.0.1", commits) == "3.0.1"


def test_leading_v_on_base_version_is_accepted():
    assert next_version("v1.0.0", [parse_commit("fix: a")]) == "1.0.1"


def test_invalid_base_version_raises():
    with pytest.raises(ValueError):
        next_version("1.2", [parse_commit("fix: a")])


# --- 0.x pre-1.0 bumps -----------------------------------------------------


def test_zero_x_breaking_bumps_minor_not_major():
    assert next_version("0.3.7", [parse_commit("feat!: drop thing")]) == "0.4.0"


def test_zero_x_breaking_footer_bumps_minor_not_major():
    assert next_version("0.3.7", [parse_commit("fix: a\n\nBREAKING CHANGE: b")]) == "0.4.0"


def test_zero_x_feat_bumps_patch_not_minor():
    assert next_version("0.3.7", [parse_commit("feat: add")]) == "0.3.8"


def test_zero_x_fix_bumps_patch():
    assert next_version("0.3.7", [parse_commit("fix: add")]) == "0.3.8"


def test_zero_x_never_reaches_one_point_zero_implicitly():
    commits = [parse_commit("feat!: a"), parse_commit("feat: b"), parse_commit("fix: c")]
    assert next_version("0.9.9", commits) == "0.10.0"


def test_zero_x_breaking_takes_precedence_over_feat_and_fix():
    commits = [parse_commit("fix: a"), parse_commit("feat: b"), parse_commit("refactor!: c")]
    assert determine_bump(commits) == "major"
    assert next_version("0.2.5", commits) == "0.3.0"


# --- C3: deterministic grouped notes ---------------------------------------


def test_sections_render_in_breaking_features_fixes_other_order():
    commits = [
        parse_commit("chore: tidy"),
        parse_commit("fix: bug one"),
        parse_commit("feat: feature one"),
        parse_commit("feat!: breaking one"),
    ]
    notes = render_release_notes("2.0.0", commits, date="2024-05-01")
    assert notes == (
        "## 2.0.0 - 2024-05-01\n\n"
        "### Breaking changes\n\n- breaking one\n\n"
        "### Features\n\n- feature one\n\n"
        "### Fixes\n\n- bug one\n\n"
        "### Other changes\n\n- tidy\n"
    )


def test_empty_sections_are_omitted():
    notes = render_release_notes("0.1.1", [parse_commit("fix: only")])
    assert "### Breaking changes" not in notes
    assert "### Features" not in notes
    assert "### Other changes" not in notes
    assert notes == "## 0.1.1\n\n### Fixes\n\n- only\n"


def test_rendering_is_deterministic_for_same_input():
    messages = ["fix(a): one", "feat: two", "misc", "feat!: three"]
    first = build_release("1.0.0", messages, date="2024-01-02")
    second = build_release("1.0.0", list(messages), date="2024-01-02")
    assert first == second
    assert first.next_version == "2.0.0"
    assert first.bump == "major"


def test_build_release_combines_version_and_notes():
    release = build_release("0.5.0", ["feat: shiny", "fix(io): path"])
    assert release.base_version == "0.5.0"
    assert release.next_version == "0.5.1"
    assert release.bump == "patch"
    assert release.notes == (
        "## 0.5.1\n\n### Features\n\n- shiny\n\n### Fixes\n\n- **io:** path\n"
    )
