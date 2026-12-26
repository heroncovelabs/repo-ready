import pytest

from repo_ready.changelog_builder_d26o7a_044 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


def test_parse_simple_feature():
    c = parse_commit("feat: add export")
    assert c.conventional is True
    assert c.type == "feat"
    assert c.scope is None
    assert c.subject == "add export"
    assert c.breaking is False
    assert c.breaking_description is None


def test_parse_scoped_and_uppercase_type():
    c = parse_commit("FIX(parser): handle empty input  ")
    assert c.type == "fix"
    assert c.scope == "parser"
    assert c.subject == "handle empty input"


def test_parse_bang_marks_breaking():
    c = parse_commit("feat(api)!: drop v1 endpoints")
    assert c.breaking is True
    assert c.breaking_description == "drop v1 endpoints"
    assert c.scope == "api"


def test_parse_breaking_footer_with_body():
    msg = "fix: change default\n\nSome body text.\n\nBREAKING CHANGE: default is now strict"
    c = parse_commit(msg)
    assert c.conventional is True
    assert c.breaking is True
    assert c.breaking_description == "default is now strict"
    assert c.subject == "change default"


def test_parse_breaking_hyphen_footer_and_crlf():
    c = parse_commit("feat: x\r\n\r\nBREAKING-CHANGE: removed y")
    assert c.breaking is True
    assert c.breaking_description == "removed y"


def test_parse_non_conventional_message():
    c = parse_commit("Update the readme")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.subject == "Update the readme"
    assert c.breaking is False


def test_parse_empty_scope_is_non_conventional():
    c = parse_commit("feat(): nothing")
    assert c.conventional is False
    assert c.type is None


def test_parse_missing_subject_is_non_conventional():
    c = parse_commit("feat:   ")
    assert c.conventional is False


def test_parse_non_conventional_with_breaking_footer():
    c = parse_commit("misc change\n\nBREAKING CHANGE: gone")
    assert c.conventional is False
    assert c.breaking is True
    assert c.breaking_description == "gone"


def test_parse_empty_string_is_non_conventional():
    c = parse_commit("")
    assert c.conventional is False
    assert c.subject == ""


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit(None)


def test_parse_version_accepts_prefix_and_rejects_invalid():
    assert parse_version("v1.2.3") == (1, 2, 3)
    assert parse_version(" 0.4.0 ") == (0, 4, 0)
    for bad in ["1.2", "01.2.3", "1.2.3-rc1", "a.b.c", ""]:
        with pytest.raises(ValueError):
            parse_version(bad)
    with pytest.raises(TypeError):
        parse_version(None)


def test_bump_levels():
    assert bump_level([]) is None
    assert bump_level([parse_commit("chore: x")]) is None
    assert bump_level([parse_commit("fix: x")]) == "patch"
    assert bump_level([parse_commit("fix: x"), parse_commit("feat: y")]) == "minor"
    assert bump_level([parse_commit("feat: y"), parse_commit("feat!: z")]) == "major"
    assert bump_level([parse_commit("Plain message")]) is None


def test_next_version_stable_bumps():
    assert next_version("1.2.3", [parse_commit("fix: a")]) == "1.2.4"
    assert next_version("1.2.3", [parse_commit("fix: a"), parse_commit("feat: b")]) == "1.3.0"
    assert next_version("1.2.3", [parse_commit("feat(x): b"), parse_commit("refactor!: c")]) == "2.0.0"


def test_next_version_breaking_footer_bumps_major():
    commits = [parse_commit("fix: a\n\nBREAKING CHANGE: removed b")]
    assert next_version("1.4.2", commits) == "2.0.0"


def test_next_version_no_releasable_commits_keeps_base():
    assert next_version("3.1.0", []) == "3.1.0"
    assert next_version("3.1.0", [parse_commit("docs: x"), parse_commit("bare text")]) == "3.1.0"


def test_next_version_pre_1_breaking_bumps_minor():
    assert next_version("0.2.3", [parse_commit("feat!: x")]) == "0.3.0"
    assert next_version("0.2.3", [parse_commit("fix: a\n\nBREAKING CHANGE: b")]) == "0.3.0"


def test_next_version_pre_1_feature_and_fix_bump_patch():
    assert next_version("0.2.3", [parse_commit("feat: x")]) == "0.2.4"
    assert next_version("0.2.3", [parse_commit("fix: x")]) == "0.2.4"
    assert next_version("0.2.3", [parse_commit("feat: x"), parse_commit("feat!: y")]) == "0.3.0"


def test_next_version_pre_1_never_jumps_to_1():
    assert next_version("0.9.9", [parse_commit("feat!: x")]) == "0.10.0"


def test_next_version_rejects_invalid_base():
    with pytest.raises(ValueError):
        next_version("1.0", [])


def test_render_grouped_order_and_headings():
    commits = [
        parse_commit("chore: tidy"),
        parse_commit("fix(core): crash"),
        parse_commit("feat: new thing"),
        parse_commit("feat(api)!: drop v1"),
        parse_commit("loose text"),
    ]
    out = render_release_notes(commits, "2.0.0")
    expected = (
        "## 2.0.0\n\n"
        "### Breaking Changes\n- **api:** drop v1\n\n"
        "### Features\n- new thing\n\n"
        "### Bug Fixes\n- **core:** crash\n\n"
        "### Other Changes\n- tidy\n- loose text\n"
    )
    assert out == expected


def test_render_omits_empty_sections_and_defaults_heading():
    out = render_release_notes([parse_commit("fix: a")])
    assert out == "## Unreleased\n\n### Bug Fixes\n- a\n"


def test_render_empty_commit_list():
    assert render_release_notes([], "1.0.1") == "## 1.0.1\n"


def test_render_is_deterministic():
    commits = [parse_commit("feat: a"), parse_commit("fix: b")]
    assert render_release_notes(commits, "1.0.0") == render_release_notes(list(commits), "1.0.0")
