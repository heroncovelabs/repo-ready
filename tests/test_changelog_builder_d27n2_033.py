import pytest

from repo_ready.changelog_builder_d27n2_033 import (
    ParsedCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


# --- parse_commit -----------------------------------------------------------


def test_parse_simple_feature():
    c = parse_commit("feat: add export")
    assert c.type == "feat"
    assert c.scope is None
    assert c.subject == "add export"
    assert c.breaking is False
    assert c.conventional is True


def test_parse_scoped_commit():
    c = parse_commit("fix(parser): handle empty input")
    assert c.type == "fix"
    assert c.scope == "parser"
    assert c.subject == "handle empty input"


def test_parse_type_is_lowercased_and_empty_scope_is_none():
    c = parse_commit("Feat(): thing")
    assert c.type == "feat"
    assert c.scope is None


def test_parse_bang_marks_breaking_with_subject_as_description():
    c = parse_commit("feat(api)!: drop v1 endpoints")
    assert c.breaking is True
    assert c.breaking_description == "drop v1 endpoints"
    assert c.scope == "api"


def test_parse_breaking_change_footer():
    msg = "feat: new config\n\nBody text.\n\nBREAKING CHANGE: config file moved"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "config file moved"
    assert "Body text." in c.body


def test_parse_breaking_hyphen_footer_and_bang_together():
    c = parse_commit("refactor!: rewrite\n\nBREAKING-CHANGE: removed flag")
    assert c.breaking is True
    assert c.breaking_description == "removed flag"


def test_parse_breaking_footer_without_bang_on_fix():
    c = parse_commit("fix: x\n\nBREAKING CHANGE: changed default")
    assert c.type == "fix"
    assert c.breaking is True


def test_parse_non_conventional_message():
    c = parse_commit("Update the readme\n\nmore detail")
    assert c.type is None
    assert c.scope is None
    assert c.subject == "Update the readme"
    assert c.breaking is False
    assert c.conventional is False


def test_parse_non_conventional_ignores_breaking_footer_scan_for_bump():
    c = parse_commit("misc stuff")
    assert isinstance(c, ParsedCommit)
    assert c.breaking is False


def test_parse_colon_without_space_is_not_conventional():
    c = parse_commit("feat:nospace")
    assert c.type is None


def test_parse_empty_subject_is_not_conventional():
    c = parse_commit("feat:   ")
    assert c.type is None


@pytest.mark.parametrize("bad", [None, "", "   \n  "])
def test_parse_rejects_empty_messages(bad):
    with pytest.raises(ValueError):
        parse_commit(bad)


def test_parse_crlf_line_endings():
    c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b")
    assert c.breaking is True
    assert c.breaking_description == "b"


# --- parse_version ----------------------------------------------------------


def test_parse_version_accepts_v_prefix():
    assert parse_version("v1.2.3") == (1, 2, 3)
    assert parse_version("0.10.0") == (0, 10, 0)


@pytest.mark.parametrize("bad", ["1.2", "1.2.3.4", "a.b.c", "01.2.3", "1.2.3-rc1", "", None])
def test_parse_version_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


# --- next_version -----------------------------------------------------------


def test_patch_for_fix_on_stable():
    assert next_version("1.2.3", ["fix: x"]) == "1.2.4"


def test_minor_for_feat_on_stable():
    assert next_version("1.2.3", ["feat: x", "fix: y"]) == "1.3.0"


def test_major_for_breaking_on_stable_bang():
    assert next_version("1.2.3", ["feat!: x"]) == "2.0.0"


def test_major_for_breaking_footer_on_stable():
    assert next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: y"]) == "2.0.0"


def test_no_release_worthy_commits_keeps_version():
    assert next_version("1.2.3", ["docs: x", "chore: y", "random text"]) == "1.2.3"


def test_empty_commit_list_keeps_version():
    assert next_version("v2.0.1", []) == "2.0.1"


def test_zero_x_breaking_bumps_minor():
    assert next_version("0.4.2", ["feat!: x"]) == "0.5.0"


def test_zero_x_breaking_footer_bumps_minor_not_major():
    assert next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]) == "0.5.0"


def test_zero_x_feature_bumps_patch():
    assert next_version("0.4.2", ["feat: x"]) == "0.4.3"


def test_zero_x_fix_bumps_patch():
    assert next_version("0.0.9", ["fix: x"]) == "0.0.10"


def test_zero_x_breaking_from_zero_zero():
    assert next_version("0.0.0", ["feat!: x"]) == "0.1.0"


def test_zero_x_never_reaches_major_with_mixed_commits():
    assert next_version("0.9.9", ["feat!: a", "feat: b", "fix: c"]) == "0.10.0"


def test_non_conventional_commits_do_not_bump():
    assert next_version("1.0.0", ["Update stuff"]) == "1.0.0"


def test_accepts_parsed_commits():
    commits = [parse_commit("feat: a")]
    assert next_version("1.0.0", commits) == "1.1.0"


def test_next_version_rejects_invalid_base():
    with pytest.raises(ValueError):
        next_version("1.0", ["feat: a"])


# --- render_release_notes ---------------------------------------------------


def test_render_orders_sections_breaking_features_fixes_other():
    commits = [
        "chore: bump deps",
        "fix: crash on start",
        "feat: new flag",
        "feat!: remove old api",
        "docs: typo",
    ]
    out = render_release_notes(commits, version="2.0.0")
    expected = (
        "## [2.0.0]\n"
        "\n"
        "### BREAKING CHANGES\n"
        "\n"
        "- remove old api\n"
        "\n"
        "### Features\n"
        "\n"
        "- new flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on start\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- bump deps\n"
        "- typo\n"
    )
    assert out == expected


def test_render_breaking_footer_uses_footer_description_and_scope():
    out = render_release_notes(["fix(core): x\n\nBREAKING CHANGE: new layout"])
    assert "## Unreleased" in out
    assert "### BREAKING CHANGES" in out
    assert "- **core:** new layout" in out
    assert out.count("new layout") == 1


def test_render_scoped_entries():
    out = render_release_notes(["feat(cli): add flag", "fix(io): buffer"])
    assert "- **cli:** add flag" in out
    assert "- **io:** buffer" in out


def test_render_non_conventional_goes_to_other_changes_verbatim():
    out = render_release_notes(["Tidy things up"])
    assert "### Other Changes\n\n- Tidy things up\n" in out
    assert "### Features" not in out


def test_render_omits_empty_sections():
    out = render_release_notes(["fix: one"], version="1.0.1")
    assert out == "## [1.0.1]\n\n### Bug Fixes\n\n- one\n"


def test_render_empty_input_has_only_heading():
    assert render_release_notes([]) == "## Unreleased\n"


def test_render_is_deterministic():
    commits = ["feat: a", "fix: b", "docs: c"]
    assert render_release_notes(commits, "1.0.0") == render_release_notes(list(commits), "1.0.0")


def test_render_breaking_commit_not_repeated_in_features():
    out = render_release_notes(["feat!: gone"])
    assert out.count("gone") == 1
    assert "### Features" not in out
