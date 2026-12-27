import pytest

from repo_ready.changelog_builder_d27o9a_071 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


def test_parse_plain_feature():
    c = parse_commit("feat: add export")
    assert c.type == "feat"
    assert c.scope is None
    assert c.subject == "add export"
    assert c.breaking is False
    assert c.is_conventional is True


def test_parse_scoped_and_uppercase_type():
    c = parse_commit("FIX(parser): handle empty input")
    assert c.type == "fix"
    assert c.scope == "parser"
    assert c.subject == "handle empty input"


def test_parse_bang_marks_breaking():
    c = parse_commit("refactor(api)!: drop v1 endpoints")
    assert c.type == "refactor"
    assert c.scope == "api"
    assert c.breaking is True
    assert c.breaking_description is None


def test_parse_breaking_change_footer():
    msg = "feat: new config\n\nbody text\n\nBREAKING CHANGE: config keys renamed"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "config keys renamed"
    assert c.body.startswith("body text")
    assert c.subject == "new config"


def test_parse_breaking_hyphen_footer():
    c = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
    assert c.breaking is True
    assert c.breaking_description == "removed y"


def test_parse_non_conventional_message():
    c = parse_commit("Update the readme\n\nmore detail")
    assert c.type is None
    assert c.scope is None
    assert c.subject == "Update the readme"
    assert c.breaking is False
    assert c.is_conventional is False


def test_parse_non_conventional_with_breaking_footer_is_breaking():
    c = parse_commit("misc change\n\nBREAKING CHANGE: gone")
    assert c.type is None
    assert c.breaking is True


@pytest.mark.parametrize("bad", ["feat:", "feat(: x", "feat(scope)x", "feat():  x", "feat(): "])
def test_parse_malformed_header_is_non_conventional(bad):
    assert parse_commit(bad).is_conventional is False


def test_parse_handles_crlf_and_surrounding_whitespace():
    c = parse_commit("  feat(ui): button\r\n\r\nBREAKING CHANGE: moved\r\n")
    assert c.type == "feat"
    assert c.scope == "ui"
    assert c.breaking is True
    assert c.breaking_description == "moved"


def test_parse_rejects_non_string_and_blank():
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_commit("   \n")
    with pytest.raises(ValueError):
        parse_commit("")


def test_parse_version_accepts_v_prefix_and_rejects_bad():
    assert parse_version("v1.2.3") == (1, 2, 3)
    assert parse_version("0.0.0") == (0, 0, 0)
    for bad in ["1.2", "1.2.3-rc1", "01.2.3", "a.b.c", ""]:
        with pytest.raises(ValueError):
            parse_version(bad)
    with pytest.raises(TypeError):
        parse_version(1)  # type: ignore[arg-type]


def test_next_version_patch_minor_major():
    assert next_version("1.2.3", ["fix: a"]) == "1.2.4"
    assert next_version("1.2.3", ["perf: a", "fix: b"]) == "1.2.4"
    assert next_version("1.2.3", ["feat: a", "fix: b"]) == "1.3.0"
    assert next_version("1.2.3", ["feat: a", "feat(x)!: b"]) == "2.0.0"
    assert next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: z"]) == "2.0.0"


def test_next_version_no_release_returns_base():
    assert next_version("1.2.3", []) == "1.2.3"
    assert next_version("1.2.3", ["docs: readme", "chore: deps", "misc"]) == "1.2.3"
    assert next_version("v1.2.3", ["docs: x"]) == "1.2.3"


def test_next_version_accepts_parsed_commits():
    commits = [parse_commit("feat: a"), ConventionalCommit("fix", None, "b", False, None, "")]
    assert next_version("1.0.0", commits) == "1.1.0"


def test_next_version_pre_1_breaking_bumps_minor():
    assert next_version("0.4.2", ["fix(a)!: remove"]) == "0.5.0"
    assert next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]) == "0.5.0"


def test_next_version_pre_1_feature_bumps_patch():
    assert next_version("0.4.2", ["feat: new"]) == "0.4.3"
    assert next_version("0.4.2", ["feat: new", "fix: old"]) == "0.4.3"


def test_next_version_pre_1_breaking_plus_feature_is_minor():
    assert next_version("0.4.2", ["feat: new", "feat!: break"]) == "0.5.0"


def test_next_version_pre_1_fix_bumps_patch():
    assert next_version("0.0.9", ["fix: a"]) == "0.0.10"


def test_next_version_ignores_non_conventional():
    assert next_version("2.0.0", ["just words"]) == "2.0.0"
    assert next_version("2.0.0", ["just words", "fix: y"]) == "2.0.1"


def test_render_groups_in_fixed_order():
    commits = [
        "chore: bump deps",
        "fix: crash",
        "feat: export",
        "feat(core)!: rename option",
        "docs: typo",
        "unstructured message",
    ]
    notes = render_release_notes("2.0.0", commits)
    assert notes == (
        "## 2.0.0\n"
        "\n"
        "### Breaking changes\n"
        "\n"
        "- **core:** rename option\n"
        "\n"
        "### Features\n"
        "\n"
        "- export\n"
        "\n"
        "### Fixes\n"
        "\n"
        "- crash\n"
        "\n"
        "### Other changes\n"
        "\n"
        "- bump deps\n"
        "- typo\n"
        "- unstructured message\n"
    )


def test_render_is_independent_of_input_order():
    a = ["feat: b", "feat(z): a", "fix: c"]
    assert render_release_notes("1.1.0", a) == render_release_notes("1.1.0", list(reversed(a)))


def test_render_empty_and_omits_empty_sections():
    assert render_release_notes("0.1.0", []) == "## 0.1.0\n\nNo notable changes.\n"
    notes = render_release_notes("0.1.1", ["fix: only"])
    assert "### Features" not in notes
    assert "### Breaking changes" not in notes
    assert notes.endswith("### Fixes\n\n- only\n")


def test_render_breaking_appears_once():
    notes = render_release_notes("3.0.0", ["feat!: x"])
    assert notes.count("x") == 1
    assert "### Features" not in notes


def test_render_rejects_bad_version():
    with pytest.raises(ValueError):
        render_release_notes("nope", ["fix: a"])


def test_build_release_combines_version_and_notes():
    version, notes = build_release("0.2.0", ["feat: a", "fix!: b"])
    assert version == "0.3.0"
    assert notes.startswith("## 0.3.0\n")
    assert "### Breaking changes" in notes
    assert "- b" in notes
