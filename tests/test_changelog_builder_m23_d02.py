import pytest

from repo_ready.changelog_builder_m23_d02 import (
    ParsedCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


# --- parse_commit -----------------------------------------------------------


def test_parse_simple_feat():
    c = parse_commit("feat: add export")
    assert c.type == "feat"
    assert c.scope is None
    assert c.subject == "add export"
    assert c.breaking is False
    assert c.breaking_description is None
    assert c.conventional is True


def test_parse_scoped_fix_normalizes_type_case():
    c = parse_commit("FIX(parser): handle empty input")
    assert c.type == "fix"
    assert c.scope == "parser"
    assert c.subject == "handle empty input"
    assert c.breaking is False


def test_parse_bang_marks_breaking_without_footer():
    c = parse_commit("feat(api)!: drop v1 endpoints")
    assert c.breaking is True
    assert c.breaking_description is None
    assert c.scope == "api"


def test_parse_breaking_change_footer():
    msg = "fix: change default\n\nBody text.\n\nBREAKING CHANGE: config key renamed"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "config key renamed"
    assert c.body.startswith("Body text.")


def test_parse_breaking_change_hyphen_footer_and_multiline():
    msg = (
        "feat: thing\n\n"
        "BREAKING-CHANGE: first line\n"
        "  continued line\n\n"
        "Reviewed-by: someone"
    )
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "first line\ncontinued line"


def test_breaking_footer_must_be_uppercase():
    c = parse_commit("feat: x\n\nbreaking change: lower")
    assert c.breaking is False


def test_parse_crlf_message():
    c = parse_commit("feat(ui): button\r\n\r\nBREAKING CHANGE: gone\r\n")
    assert c.scope == "ui"
    assert c.breaking_description == "gone"


def test_non_conventional_message():
    c = parse_commit("Update the readme\n\nmore text")
    assert c.type is None
    assert c.scope is None
    assert c.subject == "Update the readme"
    assert c.breaking is False
    assert c.conventional is False


@pytest.mark.parametrize(
    "msg",
    ["feat:missing space", "feat(): empty scope", "feat : spaced", "just words: here?"],
)
def test_malformed_headers_are_non_conventional(msg):
    assert parse_commit(msg).type is None


def test_non_conventional_ignores_breaking_footer():
    c = parse_commit("random\n\nBREAKING CHANGE: nope")
    assert c.type is None
    assert c.breaking is False


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("msg", ["", "   \n  "])
def test_parse_rejects_empty(msg):
    with pytest.raises(ValueError):
        parse_commit(msg)


def test_parsed_commit_is_frozen():
    c = ParsedCommit(type="fix", scope=None, subject="x")
    with pytest.raises(Exception):
        c.subject = "y"  # type: ignore[misc]


# --- next_version: 1.x and later -------------------------------------------


@pytest.mark.parametrize(
    "commits, expected",
    [
        (["fix: a"], "1.2.4"),
        (["feat: a", "fix: b"], "1.3.0"),
        (["feat!: a"], "2.0.0"),
        (["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
        (["chore: tidy", "docs: readme"], "1.2.3"),
        (["random message"], "1.2.3"),
        ([], "1.2.3"),
    ],
)
def test_next_version_from_1x(commits, expected):
    assert next_version("1.2.3", commits) == expected


def test_next_version_accepts_parsed_commits_and_v_prefix():
    parsed = [parse_commit("feat(core): x")]
    assert next_version("v1.2.3", parsed) == "1.3.0"


def test_next_version_breaking_resets_minor_and_patch():
    assert next_version("1.9.7", ["feat!: gone"]) == "2.0.0"


# --- next_version: 0.x pre-1.0 rules ---------------------------------------


def test_pre_1_breaking_bumps_minor():
    assert next_version("0.4.2", ["feat!: remove api"]) == "0.5.0"


def test_pre_1_breaking_footer_bumps_minor():
    assert next_version("0.4.2", ["fix: y\n\nBREAKING CHANGE: z"]) == "0.5.0"


def test_pre_1_feat_bumps_patch():
    assert next_version("0.4.2", ["feat: add"]) == "0.4.3"


def test_pre_1_fix_bumps_patch():
    assert next_version("0.4.2", ["fix: add"]) == "0.4.3"


def test_pre_1_no_release_returns_base():
    assert next_version("0.0.9", ["docs: nothing"]) == "0.0.9"


def test_pre_1_breaking_from_zero_zero():
    assert next_version("0.0.0", ["feat!: first"]) == "0.1.0"


def test_pre_1_highest_change_wins():
    commits = ["fix: a", "feat(x): b", "fix!: c"]
    assert next_version("0.2.5", commits) == "0.3.0"


# --- next_version errors ----------------------------------------------------


@pytest.mark.parametrize(
    "base",
    ["", "1.2", "1.2.3.4", "1.2.3-rc1", "01.2.3", "a.b.c", "1.2.-1"],
)
def test_next_version_rejects_invalid_base(base):
    with pytest.raises(ValueError):
        next_version(base, [])


def test_next_version_rejects_non_string_base():
    with pytest.raises(TypeError):
        next_version(None, [])  # type: ignore[arg-type]


def test_next_version_rejects_bad_commit_type():
    with pytest.raises(TypeError):
        next_version("1.0.0", [42])  # type: ignore[list-item]


def test_next_version_rejects_empty_commit_message():
    with pytest.raises(ValueError):
        next_version("1.0.0", [""])


# --- render_release_notes ---------------------------------------------------


def test_render_groups_in_order():
    commits = [
        "docs: readme",
        "fix: crash",
        "feat: export",
        "feat!: drop v1",
        "misc thing",
    ]
    out = render_release_notes(commits, version="2.0.0")
    assert out == (
        "## [2.0.0]\n"
        "\n"
        "### Breaking changes\n"
        "\n"
        "- drop v1\n"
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
        "- misc thing\n"
        "- readme\n"
    )


def test_render_scoped_entries_and_breaking_not_duplicated():
    out = render_release_notes(["feat(ui)!: new theme\n\nBREAKING CHANGE: x"])
    assert out.count("new theme") == 1
    assert "### Breaking changes" in out
    assert "### Features" not in out
    assert "- **ui:** new theme" in out


def test_render_is_deterministic_regardless_of_input_order():
    a = ["fix(b): two", "fix(a): one", "feat: z", "feat: y"]
    b = list(reversed(a))
    assert render_release_notes(a) == render_release_notes(b)


def test_render_without_version_has_no_heading():
    out = render_release_notes(["fix: one"])
    assert not out.startswith("## ")
    assert out == "### Fixes\n\n- one\n"


def test_render_empty_commits_returns_empty_string():
    assert render_release_notes([]) == ""


def test_render_empty_commits_with_version_has_heading_only():
    assert render_release_notes([], version="1.0.0") == "## [1.0.0]\n"


def test_render_accepts_parsed_commits():
    out = render_release_notes([ParsedCommit(type="fix", scope=None, subject="s")])
    assert out == "### Fixes\n\n- s\n"


def test_render_rejects_bad_commit_type():
    with pytest.raises(TypeError):
        render_release_notes([1])  # type: ignore[list-item]
