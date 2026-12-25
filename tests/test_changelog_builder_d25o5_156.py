import pytest

from repo_ready.changelog_builder_d25o5_156 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


# --- parse_commit -----------------------------------------------------------


def test_parse_simple_feat():
    c = parse_commit("feat: add thing")
    assert c.conventional is True
    assert c.type == "feat"
    assert c.scope is None
    assert c.subject == "add thing"
    assert c.breaking is False
    assert c.breaking_notes == ()


def test_parse_scoped_commit_and_type_is_lowercased():
    c = parse_commit("Fix(api): handle nulls")
    assert c.type == "fix"
    assert c.scope == "api"
    assert c.subject == "handle nulls"
    assert c.breaking is False


def test_parse_bang_marks_breaking_without_footer():
    c = parse_commit("feat(core)!: drop python 3.8")
    assert c.breaking is True
    assert c.breaking_notes == ()
    assert c.scope == "core"


def test_parse_breaking_change_footer():
    msg = "feat: new config\n\nSome details.\n\nBREAKING CHANGE: config file renamed"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_notes == ("config file renamed",)
    assert c.body.endswith("BREAKING CHANGE: config file renamed")


def test_parse_breaking_hyphen_footer_and_crlf():
    msg = "fix: x\r\n\r\nBREAKING-CHANGE: removed y"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_notes == ("removed y",)


def test_breaking_footer_is_not_detected_in_subject_line():
    c = parse_commit("chore: BREAKING CHANGE: nope")
    assert c.breaking is False


def test_non_conventional_message():
    c = parse_commit("Update the readme\n\nmore text")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.subject == "Update the readme"
    assert c.breaking is False


def test_non_conventional_ignores_breaking_footer():
    c = parse_commit("misc change\n\nBREAKING CHANGE: whatever")
    assert c.conventional is False
    assert c.breaking is False


@pytest.mark.parametrize(
    "msg",
    ["feat add x", "feat:", "feat:   ", "feat(): empty scope", "(scope): x", "fe-at: x"],
)
def test_malformed_headers_are_non_conventional(msg):
    assert parse_commit(msg).conventional is False


def test_parse_commit_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("msg", ["", "   \n  "])
def test_parse_commit_rejects_empty(msg):
    with pytest.raises(ValueError):
        parse_commit(msg)


def test_commit_is_frozen_dataclass():
    c = parse_commit("feat: a")
    assert isinstance(c, ConventionalCommit)
    with pytest.raises(Exception):
        c.subject = "b"  # type: ignore[misc]


# --- next_version -----------------------------------------------------------


def test_no_releasable_commits_keeps_base():
    assert next_version("1.2.3", ["docs: x", "chore: y", "random text"]) == "1.2.3"


def test_empty_commit_list_keeps_base():
    assert next_version("1.2.3", []) == "1.2.3"


def test_leading_v_is_accepted_and_dropped():
    assert next_version("v1.2.3", ["fix: a"]) == "1.2.4"
    assert next_version("v1.2.3", []) == "1.2.3"


def test_fix_bumps_patch():
    assert next_version("1.2.3", ["fix: a", "docs: b"]) == "1.2.4"


def test_feat_bumps_minor_and_resets_patch():
    assert next_version("1.2.3", ["fix: a", "feat: b"]) == "1.3.0"


def test_breaking_bumps_major_and_resets():
    assert next_version("1.2.3", ["feat: a", "fix: b", "refactor!: c"]) == "2.0.0"


def test_breaking_footer_bumps_major():
    msg = "fix: thing\n\nBREAKING CHANGE: gone"
    assert next_version("1.4.2", [msg]) == "2.0.0"


def test_scoped_breaking_bumps_major():
    assert next_version("3.1.0", ["feat(ui)!: rewrite"]) == "4.0.0"


def test_scoped_feat_and_fix_bumps():
    assert next_version("1.0.0", ["feat(api): x"]) == "1.1.0"
    assert next_version("1.0.0", ["fix(api): x"]) == "1.0.1"


def test_non_conventional_commits_do_not_bump():
    assert next_version("1.0.0", ["Add stuff", "Fix stuff"]) == "1.0.0"


def test_accepts_parsed_commits():
    commits = [parse_commit("feat: a"), parse_commit("fix: b")]
    assert next_version("1.0.0", commits) == "1.1.0"


def test_accepts_iterables():
    assert next_version("1.0.0", (m for m in ["fix: a"])) == "1.0.1"


# 0.x pre-1.0 rules: the breaking slot is minor, everything else is patch.
def test_pre_1_0_breaking_bumps_minor():
    assert next_version("0.2.5", ["feat!: drop api"]) == "0.3.0"


def test_pre_1_0_breaking_footer_bumps_minor():
    assert next_version("0.2.5", ["fix: x\n\nBREAKING CHANGE: y"]) == "0.3.0"


def test_pre_1_0_feat_bumps_patch():
    assert next_version("0.2.5", ["feat: a"]) == "0.2.6"


def test_pre_1_0_fix_bumps_patch():
    assert next_version("0.2.5", ["fix: a"]) == "0.2.6"


def test_pre_1_0_never_promotes_to_1_0_0():
    assert next_version("0.9.9", ["feat!: x", "feat: y"]) == "0.10.0"


def test_pre_1_0_no_releasable_commits_keeps_base():
    assert next_version("0.0.0", ["docs: x"]) == "0.0.0"


@pytest.mark.parametrize("base", ["1.2", "1.2.3.4", "a.b.c", "", "1.2.3-rc1", "01.2.3"])
def test_invalid_base_raises_value_error(base):
    with pytest.raises(ValueError):
        next_version(base, ["fix: a"])


def test_non_string_base_raises_type_error():
    with pytest.raises(TypeError):
        next_version(None, [])  # type: ignore[arg-type]


def test_next_version_propagates_empty_commit_error():
    with pytest.raises(ValueError):
        next_version("1.0.0", [""])


# --- render_release_notes ---------------------------------------------------


def test_render_groups_in_order_and_omits_empty_groups():
    commits = [
        "chore: tidy",
        "fix(db): close cursors",
        "feat: add export",
        "feat(api)!: rename endpoint",
        "Random message",
    ]
    out = render_release_notes("2.0.0", commits)
    expected = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "- **api:** rename endpoint\n"
        "\n"
        "### Features\n"
        "- add export\n"
        "\n"
        "### Fixes\n"
        "- **db:** close cursors\n"
        "\n"
        "### Other Changes\n"
        "- tidy\n"
        "- Random message\n"
    )
    assert out == expected


def test_breaking_feat_only_listed_once():
    out = render_release_notes("3.0.0", ["feat: a\n\nBREAKING CHANGE: b"])
    assert out.count("- a") == 1
    assert "### Features" not in out
    assert "### Breaking Changes\n- a\n" in out


def test_render_is_deterministic_and_keeps_input_order():
    commits = ["fix: b", "fix: a"]
    assert render_release_notes("1.0.1", commits) == render_release_notes("1.0.1", commits)
    out = render_release_notes("1.0.1", commits)
    assert out.index("- b") < out.index("- a")


def test_render_with_no_commits_has_only_heading():
    assert render_release_notes("0.1.0", []) == "## 0.1.0\n"


def test_render_accepts_parsed_commits():
    out = render_release_notes("1.0.0", [parse_commit("feat(x): y")])
    assert "- **x:** y" in out


def test_render_rejects_non_string_version():
    with pytest.raises(TypeError):
        render_release_notes(None, [])  # type: ignore[arg-type]


def test_render_propagates_empty_message_error():
    with pytest.raises(ValueError):
        render_release_notes("1.0.0", [" "])
