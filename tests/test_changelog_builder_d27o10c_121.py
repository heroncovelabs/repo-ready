import pytest

from repo_ready.changelog_builder_d27o10c_121 import (
    Commit,
    determine_bump,
    group_commits,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


# C1: parsing ---------------------------------------------------------------

def test_parse_type_and_subject():
    p = parse_commit("fix: handle empty input")
    assert p.conventional is True
    assert p.type == "fix"
    assert p.scope is None
    assert p.subject == "handle empty input"
    assert p.breaking is False
    assert p.footers == ()


def test_parse_type_is_lowercased():
    assert parse_commit("FEAT: loud").type == "feat"


def test_parse_scope_is_extracted():
    p = parse_commit("feat(parser): add lookahead")
    assert p.type == "feat"
    assert p.scope == "parser"
    assert p.subject == "add lookahead"


def test_parse_breaking_bang_marker_without_footer():
    p = parse_commit("refactor(api)!: drop v1 endpoints")
    assert p.breaking is True
    assert p.breaking_description == "drop v1 endpoints"


def test_parse_body_and_footers_separated():
    msg = "feat: x\n\nLonger body text.\n\nReviewed-by: Ann\nRefs: #12"
    p = parse_commit(msg)
    assert p.body == "Longer body text."
    assert [(f.token, f.value) for f in p.footers] == [
        ("Reviewed-by", "Ann"),
        ("Refs", "#12"),
    ]


def test_parse_crlf_line_endings():
    p = parse_commit("fix(core): crlf\r\n\r\nbody line\r\n")
    assert p.type == "fix" and p.scope == "core" and p.subject == "crlf"
    assert p.body == "body line"


def test_empty_scope_is_treated_as_no_scope():
    p = parse_commit("fix(): empty scope")
    assert p.conventional is True
    assert p.scope is None


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]


# C4: breaking footers ------------------------------------------------------

def test_breaking_change_footer_marks_commit_breaking():
    msg = "feat(auth): new token format\n\nBREAKING CHANGE: tokens are now JWT"
    p = parse_commit(msg)
    assert p.breaking is True
    assert p.breaking_description == "tokens are now JWT"
    assert p.type == "feat"
    assert p.scope == "auth"


def test_breaking_hyphen_footer_is_recognised():
    msg = "fix: change default\n\nBREAKING-CHANGE: default port moved"
    p = parse_commit(msg)
    assert p.breaking is True
    assert p.breaking_description == "default port moved"


def test_lowercase_breaking_change_token_is_not_a_footer():
    # Lowercase "breaking change" is not a recognised footer token.
    p = parse_commit("fix: x\n\nbreaking change: nope")
    assert p.breaking is False


def test_breaking_footer_multiline_value_is_kept():
    msg = "feat: y\n\nBREAKING CHANGE: first line\nsecond line"
    p = parse_commit(msg)
    assert p.breaking_description == "first line\nsecond line"


def test_breaking_footer_bumps_major_on_stable_version():
    assert next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]) == "2.0.0"


def test_breaking_bang_bumps_major_on_stable_version():
    assert next_version("1.2.3", ["chore(api)!: remove"]) == "2.0.0"


def test_breaking_footer_is_grouped_as_breaking_and_rendered():
    notes = render_release_notes(
        "2.0.0",
        ["feat(auth): new token\n\nBREAKING CHANGE: tokens are JWT"],
    )
    assert "### Breaking Changes" in notes
    assert "- **auth:** new token (tokens are JWT)" in notes
    assert "### Features" not in notes


# C1 + C4: non-conventional messages ----------------------------------------

@pytest.mark.parametrize(
    "msg",
    [
        "Update README",
        "WIP",
        "fix:no space after colon",
        "fix : spaced type",
        "fix:",
        "",
        "Merge branch 'main'",
    ],
)
def test_non_conventional_messages_are_flagged(msg):
    p = parse_commit(msg)
    assert p.conventional is False
    assert p.type is None
    assert p.breaking is False


def test_non_conventional_commit_does_not_bump():
    assert next_version("1.0.0", ["Update README"]) == "1.0.0"
    assert determine_bump("1.0.0", ["Update README"]) is None


def test_non_conventional_commit_goes_to_other_changes():
    groups = group_commits(["Update README"])
    assert [p.subject for p in groups["other"]] == ["Update README"]
    notes = render_release_notes("1.0.0", ["Update README"])
    assert "### Other Changes" in notes
    assert "- Update README" in notes


def test_non_conventional_breaking_text_is_not_breaking():
    assert parse_commit("BREAKING CHANGE: no header here").breaking is False


# C4: scoped commits --------------------------------------------------------

def test_scoped_feat_bumps_minor_on_stable_version():
    assert next_version("1.2.3", ["feat(cli): add flag"]) == "1.3.0"


def test_scoped_fix_bumps_patch():
    assert next_version("1.2.3", ["fix(cli): typo"]) == "1.2.4"


def test_scoped_commit_renders_scope_prefix():
    notes = render_release_notes("1.3.0", ["feat(cli): add flag"])
    assert "- **cli:** add flag" in notes


def test_non_bumping_types_do_not_release():
    msgs = ["docs: readme", "chore(ci): tweak", "style: fmt", "test: more"]
    assert next_version("1.2.3", msgs) == "1.2.3"


def test_perf_and_revert_count_as_fixes():
    groups = group_commits(["perf(db): faster", "revert: undo thing"])
    assert len(groups["fix"]) == 2
    assert next_version("1.2.3", ["perf(db): faster"]) == "1.2.4"


def test_strongest_bump_wins():
    msgs = ["fix: a", "feat: b", "docs: c", "fix!: d"]
    assert determine_bump("1.2.3", msgs) == "major"
    assert next_version("1.2.3", msgs) == "2.0.0"


# C2: SemVer computation ----------------------------------------------------

def test_major_resets_minor_and_patch():
    assert next_version("3.4.5", ["feat!: x"]) == "4.0.0"


def test_minor_resets_patch():
    assert next_version("3.4.5", ["feat: x", "fix: y"]) == "3.5.0"


def test_patch_bump_increments_patch_only():
    assert next_version("3.4.5", ["fix: y"]) == "3.4.6"


def test_v_prefix_is_accepted_and_stripped():
    assert next_version("v1.0.0", ["fix: a"]) == "1.0.1"


def test_no_releasable_commits_returns_base():
    assert next_version("0.4.0", []) == "0.4.0"


def test_accepts_commit_objects():
    assert next_version("1.0.0", [Commit("feat: a", sha="abc")]) == "1.1.0"


@pytest.mark.parametrize("bad", ["1.2", "a.b.c", "1.2.3.4", "01.2.3", ""])
def test_invalid_base_version_raises(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


# C4: 0.x pre-1.0 bumps -----------------------------------------------------

def test_pre_1_0_breaking_bumps_minor_not_major():
    assert next_version("0.4.2", ["feat!: remove thing"]) == "0.5.0"


def test_pre_1_0_breaking_footer_bumps_minor():
    assert next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]) == "0.5.0"


def test_pre_1_0_feat_bumps_patch_not_minor():
    assert next_version("0.4.2", ["feat: new"]) == "0.4.3"


def test_pre_1_0_fix_bumps_patch():
    assert next_version("0.4.2", ["fix: new"]) == "0.4.3"


def test_pre_1_0_breaking_plus_feat_bumps_minor_once():
    assert next_version("0.4.2", ["feat: a", "feat!: b", "fix: c"]) == "0.5.0"


def test_pre_1_0_no_major_bump_even_for_breaking():
    assert next_version("0.9.9", ["feat!: x"]) == "0.10.0"


def test_stable_boundary_1_0_0_uses_major_rules():
    assert next_version("0.9.0", ["feat!: x"]) == "0.10.0"
    assert next_version("1.0.0", ["feat: x"]) == "1.1.0"


# C3: deterministic rendering -----------------------------------------------

def test_sections_are_ordered_breaking_features_fixes_other():
    msgs = [
        "docs: docs",
        "fix: a bug",
        "feat: a feature",
        "feat(x)!: breaking one",
        "Random commit",
    ]
    notes = render_release_notes("2.0.0", msgs, date="2024-05-01")
    expected = (
        "## [2.0.0] - 2024-05-01\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **x:** breaking one\n"
        "\n"
        "### Features\n"
        "\n"
        "- a feature\n"
        "\n"
        "### Fixes\n"
        "\n"
        "- a bug\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- docs\n"
        "- Random commit\n"
    )
    assert notes == expected


def test_empty_sections_are_omitted():
    notes = render_release_notes("1.0.1", ["fix: only"])
    assert "### Features" not in notes
    assert "### Breaking Changes" not in notes
    assert "### Fixes" in notes


def test_render_is_deterministic_for_same_input():
    msgs = ["feat: b", "fix: a", "feat(s): c"]
    assert render_release_notes("1.1.0", msgs) == render_release_notes("1.1.0", msgs)


def test_render_keeps_input_order_within_section():
    notes = render_release_notes("1.1.0", ["feat: second", "feat: first"])
    assert notes.index("second") < notes.index("first")


def test_render_without_date_has_plain_heading():
    notes = render_release_notes("1.1.0", ["feat: a"])
    assert notes.splitlines()[0] == "## [1.1.0]"
    assert notes.endswith("\n") and not notes.endswith("\n\n")


def test_render_rejects_invalid_version():
    with pytest.raises(ValueError):
        render_release_notes("not-a-version", ["feat: a"])
