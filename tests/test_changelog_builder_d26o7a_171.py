import pytest

from repo_ready.changelog_builder_d26o7a_171 import (
    ParsedCommit,
    bump_level,
    build_release,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


# C1: parsing ---------------------------------------------------------------

def test_parse_plain_type_and_subject():
    c = parse_commit("fix: handle empty input")
    assert c.conventional is True
    assert c.type == "fix"
    assert c.scope is None
    assert c.subject == "handle empty input"
    assert c.breaking is False
    assert c.breaking_description is None


def test_parse_type_is_lowercased():
    assert parse_commit("Feat: Add thing").type == "feat"


def test_parse_scope_is_captured():
    c = parse_commit("feat(parser): support footers")
    assert c.scope == "parser"
    assert c.type == "feat"
    assert c.subject == "support footers"


def test_parse_bang_marks_breaking_without_footer():
    c = parse_commit("refactor(api)!: drop v1 endpoints")
    assert c.breaking is True
    assert c.breaking_description is None
    assert c.scope == "api"


def test_parse_breaking_change_footer_colon():
    msg = "feat: new config\n\nBody text.\n\nBREAKING CHANGE: config file moved"
    c = parse_commit(msg)
    assert c.breaking is True
    assert c.breaking_description == "config file moved"
    assert c.subject == "new config"


def test_parse_breaking_hyphen_footer_and_hash_separator():
    c = parse_commit("fix: x\n\nBREAKING-CHANGE #old flag removed")
    assert c.breaking is True
    assert c.breaking_description == "old flag removed"


def test_parse_non_conventional_message_is_not_raising():
    c = parse_commit("Update the README\n\nmore detail")
    assert c.conventional is False
    assert c.type is None
    assert c.scope is None
    assert c.subject == "Update the README"
    assert c.breaking is False


def test_parse_non_conventional_with_breaking_footer_is_breaking():
    c = parse_commit("misc changes\n\nBREAKING CHANGE: removed stuff")
    assert c.conventional is False
    assert c.breaking is True


def test_parse_empty_scope_is_non_conventional():
    assert parse_commit("feat(): nothing").conventional is False


def test_parse_missing_space_after_colon_is_non_conventional():
    assert parse_commit("feat:no space").conventional is False


def test_parse_empty_subject_is_non_conventional():
    assert parse_commit("feat: ").conventional is False


def test_parse_breaking_footer_must_be_uppercase():
    c = parse_commit("fix: y\n\nbreaking change: lowercase is not a footer")
    assert c.breaking is False


def test_parse_crlf_message():
    c = parse_commit("feat(ui): button\r\n\r\nBREAKING CHANGE: gone\r\n")
    assert c.scope == "ui"
    assert c.breaking is True
    assert c.breaking_description == "gone"


def test_parsed_commit_is_frozen():
    c = parse_commit("fix: a")
    with pytest.raises(Exception):
        c.subject = "b"  # type: ignore[misc]


# C2: versions and 0.x rules -----------------------------------------------

def test_parse_version_accepts_v_prefix():
    assert parse_version("v1.2.3") == (1, 2, 3)


@pytest.mark.parametrize("bad", ["1.2", "1.2.3-rc1", "a.b.c", "01.0.0", ""])
def test_parse_version_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


def test_next_version_patch_for_fix_on_stable():
    assert next_version("1.2.3", ["fix: a"]) == "1.2.4"


def test_next_version_minor_for_feat_on_stable():
    assert next_version("1.2.3", ["feat: a", "fix: b"]) == "1.3.0"


def test_next_version_major_for_breaking_on_stable():
    assert next_version("1.2.3", ["feat!: a", "fix: b"]) == "2.0.0"


def test_next_version_major_for_breaking_footer_on_stable():
    assert next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: x"]) == "2.0.0"


def test_next_version_pre1_breaking_bumps_minor_not_major():
    assert next_version("0.4.2", ["feat!: drop thing"]) == "0.5.0"


def test_next_version_pre1_breaking_footer_bumps_minor():
    assert next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: x"]) == "0.5.0"


def test_next_version_pre1_feat_bumps_minor():
    assert next_version("0.4.2", ["feat(core): add"]) == "0.5.0"


def test_next_version_pre1_fix_bumps_patch():
    assert next_version("0.4.2", ["fix: a"]) == "0.4.3"


def test_next_version_pre1_breaking_wins_over_feat_and_fix():
    assert next_version("0.4.2", ["fix: a", "feat: b", "feat!: c"]) == "0.5.0"


def test_next_version_no_releasable_commits_is_unchanged():
    assert next_version("1.0.0", ["docs: readme", "random text"]) == "1.0.0"
    assert next_version("0.9.1", ["chore: deps"]) == "0.9.1"


def test_next_version_accepts_v_prefixed_base():
    assert next_version("v0.1.0", ["fix: a"]) == "0.1.1"


def test_next_version_empty_commit_list():
    assert next_version("2.0.0", []) == "2.0.0"


def test_bump_level_reports_pre1_independent_level():
    assert bump_level(["feat!: a"]) == "major"
    assert bump_level(["feat: a"]) == "minor"
    assert bump_level(["fix: a"]) == "patch"
    assert bump_level(["docs: a"]) is None


def test_next_version_is_order_independent():
    commits = ["fix: a", "feat: b", "feat!: c"]
    assert next_version("0.4.2", commits) == next_version("0.4.2", list(reversed(commits)))


# C3: rendering ------------------------------------------------------------

def test_render_orders_sections_breaking_features_fixes_other():
    commits = [
        "docs: readme",
        "fix: bug",
        "feat: thing",
        "feat!: rewrite",
        "misc note",
    ]
    notes = render_release_notes("1.0.0", commits)
    headings = [l for l in notes.splitlines() if l.startswith("### ")]
    assert headings == [
        "### Breaking Changes",
        "### Features",
        "### Fixes",
        "### Other Changes",
    ]


def test_render_breaking_commit_only_listed_under_breaking():
    notes = render_release_notes("2.0.0", ["feat(api)!: drop v1"])
    assert "### Breaking Changes" in notes
    assert "### Features" not in notes
    assert notes.count("drop v1") == 1


def test_render_scoped_entry_format():
    notes = render_release_notes("1.1.0", ["feat(parser): add footers"])
    assert "- **parser:** add footers" in notes


def test_render_unscoped_entry_format():
    notes = render_release_notes("1.0.1", ["fix: crash"])
    assert "- **" not in notes
    assert "\n- crash\n" in notes


def test_render_non_conventional_goes_to_other_without_scope_prefix():
    notes = render_release_notes("1.0.1", ["Tidy up imports"])
    assert "### Other Changes" in notes
    assert "- Tidy up imports" in notes


def test_render_omits_empty_sections():
    notes = render_release_notes("1.0.1", ["fix: a"])
    assert "### Breaking Changes" not in notes
    assert "### Features" not in notes
    assert "### Other Changes" not in notes
    assert "### Fixes" in notes


def test_render_heading_and_trailing_newline():
    notes = render_release_notes("0.3.0", ["feat: a"])
    assert notes.startswith("## [0.3.0]\n")
    assert notes.endswith("- a\n")


def test_render_is_deterministic_regardless_of_input_order():
    commits = ["fix: b", "fix(z): a", "fix(a): c", "feat: x"]
    assert render_release_notes("1.0.0", commits) == render_release_notes(
        "1.0.0", list(reversed(commits))
    )


def test_render_accepts_parsed_commits():
    parsed = parse_commit("feat(x): y")
    assert "- **x:** y" in render_release_notes("1.0.0", [parsed])


def test_parsed_commit_direct_construction_renders():
    c = ParsedCommit(raw="fix: z", conventional=True, type="fix", scope=None,
                     subject="z", breaking=False)
    assert render_release_notes("1.0.0", [c]).endswith("- z\n")


def test_build_release_combines_version_bump_and_notes():
    rel = build_release("0.4.2", ["feat(core): add", "fix: bug"])
    assert rel.version == "0.5.0"
    assert rel.bump == "minor"
    assert rel.notes.startswith("## [0.5.0]")
    assert "- **core:** add" in rel.notes


# C4 explicit coverage: breaking footers, scoped, non-conventional, 0.x bumps

def test_c4_breaking_footer_on_scoped_commit_pre1():
    msg = "feat(auth)!: switch tokens\n\nBREAKING CHANGE: tokens are opaque"
    c = parse_commit(msg)
    assert (c.scope, c.breaking, c.breaking_description) == ("auth", True, "tokens are opaque")
    assert next_version("0.2.0", [msg]) == "0.3.0"
    notes = render_release_notes("0.3.0", [msg])
    assert "### Breaking Changes" in notes
    assert "- **auth:** switch tokens" in notes


def test_c4_non_conventional_commits_never_bump():
    assert next_version("1.4.0", ["Merge branch 'x'", "wip"]) == "1.4.0"
    assert next_version("0.4.0", ["Merge branch 'x'"]) == "0.4.0"
