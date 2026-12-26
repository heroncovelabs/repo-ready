from repo_ready.codeowners_audit_d25o6a_157 import (
    audit_codeowners,
    is_valid_owner,
    match_rule,
    normalize_path,
    owners_for_path,
    parse_codeowners,
)


def owners(content: str, path: str) -> tuple[str, ...]:
    return owners_for_path(parse_codeowners(content), path)


# C1: parsing ---------------------------------------------------------------

def test_c1_full_line_comments_and_blank_lines_are_skipped() -> None:
    rules = parse_codeowners("# header\n\n*.py @py\n")
    assert [(r.line, r.pattern) for r in rules] == [(3, "*.py")]


def test_c1_inline_comment_is_not_an_owner() -> None:
    rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
    assert rules[0].owners == ("@js-owner",)
    assert rules[0].invalid_owners == ()


def test_c1_inline_comment_directly_after_pattern_gives_no_owner() -> None:
    rules = parse_codeowners("*.js #no owner here\n")
    assert rules[0].owners == ()
    assert rules[0].valid


def test_c1_escaped_hash_is_literal_pattern() -> None:
    rules = parse_codeowners("\\#notes @me\n")
    assert rules[0].pattern == "\\#notes"
    assert owners("\\#notes @me\n", "a/#notes") == ("@me",)


def test_c1_directory_prefix_owns_contents_recursively() -> None:
    assert owners("docs/ @docs\n", "docs/a/b.md") == ("@docs",)
    assert owners("docs/ @docs\n", "docs") == ()


def test_c1_glob_wildcards() -> None:
    assert match_rule("*.md", "README.md")
    assert match_rule("*.md", "guide/intro.md")
    assert not match_rule("*.md", "guide/intro.txt")
    assert match_rule("file?.txt", "file1.txt")
    assert not match_rule("file?.txt", "file12.txt")
    assert match_rule("src/**/test.py", "src/test.py")
    assert match_rule("src/**/test.py", "src/a/b/test.py")
    assert match_rule("**/logs", "x/y/logs/z.txt")


def test_c1_last_match_wins() -> None:
    content = "* @everyone\n*.py @py\nsrc/ @src\n"
    assert owners(content, "src/app.py") == ("@src",)
    assert owners(content, "lib/app.py") == ("@py",)
    assert owners(content, "README") == ("@everyone",)


# C2: resolution, shadowed/dead rules, invalid handles ---------------------

def test_c2_earlier_rule_does_not_override_later_rule() -> None:
    assert owners("/a.py @late\n*.py @early\n", "a.py") == ("@early",)


def test_c2_pattern_without_owners_clears_ownership() -> None:
    assert owners("* @team\n/vendor\n", "vendor/x.c") == ()


def test_c2_line_with_invalid_owner_is_ignored_when_resolving() -> None:
    content = "* @team\n*.py not-an-owner\n"
    assert owners(content, "a.py") == ("@team",)


def test_c2_valid_owner_forms() -> None:
    assert is_valid_owner("@octocat")
    assert is_valid_owner("@github/core-team")
    assert is_valid_owner("dev@example.com")
    assert not is_valid_owner("octocat")
    assert not is_valid_owner("@-bad")
    assert not is_valid_owner("@bad--name")
    assert not is_valid_owner("@" + "a" * 40)


def test_c2_invalid_owner_handle_is_reported() -> None:
    report = audit_codeowners("* @team\n*.py @bad--name @ok\n", ["a.py"])
    kinds = [(i.line, i.kind) for i in report.issues]
    assert (2, "invalid-owner") in kinds
    assert "@bad--name" in report.issues[0].message


def test_c2_shadowed_rule_is_reported_dead() -> None:
    report = audit_codeowners("*.py @first\n*.py @second\n", ["a.py", "b.py"])
    assert [(i.line, i.kind) for i in report.issues] == [(1, "dead")]
    assert report.owned == ("a.py", "b.py")


def test_c2_rule_matching_nothing_is_reported_dead() -> None:
    report = audit_codeowners("/missing/ @nobody\n", ["src/a.py"])
    assert [(i.line, i.kind) for i in report.issues] == [(1, "dead")]


def test_c2_rule_winning_some_path_is_not_dead() -> None:
    report = audit_codeowners("* @all\n*.py @py\n", ["a.py", "b.txt"])
    assert report.issues == ()


def test_c2_unowned_paths_are_detected() -> None:
    report = audit_codeowners("/src/ @src\n", ["src/a.py", "docs/b.md"])
    assert report.owned == ("src/a.py",)
    assert report.unowned == ("docs/b.md",)
    assert not report.ok


def test_c2_path_normalization_and_duplicates() -> None:
    assert normalize_path("./src/a.py") == "src/a.py"
    report = audit_codeowners("* @all\n", ["./a.py", "a.py", "/b.py"])
    assert report.owned == ("a.py", "b.py")


# C3: per-owner counts and coverage ---------------------------------------

def test_c3_per_owner_counts_are_sorted_and_deterministic() -> None:
    content = "* @zed\n/src/ @alice @bob\n/src/web/ @carol\n"
    files = ["README", "src/a.py", "src/web/b.js", "src/web/c.js"]
    report = audit_codeowners(content, files)
    assert report.owner_counts == (("@alice", 1), ("@bob", 1), ("@carol", 2), ("@zed", 1))


def test_c3_coverage_percentage() -> None:
    report = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "docs/c", "d/e"])
    assert report.total == 4
    assert report.coverage_percent == 50.0


def test_c3_coverage_rounds_to_two_decimals() -> None:
    rep = audit_codeowners("/a @x\n", ["a", "b", "c"])
    assert rep.coverage_percent == 33.33


def test_c3_no_tracked_files_is_fully_covered() -> None:
    assert audit_codeowners("* @all\n", []).coverage_percent == 100.0


# C4: precedence, anchoring, dead rules, unowned files --------------------

def test_c4_precedence_order() -> None:
    content = "* @a\n*.py @b\n/tools/*.py @c\n"
    assert owners(content, "tools/x.py") == ("@c",)
    assert owners(content, "pkg/x.py") == ("@b",)
    assert owners(content, "pkg/x.md") == ("@a",)


def test_c4_unanchored_pattern_matches_at_any_depth() -> None:
    assert owners("build/ @ci\n", "pkg/build/out.o") == ("@ci",)
    assert owners("build @ci\n", "a/b/build") == ("@ci",)


def test_c4_anchored_pattern_matches_only_at_root() -> None:
    assert owners("/build/ @ci\n", "pkg/build/out.o") == ()
    assert owners("/build/ @ci\n", "build/out.o") == ("@ci",)
    assert owners("docs/api @d\n", "x/docs/api") == ()
    assert owners("docs/api @d\n", "docs/api/v1.md") == ("@d",)


def test_c4_single_star_leaf_matches_direct_children_only() -> None:
    assert owners("/docs/* @d\n", "docs/intro.md") == ("@d",)
    assert owners("/docs/* @d\n", "docs/deep/intro.md") == ()


def test_c4_directory_pattern_does_not_match_same_named_file() -> None:
    assert owners("build/ @ci\n", "build") == ()


def test_c4_dead_rules_are_reported_with_line_numbers() -> None:
    content = "*.py @a\n\n*.py @b\n/none/ @c\n"
    report = audit_codeowners(content, ["x.py", "y/z.txt"])
    assert [(i.line, i.kind) for i in report.issues] == [(1, "dead"), (4, "dead")]


def test_c4_unowned_files_listed_and_not_counted_for_owners() -> None:
    report = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
    assert report.unowned == ("README.md",)
    assert report.owner_counts == (("@src", 1),)
    assert not report.ok
