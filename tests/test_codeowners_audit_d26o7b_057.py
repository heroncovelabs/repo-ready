from fractions import Fraction

from repo_ready.codeowners_audit_d26o7b_057 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


# --- parsing (C1) ---------------------------------------------------------

def test_parse_skips_blank_and_full_line_comments():
    rules = parse_codeowners("# header\n\n   \n*.py @py-owner\n")
    assert [(r.line, r.pattern) for r in rules] == [(4, "*.py")]


def test_parse_inline_comment_is_not_an_owner():
    rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
    assert rules[0].owners == ("@js-owner",)
    assert rules[0].invalid_owners == ()


def test_inline_comment_text_is_not_reported_as_invalid_owner():
    rules = parse_codeowners("*.js @js-owner #not-an-owner !!! bad@@\n")
    assert rules[0].owners == ("@js-owner",)
    assert rules[0].invalid_owners == ()
    audit = audit_codeowners("*.js @js-owner #not-an-owner !!!\n", ["a.js"])
    assert not [i for i in audit.issues if i.kind == "invalid-owner"]


def test_inline_comment_right_after_pattern_leaves_rule_ownerless():
    rules = parse_codeowners("docs/ #no owner here\n")
    assert rules[0].owners == ()
    assert resolve_owners(rules, "docs/a.md") == ()


def test_escaped_hash_is_a_pattern_not_a_comment():
    rules = parse_codeowners("\\#special @owner\n")
    assert rules[0].pattern == "\\#special"
    assert pattern_matches("\\#special", "#special")


def test_parse_keeps_multiple_owners_in_order():
    rules = parse_codeowners("/src/ @a @org/team a@example.com\n")
    assert rules[0].owners == ("@a", "@org/team", "a@example.com")


# --- matching: anchored vs unanchored (C1, C4) -----------------------------

def test_unanchored_name_matches_at_any_depth():
    assert pattern_matches("docs", "docs/readme.md")
    assert pattern_matches("docs", "a/b/docs/readme.md")
    assert pattern_matches("*.js", "x/y/app.js")


def test_anchored_leading_slash_matches_only_at_root():
    assert pattern_matches("/docs", "docs/readme.md")
    assert not pattern_matches("/docs", "a/docs/readme.md")


def test_pattern_with_inner_slash_is_anchored():
    assert pattern_matches("src/lib", "src/lib/x.py")
    assert not pattern_matches("src/lib", "other/src/lib/x.py")


def test_trailing_slash_matches_directory_contents_only():
    assert pattern_matches("build/", "build/out/a.bin")
    assert pattern_matches("build/", "pkg/build/out/a.bin")
    assert not pattern_matches("build/", "build")  # a file named build


def test_glob_star_does_not_cross_directories():
    assert pattern_matches("docs/*", "docs/guide.md")
    assert not pattern_matches("docs/*", "docs/deep/guide.md")
    assert pattern_matches("*.md", "guide.md")
    assert not pattern_matches("/*.md", "sub/guide.md")


def test_double_star_spans_directories():
    assert pattern_matches("docs/**", "docs/a/b/c.md")
    assert not pattern_matches("docs/**", "docs")
    assert pattern_matches("**/logs", "a/b/logs/x.txt")
    assert pattern_matches("a/**/z.txt", "a/z.txt")
    assert pattern_matches("a/**/z.txt", "a/b/c/z.txt")


def test_question_mark_matches_single_non_slash_char():
    assert pattern_matches("file?.txt", "file1.txt")
    assert not pattern_matches("file?.txt", "file12.txt")


def test_literal_directory_name_owns_its_contents_but_glob_child_does_not():
    assert pattern_matches("docs", "docs/a/b.md")
    assert not pattern_matches("docs/*", "docs/a/b.md")


# --- precedence: last match wins (C1, C4) ----------------------------------

def test_last_matching_rule_wins():
    rules = parse_codeowners(
        "* @default\n"
        "*.py @py\n"
        "/src/ @src\n"
    )
    assert resolve_owners(rules, "src/a.py") == ("@src",)
    assert resolve_owners(rules, "tools/a.py") == ("@py",)
    assert resolve_owners(rules, "README.md") == ("@default",)


def test_later_rule_overrides_earlier_even_if_less_specific():
    rules = parse_codeowners("/docs/ @docs\n* @everyone\n")
    assert resolve_owners(rules, "docs/x.md") == ("@everyone",)


def test_ownerless_later_rule_unowns_path():
    rules = parse_codeowners("* @all\n/vendor/\n")
    assert resolve_owners(rules, "vendor/lib.c") == ()
    assert resolve_owners(rules, "src/main.c") == ("@all",)


def test_invalid_owner_rule_is_ignored_when_resolving():
    rules = parse_codeowners("* @all\n*.py not-valid\n")
    assert resolve_owners(rules, "a.py") == ("@all",)


# --- audit: unowned, dead rules, invalid owners (C2, C3, C4) ---------------

def test_unowned_files_are_detected():
    audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
    assert audit.owned == ("src/a.py",)
    assert audit.unowned == ("README.md",)
    assert not audit.ok


def test_shadowed_dead_rule_is_reported():
    content = "/src/ @first\n/src/ @second\n"
    audit = audit_codeowners(content, ["src/a.py"])
    shadowed = [i for i in audit.issues if i.kind == "shadowed"]
    assert [i.line for i in shadowed] == [1]
    assert resolve_owners(audit.rules, "src/a.py") == ("@second",)


def test_rule_that_still_wins_somewhere_is_not_shadowed():
    content = "* @all\n/src/ @src\n"
    audit = audit_codeowners(content, ["src/a.py", "README.md"])
    assert not [i for i in audit.issues if i.kind == "shadowed"]


def test_rule_matching_no_tracked_file_is_not_reported_as_shadowed():
    audit = audit_codeowners("/nothing/ @x\n* @y\n", ["a.txt"])
    assert not [i for i in audit.issues if i.kind == "shadowed"]


def test_invalid_owner_handle_is_reported_with_line():
    audit = audit_codeowners("* @ok\n*.md @bad-@@handle\n", ["a.md"])
    invalid = [i for i in audit.issues if i.kind == "invalid-owner"]
    assert [i.line for i in invalid] == [2]


def test_valid_handle_forms():
    assert is_valid_owner("@octocat")
    assert is_valid_owner("@github/core-team")
    assert is_valid_owner("dev@example.com")
    assert not is_valid_owner("octocat")
    assert not is_valid_owner("@-bad")
    assert not is_valid_owner("@" + "a" * 40)


def test_ok_when_all_owned_and_no_issues():
    audit = audit_codeowners("* @all\n", ["a", "b/c"])
    assert audit.ok


# --- counts and coverage (C3) ----------------------------------------------

def test_owner_counts_are_sorted_and_deduplicated_paths():
    content = "* @a\n/docs/ @b @a\n"
    audit = audit_codeowners(content, ["docs/x", "docs/x", "src/y", "./src/y"])
    assert audit.owned == ("docs/x", "src/y")
    assert audit.owner_counts == (("@a", 2), ("@b", 1))


def test_coverage_fraction_and_percentage():
    audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c", "d"])
    assert audit.total == 4
    assert audit.coverage == Fraction(1, 2)
    assert audit.coverage_percent == 50.0


def test_coverage_is_full_when_no_paths():
    audit = audit_codeowners("", [])
    assert audit.coverage == Fraction(1)
    assert audit.coverage_percent == 100.0


def test_results_are_deterministic_regardless_of_input_order():
    content = "* @z\n*.py @a\n"
    a = audit_codeowners(content, ["x.py", "y.md", "z.py"])
    b = audit_codeowners(content, ["z.py", "y.md", "x.py", "x.py"])
    assert a == b
