import pytest

from repo_ready.codeowners_audit_d26o7a_169 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_for(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


# --- C1: parsing -----------------------------------------------------------


def test_inline_comment_after_owner_is_not_an_owner():
    rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
    assert rules[0].owners == ("@js-owner",)
    assert rules[0].invalid_owners == ()


def test_inline_comment_without_owners_gives_no_owner():
    rules = parse_codeowners("*.js #only a comment\n")
    assert rules[0].owners == ()
    assert owners_for("*.js #only a comment\n", "a.js") == ()


def test_full_line_comments_and_blank_lines_are_skipped():
    rules = parse_codeowners("# header\n\n   \n# another\n*.md @docs\n")
    assert [(r.line, r.pattern) for r in rules] == [(5, "*.md")]


def test_escaped_hash_pattern_is_a_pattern_not_a_comment():
    rules = parse_codeowners("\\#hash @owner\n")
    assert rules[0].pattern == "\\#hash"
    assert pattern_matches("\\#hash", "#hash")


def test_parse_keeps_file_order_and_line_numbers():
    rules = parse_codeowners("a @x\n\n# c\nb @y\n")
    assert [(r.line, r.pattern, r.owners) for r in rules] == [
        (1, "a", ("@x",)),
        (4, "b", ("@y",)),
    ]


def test_directory_prefix_covers_descendants():
    assert pattern_matches("docs/", "docs/guide/intro.md")
    assert pattern_matches("docs", "docs/guide/intro.md")
    assert not pattern_matches("docs/", "docs")  # a directory pattern never matches the bare name
    assert not pattern_matches("docs/", "mydocs/a.md")


def test_star_does_not_cross_slash_but_question_mark_does_not_either():
    assert pattern_matches("*.py", "pkg/mod.py")  # unanchored: any depth
    assert not pattern_matches("src/*.py", "src/pkg/mod.py")
    assert pattern_matches("src/*.py", "src/mod.py")
    assert pattern_matches("file?.txt", "dir/file1.txt")
    assert not pattern_matches("file?.txt", "dir/file12.txt")


def test_double_star_spans_directories():
    assert pattern_matches("a/**/b.txt", "a/b.txt")
    assert pattern_matches("a/**/b.txt", "a/x/y/b.txt")
    assert pattern_matches("**/logs", "x/y/logs/run.log")
    assert pattern_matches("apps/**", "apps/web/index.ts")
    assert not pattern_matches("apps/**", "apps")


def test_character_class_glob():
    assert pattern_matches("file[0-9].txt", "file7.txt")
    assert not pattern_matches("file[0-9].txt", "fileA.txt")


# --- C4: precedence, anchoring, dead rules, unowned files ------------------


def test_last_match_wins_precedence():
    content = "* @everyone\n*.py @py\nsrc/core.py @core\n"
    assert owners_for(content, "README.md") == ("@everyone",)
    assert owners_for(content, "tools/x.py") == ("@py",)
    assert owners_for(content, "src/core.py") == ("@core",)


def test_precedence_depends_on_file_order():
    assert owners_for("*.py @a\n*.py @b\n", "x.py") == ("@b",)
    assert owners_for("*.py @b\n*.py @a\n", "x.py") == ("@a",)


def test_later_rule_without_owners_unowns_path():
    content = "* @team\nsecrets/ \n"
    assert owners_for(content, "secrets/key.pem") == ()
    assert owners_for(content, "src/a.py") == ("@team",)


def test_anchored_pattern_matches_only_at_root():
    assert pattern_matches("/build", "build/out.txt")
    assert not pattern_matches("/build", "pkg/build/out.txt")
    assert pattern_matches("/build/", "build/out.txt")
    assert not pattern_matches("/build/", "pkg/build/out.txt")


def test_unanchored_pattern_matches_at_any_depth():
    assert pattern_matches("build", "build/out.txt")
    assert pattern_matches("build", "pkg/build/out.txt")
    assert pattern_matches("build/", "pkg/build/out.txt")


def test_pattern_with_inner_slash_is_anchored():
    assert pattern_matches("docs/api", "docs/api/v1.md")
    assert not pattern_matches("docs/api", "other/docs/api/v1.md")


def test_final_star_segment_matches_direct_children_only():
    assert pattern_matches("docs/*", "docs/a.md")
    assert not pattern_matches("docs/*", "docs/sub/a.md")


def test_dead_rule_fully_overridden_is_reported_as_shadowed():
    content = "*.py @early\n*.py @late\n"
    audit = audit_codeowners(content, ["a.py", "pkg/b.py"])
    shadowed = [i for i in audit.issues if i.kind == "shadowed"]
    assert [(i.line, i.kind) for i in shadowed] == [(1, "shadowed")]
    assert "line(s) 2" in shadowed[0].message


def test_partially_overridden_rule_is_not_dead():
    content = "*.py @early\nsrc/x.py @late\n"
    audit = audit_codeowners(content, ["a.py", "src/x.py"])
    assert not [i for i in audit.issues if i.kind == "shadowed"]


def test_rule_matching_no_tracked_file_is_not_reported():
    audit = audit_codeowners("*.rs @rust\n", ["a.py"])
    assert audit.issues == ()


def test_unowned_files_are_listed():
    content = "src/ @core\n"
    audit = audit_codeowners(content, ["src/a.py", "README.md", "docs/x.md"])
    assert audit.unowned == ("README.md", "docs/x.md")
    assert audit.owners["src/a.py"] == ("@core",)
    assert audit.ok is False


def test_no_matching_rule_leaves_file_unowned():
    assert owners_for("/only @x\n", "other.txt") == ()


# --- C2: resolution, invalid handles ---------------------------------------


@pytest.mark.parametrize(
    "token",
    ["@octocat", "@my-team", "@org/frontend", "dev@example.com", "@org/team.name"],
)
def test_valid_owner_handles(token):
    assert is_valid_owner(token)


@pytest.mark.parametrize(
    "token",
    ["octocat", "@-bad", "@bad-", "@a--b", "@org/", "@" + "a" * 40, "not an email@", "@"],
)
def test_invalid_owner_handles(token):
    assert not is_valid_owner(token)


def test_invalid_owner_reported_with_line():
    audit = audit_codeowners("*.py octocat\n", ["a.py"])
    assert [(i.line, i.kind) for i in audit.issues] == [(1, "invalid-owner")]
    assert "octocat" in audit.issues[0].message


def test_rule_with_invalid_owner_is_ignored_when_resolving():
    content = "* @team\n*.py @bad-handle-\n"
    assert owners_for(content, "a.py") == ("@team",)
    audit = audit_codeowners(content, ["a.py"])
    assert audit.owners["a.py"] == ("@team",)


def test_invalid_owner_rule_does_not_count_as_shadowing_or_owned():
    audit = audit_codeowners("* @team\n*.py octocat\n", ["a.py"])
    assert [i.kind for i in audit.issues] == ["invalid-owner"]


def test_mixed_valid_and_invalid_owners_on_one_rule_is_invalid():
    audit = audit_codeowners("* @team octocat\n", ["a.py"])
    assert [i.kind for i in audit.issues] == ["invalid-owner"]
    assert audit.unowned == ("a.py",)


def test_normalize_path_strips_dot_slash_and_backslashes():
    assert normalize_path("./src\\a.py") == "src/a.py"
    assert normalize_path("/root.txt") == "root.txt"


def test_duplicate_and_unnormalized_paths_are_deduplicated():
    audit = audit_codeowners("* @team\n", ["./a.py", "a.py", "/a.py"])
    assert audit.total == 1


# --- C3: deterministic counts and coverage ---------------------------------


def test_owner_counts_are_sorted_and_deterministic():
    content = "* @zeta\n*.py @alpha\n"
    audit = audit_codeowners(content, ["b.md", "a.py", "c.py"])
    assert list(audit.owner_counts) == ["@alpha", "@zeta"]
    assert audit.owner_counts == {"@alpha": 2, "@zeta": 1}


def test_multi_owner_file_counts_for_each_owner():
    audit = audit_codeowners("*.py @a @b\n", ["x.py"])
    assert audit.owner_counts == {"@a": 1, "@b": 1}


def test_coverage_percentage():
    audit = audit_codeowners("src/ @core\n", ["src/a.py", "src/b.py", "README.md", "x.md"])
    assert audit.owned_count == 2
    assert audit.total == 4
    assert audit.coverage_percent == 50.0


def test_coverage_is_rounded_to_two_decimals():
    audit = audit_codeowners("a @x\n", ["a", "b", "c"])
    assert audit.coverage_percent == 33.33


def test_coverage_of_empty_file_list_is_full():
    audit = audit_codeowners("* @x\n", [])
    assert audit.total == 0
    assert audit.coverage_percent == 100.0
    assert audit.ok


def test_audit_is_order_independent_of_input_paths():
    content = "* @d\nsrc/ @s\n"
    a = audit_codeowners(content, ["src/z.py", "a.md"])
    b = audit_codeowners(content, ["a.md", "src/z.py"])
    assert a == b
    assert a.owners == {"a.md": ("@d",), "src/z.py": ("@s",)}
