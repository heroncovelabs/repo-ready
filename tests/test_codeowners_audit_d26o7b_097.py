from repo_ready.codeowners_audit_d26o7b_097 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


# --- C1: parsing -----------------------------------------------------------


def test_full_line_comments_and_blank_lines_are_skipped() -> None:
    rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
    assert rules == (CodeownersRule(4, "*.py", ("@py-team",)),)


def test_inline_comment_after_owner_is_not_an_owner() -> None:
    rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
    assert rules == (CodeownersRule(1, "*.js", ("@js-owner",)),)
    assert rules[0].invalid_owners == ()


def test_inline_comment_without_owners_leaves_rule_ownerless() -> None:
    rules = parse_codeowners("*.js #no owner here\n")
    assert rules == (CodeownersRule(1, "*.js", ()),)
    assert rules[0].invalid_owners == ()
    assert owners_of("*.js #no owner here\n", "app.js") == ()


def test_inline_comment_text_is_not_reported_as_invalid_owner() -> None:
    audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
    assert not [issue for issue in audit.issues if issue.kind == "invalid-owner"]
    assert audit.file_owners == {"a.js": ("@js-owner",)}


def test_escaped_hash_pattern_is_a_literal_pattern() -> None:
    assert owners_of("\\#notes @me\n", "a/#notes") == ("@me",)


def test_owner_kinds_are_recognised() -> None:
    assert is_valid_owner("@octocat")
    assert is_valid_owner("@github/docs-team")
    assert is_valid_owner("dev@example.com")
    assert not is_valid_owner("octocat")
    assert not is_valid_owner("@bad_name")
    assert not is_valid_owner("@-leading")


# --- C1: directory prefixes, globs, precedence ----------------------------


def test_directory_prefix_owns_everything_beneath() -> None:
    assert owners_of("/docs/ @docs\n", "docs/guide/intro.md") == ("@docs",)
    assert owners_of("/docs/ @docs\n", "src/docs/x.md") == ()


def test_glob_wildcards_do_not_cross_slashes() -> None:
    content = "*.md @writers\n"
    assert owners_of(content, "README.md") == ("@writers",)
    assert owners_of(content, "docs/guide.md") == ("@writers",)
    assert owners_of("/docs/*.md @writers\n", "docs/a/b.md") == ()


def test_double_star_spans_directories() -> None:
    content = "/logs/**/debug.txt @ops\n"
    assert owners_of(content, "logs/a/b/debug.txt") == ("@ops",)
    assert owners_of(content, "logs/debug.txt") == ("@ops",)
    assert owners_of(content, "other/logs/debug.txt") == ()


def test_last_match_wins_precedence() -> None:
    content = "* @default\n*.js @js\n/web/ @web\n"
    assert owners_of(content, "README.md") == ("@default",)
    assert owners_of(content, "app.js") == ("@js",)
    assert owners_of(content, "web/app.js") == ("@web",)


def test_later_rule_wins_even_when_it_is_less_specific() -> None:
    content = "/web/ @web\n* @everyone\n"
    assert owners_of(content, "web/app.js") == ("@everyone",)


def test_last_match_is_order_dependent_not_specificity_dependent() -> None:
    assert owners_of("*.js @a\n/app.js @b\n", "app.js") == ("@b",)
    assert owners_of("/app.js @b\n*.js @a\n", "app.js") == ("@a",)


# --- C4: anchored vs unanchored --------------------------------------------


def test_unanchored_name_matches_at_any_depth() -> None:
    content = "build @ci\n"
    assert owners_of(content, "build") == ("@ci",)
    assert owners_of(content, "tools/build/run.sh") == ("@ci",)
    assert owners_of(content, "tools/rebuild/run.sh") == ()


def test_pattern_with_inner_slash_is_anchored_to_root() -> None:
    content = "docs/api @api\n"
    assert owners_of(content, "docs/api/v1.md") == ("@api",)
    assert owners_of(content, "vendor/docs/api/v1.md") == ()


def test_leading_slash_anchors_a_single_segment() -> None:
    content = "/config @root-team\n"
    assert owners_of(content, "config") == ("@root-team",)
    assert owners_of(content, "src/config") == ()


def test_unanchored_directory_pattern_matches_nested_directories() -> None:
    content = "logs/ @ops\n"
    assert owners_of(content, "app/logs/today.txt") == ("@ops",)
    assert owners_of(content, "logs") == ()  # a bare file named logs is not a directory


def test_star_segment_owns_only_direct_children_of_anchored_directory() -> None:
    content = "/docs/* @docs\n"
    assert owners_of(content, "docs/readme.md") == ("@docs",)
    assert owners_of(content, "docs/build-app/troubleshooting.md") == ()


def test_double_star_suffix_does_not_own_the_directory_itself() -> None:
    content = "/vendor/** @vendor\n"
    assert owners_of(content, "vendor/lib/x.c") == ("@vendor",)
    assert owners_of(content, "vendor") == ()


# --- C2: invalid owners ----------------------------------------------------


def test_invalid_owner_rule_is_reported_and_ignored_for_resolution() -> None:
    content = "* @default\n*.py notanowner\n"
    audit = audit_codeowners(content, ["main.py"])
    assert [(i.line, i.kind) for i in audit.issues] == [(2, "invalid-owner")]
    assert audit.file_owners == {"main.py": ("@default",)}


def test_invalid_owner_is_named_in_the_issue_message() -> None:
    audit = audit_codeowners("*.py @ok bad_handle\n", ["a.py"])
    assert audit.issues[0].kind == "invalid-owner"
    assert "bad_handle" in audit.issues[0].message


# --- C2/C4: dead rules -----------------------------------------------------


def test_fully_shadowed_rule_is_reported_as_dead() -> None:
    content = "*.js @early\n*.js @late\n"
    audit = audit_codeowners(content, ["app.js", "lib/util.js"])
    assert [(i.line, i.kind) for i in audit.dead_rules] == [(1, "shadowed")]
    assert "2" in audit.dead_rules[0].message


def test_partially_shadowed_rule_is_not_dead() -> None:
    content = "* @default\n/web/ @web\n*.js @js\n"
    audit = audit_codeowners(content, ["web/a.js", "web/b.md", "README.md"])
    assert audit.dead_rules == ()


def test_rule_matching_no_tracked_file_is_dead() -> None:
    audit = audit_codeowners("/missing/ @nobody\n", ["src/app.py"])
    assert [(i.line, i.kind) for i in audit.dead_rules] == [(1, "unmatched")]


def test_invalid_rule_is_not_also_reported_as_dead() -> None:
    audit = audit_codeowners("*.py notanowner\n", ["a.py"])
    assert [i.kind for i in audit.issues] == ["invalid-owner"]


# --- C2/C4: unowned files --------------------------------------------------


def test_files_without_any_matching_rule_are_unowned() -> None:
    audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
    assert audit.owned_files == ("src/a.py",)
    assert audit.unowned_files == ("README.md",)


def test_ownerless_winning_rule_leaves_file_unowned() -> None:
    audit = audit_codeowners("* @default\n/vendor/ #no owners\n", ["vendor/x.c", "a.py"])
    assert audit.unowned_files == ("vendor/x.c",)
    assert audit.file_owners["a.py"] == ("@default",)


def test_all_files_unowned_gives_zero_coverage() -> None:
    audit = audit_codeowners("", ["a.py", "b.py"])
    assert audit.unowned_files == ("a.py", "b.py")
    assert audit.coverage_percent == 0.0
    assert not audit.ok


# --- C3: deterministic counts and coverage ---------------------------------


def test_owner_counts_are_sorted_and_count_each_owner_per_file() -> None:
    content = "* @zed @amy\n*.md @amy\n"
    audit = audit_codeowners(content, ["b.py", "a.md", "c.py"])
    assert audit.owner_counts == (("@amy", 3), ("@zed", 2))


def test_counts_do_not_depend_on_input_order() -> None:
    content = "* @a\n*.md @b\n"
    first = audit_codeowners(content, ["x.md", "y.py", "z.txt"])
    second = audit_codeowners(content, ["z.txt", "y.py", "x.md", "y.py"])
    assert first.owner_counts == second.owner_counts == (("@a", 2), ("@b", 1))
    assert first.file_owners == second.file_owners


def test_coverage_percentage_is_owned_over_total() -> None:
    audit = audit_codeowners("/src/ @src\n", ["src/a.py", "src/b.py", "README.md", "LICENSE"])
    assert audit.total == 4
    assert audit.coverage_percent == 50.0


def test_coverage_is_rounded_to_two_decimals() -> None:
    audit = audit_codeowners("/a/ @a\n", ["a/1", "b/1", "c/1"])
    assert audit.coverage_percent == 33.33


def test_paths_are_deduplicated_and_normalised() -> None:
    audit = audit_codeowners("/src/ @src\n", ["./src/a.py", "src/a.py", "/src/a.py"])
    assert audit.total == 1
    assert audit.owned_files == ("src/a.py",)


def test_empty_repository_is_fully_covered() -> None:
    audit = audit_codeowners("* @a\n", [])
    assert audit.coverage_percent == 100.0
    assert audit.owner_counts == ()
    assert audit.unowned_files == ()
