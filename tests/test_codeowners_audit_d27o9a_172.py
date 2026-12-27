from repo_ready.codeowners import parse_codeowners, resolve_owners
from repo_ready.codeowners_audit_d27o9a_172 import audit_ownership


def test_parse_skips_comments_and_blank_lines_and_keeps_line_numbers():
    rules = parse_codeowners("# header\n\n*.py @a # trailing\n  # indented comment\ndocs/ @b\n")
    assert [(r.line, r.pattern, r.owners) for r in rules] == [
        (3, "*.py", ("@a",)),
        (5, "docs/", ("@b",)),
    ]


def test_last_match_wins_precedence():
    content = "* @default\n*.py @python\nsrc/app.py @app\n"
    rules = parse_codeowners(content)
    assert resolve_owners(rules, "src/app.py") == ("@app",)
    assert resolve_owners(rules, "lib/util.py") == ("@python",)
    assert resolve_owners(rules, "README.md") == ("@default",)


def test_anchored_pattern_matches_only_at_root():
    rules = parse_codeowners("/build/ @root\nbuild/ @any\n")
    assert resolve_owners(rules, "build/out.js") == ("@any",)
    # "build/" is unanchored and wins for nested directories too.
    assert resolve_owners(parse_codeowners("/build/ @root\n"), "src/build/out.js") == ()
    assert resolve_owners(parse_codeowners("/build/ @root\n"), "build/out.js") == ("@root",)


def test_unanchored_name_matches_at_any_depth():
    rules = parse_codeowners("docs/ @docs\n")
    assert resolve_owners(rules, "a/docs/x.md") == ("@docs",)


def test_glob_and_single_star_directory_children():
    rules = parse_codeowners("docs/* @d\n")
    assert resolve_owners(rules, "docs/a.md") == ("@d",)
    assert resolve_owners(rules, "docs/sub/b.md") == ()


def test_dead_rule_is_reported_as_shadowed():
    content = "*.py @a\n*.py @b\n"
    audit = audit_ownership(content, ["x.py"]).audit
    assert [(i.line, i.kind) for i in audit.issues] == [(1, "shadowed")]
    assert audit.owned == ("x.py",)


def test_rule_with_no_matches_is_not_reported_as_shadowed():
    audit = audit_ownership("*.rs @r\n", ["x.py"]).audit
    assert audit.issues == ()


def test_invalid_owner_reported_and_rule_ignored():
    content = "*.py notanowner\n*.md @docs\n"
    audit = audit_ownership(content, ["a.py", "README.md"]).audit
    assert [(i.line, i.kind) for i in audit.issues] == [(1, "invalid-owner")]
    assert audit.owned == ("README.md",)
    assert audit.unowned == ("a.py",)


def test_invalid_owner_does_not_shadow_earlier_valid_rule():
    content = "*.py @a\n*.py bad-owner\n"
    audit = audit_ownership(content, ["x.py"]).audit
    kinds = [(i.line, i.kind) for i in audit.issues]
    assert (2, "invalid-owner") in kinds
    assert audit.owned == ("x.py",)


def test_unowned_files_and_empty_pattern_owner():
    content = "*.py @a\n*.md\n"
    report = audit_ownership(content, ["a.py", "README.md", "LICENSE"])
    assert report.audit.owned == ("a.py",)
    assert report.audit.unowned == ("LICENSE", "README.md")
    assert report.coverage_percent == 33.33


def test_per_owner_counts_are_sorted_and_multi_owner_files_count_for_each():
    content = "* @zed\n*.py @bob @alice\n"
    report = audit_ownership(content, ["b.py", "a.txt", "c.py", "dir/d.py"])
    assert list(report.owner_counts) == ["@alice", "@bob", "@zed"]
    assert report.owner_counts == {"@alice": 3, "@bob": 3, "@zed": 1}


def test_counts_are_deterministic_regardless_of_input_order():
    content = "* @x\n"
    first = audit_ownership(content, ["b", "a", "c"])
    second = audit_ownership(content, ["c", "a", "b", "a"])
    assert first.owner_counts == second.owner_counts == {"@x": 3}
    assert first.coverage_percent == second.coverage_percent == 100.0


def test_coverage_percent_full_partial_and_empty():
    assert audit_ownership("* @a\n", ["x", "y"]).coverage_percent == 100.0
    assert audit_ownership("", ["x", "y", "z"]).coverage_percent == 0.0
    assert audit_ownership("* @a\n", []).coverage_percent == 100.0
    assert audit_ownership("", []).owner_counts == {}


def test_duplicate_tracked_paths_counted_once():
    report = audit_ownership("* @a\n", ["x.py", "x.py"])
    assert report.owner_counts == {"@a": 1}
    assert report.audit.total == 1
