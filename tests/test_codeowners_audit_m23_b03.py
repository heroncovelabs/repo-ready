from repo_ready.codeowners_audit_m23_b03 import (
    audit_owner_coverage,
    coverage_percent,
    is_valid_owner,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)
from repo_ready.codeowners import audit_codeowners

FILES = [
    "src/app.py",
    "src/util/helpers.py",
    "docs/guide.md",
    "docs/api/index.md",
    "README.md",
    "setup.cfg",
]


def test_parse_skips_comments_and_blank_lines_and_keeps_line_numbers():
    rules = parse_codeowners("# header\n\n*.py @a\n  # indented comment\ndocs/ @b # trailing\n")
    assert [(r.line, r.pattern, r.owners) for r in rules] == [
        (3, "*.py", ("@a",)),
        (5, "docs/", ("@b",)),
    ]


def test_parse_escaped_hash_pattern_and_no_owner_rule():
    rules = parse_codeowners("\\#special @a\nbuild/\n")
    assert rules[0].pattern == "\\#special"
    assert rules[1].owners == ()


def test_last_match_wins_precedence():
    content = "* @all\n*.py @py\nsrc/app.py @app\n"
    assert resolve_owners(parse_codeowners(content), "src/app.py") == ("@app",)
    assert resolve_owners(parse_codeowners(content), "src/util/helpers.py") == ("@py",)
    assert resolve_owners(parse_codeowners(content), "README.md") == ("@all",)


def test_rule_without_owners_makes_path_unowned():
    content = "* @all\ndocs/\n"
    assert resolve_owners(parse_codeowners(content), "docs/guide.md") == ()


def test_unanchored_pattern_matches_at_any_depth():
    rules = parse_codeowners("*.md @docs\n")
    assert resolve_owners(rules, "README.md") == ("@docs",)
    assert resolve_owners(rules, "docs/api/index.md") == ("@docs",)


def test_anchored_pattern_matches_only_at_root():
    rules = parse_codeowners("/README.md @root\n")
    assert resolve_owners(rules, "README.md") == ("@root",)
    assert resolve_owners(rules, "docs/README.md") == ()


def test_pattern_with_inner_slash_is_anchored():
    rules = parse_codeowners("docs/api @api\n")
    assert resolve_owners(rules, "docs/api/index.md") == ("@api",)
    assert resolve_owners(rules, "x/docs/api/index.md") == ()


def test_directory_prefix_owns_everything_beneath():
    rules = parse_codeowners("src/ @src\n")
    assert resolve_owners(rules, "src/util/helpers.py") == ("@src",)
    assert resolve_owners(rules, "srcfile.py") == ()


def test_single_star_directory_only_direct_children():
    rules = parse_codeowners("docs/* @docs\n")
    assert resolve_owners(rules, "docs/guide.md") == ("@docs",)
    assert resolve_owners(rules, "docs/api/index.md") == ()


def test_double_star_and_question_mark_globs():
    rules = parse_codeowners("**/api/** @api\nsrc/?pp.py @q\n")
    assert resolve_owners(rules, "docs/api/index.md") == ("@api",)
    assert resolve_owners(rules, "src/app.py") == ("@q",)
    assert resolve_owners(rules, "src/util/app.py") == ()


def test_owner_file_counts_are_per_owner_and_sorted():
    content = "* @all\n*.py @py\ndocs/ @docs @all\n"
    counts = owner_file_counts(content, FILES)
    assert counts == {"@all": 4, "@docs": 2, "@py": 2}
    assert list(counts) == sorted(counts)


def test_owner_file_counts_empty_inputs():
    assert owner_file_counts("", []) == {}
    assert owner_file_counts("", FILES) == {}


def test_dead_rule_is_reported_as_shadowed():
    content = "*.md @docs\n* @all\n"
    report = audit_owner_coverage(content, ["README.md", "docs/guide.md"])
    shadowed = [i for i in report.issues if i.kind == "shadowed"]
    assert [i.line for i in shadowed] == [1]
    assert "overridden by line(s) 2" in shadowed[0].message


def test_rule_matching_nothing_is_not_reported_as_shadowed():
    report = audit_owner_coverage("*.rs @rust\n", ["README.md"])
    assert report.issues == ()


def test_invalid_owner_is_reported_and_rule_ignored():
    content = "* @all\n*.py not-an-owner\n"
    report = audit_owner_coverage(content, ["src/app.py"])
    assert [(i.line, i.kind) for i in report.issues] == [(2, "invalid-owner")]
    assert report.owner_counts == {"@all": 1}


def test_invalid_owner_helper_validation():
    assert is_valid_owner("@octo")
    assert is_valid_owner("@org/team")
    assert is_valid_owner("dev@example.com")
    assert not is_valid_owner("octo")
    assert not is_valid_owner("@-bad")
    assert not is_valid_owner("@" + "a" * 40)


def test_unowned_files_are_listed_and_lower_coverage():
    content = "docs/ @docs\n"
    report = audit_owner_coverage(content, FILES)
    assert report.unowned == (
        "README.md",
        "setup.cfg",
        "src/app.py",
        "src/util/helpers.py",
    )
    assert report.owner_counts == {"@docs": 2}
    assert report.coverage_percent == 33.33


def test_coverage_percent_full_and_empty():
    assert audit_owner_coverage("* @all\n", FILES).coverage_percent == 100.0
    assert audit_owner_coverage("", []).coverage_percent == 100.0
    assert coverage_percent(audit_codeowners("", ["a"])) == 0.0


def test_paths_are_deduplicated_and_normalised():
    report = audit_owner_coverage("* @all\n", ["./src/app.py", "src/app.py"])
    assert report.audit.total == 1
    assert report.owner_counts == {"@all": 1}


def test_report_is_deterministic_regardless_of_input_order():
    content = "* @all\n*.py @py\n"
    a = audit_owner_coverage(content, FILES)
    b = audit_owner_coverage(content, list(reversed(FILES)))
    assert a == b
