import pytest

from repo_ready.codeowners_audit_d26o8b_009 import (
    audit_coverage,
    coverage_percent,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)

CODEOWNERS = """\
# comment line
* @global

/docs/ @docs-team
*.py @py-dev
src/*.md @writers
/src/generated/
"""


def test_parse_skips_comments_and_blank_lines_with_line_numbers():
    rules = parse_codeowners("# hi\n\n*.py @dev\n")
    assert [(r.line, r.pattern, r.owners) for r in rules] == [(3, "*.py", ("@dev",))]


def test_last_match_wins_precedence():
    rules = parse_codeowners(CODEOWNERS)
    assert resolve_owners(rules, "setup.py") == ("@py-dev",)
    assert resolve_owners(rules, "README.md") == ("@global",)


def test_anchored_vs_unanchored_patterns():
    rules = parse_codeowners("/docs/ @anchored\nbuild @any\n")
    assert resolve_owners(rules, "docs/a.txt") == ("@anchored",)
    assert resolve_owners(rules, "pkg/docs/a.txt") == ()
    assert resolve_owners(rules, "x/build/y.txt") == ("@any",)
    assert resolve_owners(parse_codeowners("docs/ @any\n"), "pkg/docs/a.txt") == ("@any",)


def test_directory_star_only_matches_direct_children():
    rules = parse_codeowners("src/*.md @writers\n")
    assert resolve_owners(rules, "src/a.md") == ("@writers",)
    assert resolve_owners(rules, "src/deep/a.md") == ()


def test_trailing_slash_directory_owns_everything_beneath():
    rules = parse_codeowners("/src/generated/ @gen\n")
    assert resolve_owners(rules, "src/generated/x/y.c") == ("@gen",)


def test_owner_file_counts_are_sorted_and_deduplicated():
    rules = parse_codeowners(CODEOWNERS)
    paths = ["setup.py", "setup.py", "README.md", "docs/index.md"]
    assert owner_file_counts(rules, paths) == (
        ("@docs-team", 1),
        ("@global", 1),
        ("@py-dev", 1),
    )


def test_coverage_percent_rounding_and_edges():
    assert coverage_percent(1, 3) == 33.33
    assert coverage_percent(0, 0) == 100.0
    assert coverage_percent(2, 2) == 100.0
    with pytest.raises(ValueError):
        coverage_percent(-1, 3)
    with pytest.raises(ValueError):
        coverage_percent(4, 3)


def test_audit_reports_unowned_files_and_coverage():
    content = "*.py @dev\n"
    report = audit_coverage(content, ["a.py", "b.txt", "a.py"])
    assert report.total_files == 2
    assert report.owned_files == ("a.py",)
    assert report.unowned_files == ("b.txt",)
    assert report.owner_counts == (("@dev", 1),)
    assert report.coverage == 50.0


def test_empty_pattern_owners_leave_files_unowned():
    report = audit_coverage("*.py\n", ["a.py"])
    assert report.unowned_files == ("a.py",)
    assert report.coverage == 0.0


def test_audit_empty_file_list_is_full_coverage():
    report = audit_coverage(CODEOWNERS, [])
    assert report.total_files == 0
    assert report.coverage == 100.0
    assert report.owner_counts == ()


def test_dead_rule_is_detected_as_shadowed():
    content = "*.py @first\n*.py @second\n"
    report = audit_coverage(content, ["a.py"])
    assert [(i.line, i.kind) for i in report.dead_rules] == [(1, "shadowed")]
    assert report.dead_rules[0].message.endswith("line(s) 2")


def test_invalid_owner_handle_is_reported():
    content = "*.py @good\n*.md not-an-owner\n"
    report = audit_coverage(content, ["a.md"])
    assert [(i.line, i.kind) for i in report.invalid_owners] == [(2, "invalid-owner")]
    assert report.unowned_files == ("a.md",)


def test_paths_are_normalised_before_counting():
    report = audit_coverage("*.py @dev\n", ["./a.py", "a.py"])
    assert report.total_files == 1
    assert report.owner_counts == (("@dev", 1),)
