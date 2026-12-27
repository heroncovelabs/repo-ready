import pytest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d27o9a_169 import (
    build_report,
    coverage_percent,
    owner_file_counts,
)


def test_comments_and_blank_lines_are_skipped_and_line_numbers_kept():
    rules = parse_codeowners("# header\n\n*.py @a # trailing\n  # indented comment\n")
    assert [(r.line, r.pattern, r.owners) for r in rules] == [(3, "*.py", ("@a",))]


def test_last_match_wins_precedence():
    content = "* @a\n/docs/ @b\n/docs/x.md @c\n"
    report = build_report(content, ["a.py", "docs/y.md", "docs/x.md"])
    assert report.audit.owned == ("a.py", "docs/x.md", "docs/y.md")
    assert report.owner_counts == {"@a": 1, "@b": 1, "@c": 1}


def test_anchored_pattern_only_matches_at_root():
    content = "/src/ @a\n"
    report = build_report(content, ["src/x.py", "lib/src/x.py"])
    assert report.audit.owned == ("src/x.py",)
    assert report.unowned == ("lib/src/x.py",)


def test_unanchored_pattern_matches_at_any_depth():
    content = "src/ @a\n"
    report = build_report(content, ["src/x.py", "lib/src/x.py"])
    assert report.unowned == ()
    assert report.owner_counts == {"@a": 2}


def test_glob_star_does_not_cross_directories():
    content = "docs/* @a\n"
    report = build_report(content, ["docs/a.md", "docs/sub/b.md"])
    assert report.audit.owned == ("docs/a.md",)
    assert report.unowned == ("docs/sub/b.md",)


def test_extension_glob_matches_any_depth():
    report = build_report("*.js @a\n", ["a/b/c.js", "a/b/c.ts"])
    assert report.audit.owned == ("a/b/c.js",)
    assert report.unowned == ("a/b/c.ts",)


def test_shadowed_rule_is_reported_as_dead():
    content = "*.py @a\n*.py @b\n"
    report = build_report(content, ["x.py"])
    assert [(i.line, i.kind) for i in report.dead_rules] == [(1, "shadowed")]
    assert report.owner_counts == {"@b": 1}


def test_fully_overridden_rule_only_is_dead_not_partial():
    content = "* @a\n*.md @b\n"
    report = build_report(content, ["a.py", "README.md"])
    assert report.dead_rules == ()


def test_unowned_paths_when_no_rule_matches():
    report = build_report("/docs/ @a\n", ["a.py", "docs/x.md"])
    assert report.unowned == ("a.py",)
    assert report.audit.owned == ("docs/x.md",)
    assert report.coverage_percent == 50.0


def test_rule_without_owners_leaves_paths_unowned():
    report = build_report("* @a\n/docs/\n", ["docs/x.md", "a.py"])
    assert report.unowned == ("docs/x.md",)
    assert report.owner_counts == {"@a": 1}


def test_invalid_owner_is_reported_and_rule_skipped():
    content = "* @a\n*.py not-an-owner\n"
    report = build_report(content, ["x.py"])
    assert [(i.line, i.kind) for i in report.invalid_owners] == [(2, "invalid-owner")]
    assert report.owner_counts == {"@a": 1}


def test_invalid_owner_alone_leaves_path_unowned():
    report = build_report("*.py bad_owner\n", ["x.py"])
    assert report.unowned == ("x.py",)
    assert report.coverage_percent == 0.0


def test_owner_counts_are_sorted_and_deterministic():
    content = "* @zed @amy\n"
    first = owner_file_counts(content, ["b.py", "a.py"])
    second = owner_file_counts(content, ["a.py", "b.py", "a.py"])
    assert first == second == {"@amy": 2, "@zed": 2}
    assert list(first) == ["@amy", "@zed"]


def test_coverage_percentage_rounds_to_two_decimals():
    content = "*.py @a\n"
    assert coverage_percent(content, ["a.py", "b.md", "c.md"]) == 33.33


def test_empty_tracked_paths_is_fully_covered():
    assert coverage_percent("* @a\n", []) == 100.0
    assert owner_file_counts("* @a\n", []) == {}


def test_empty_codeowners_leaves_everything_unowned():
    report = build_report("", ["a.py"])
    assert report.unowned == ("a.py",)
    assert report.coverage_percent == 0.0


def test_absolute_path_is_rejected():
    with pytest.raises(ValueError):
        build_report("* @a\n", ["/etc/passwd"])
