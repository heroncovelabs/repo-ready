import pytest

from repo_ready.codeowners_audit_d26o7a_045 import (
    audit_files,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def test_parse_skips_comments_and_blank_lines_and_keeps_line_numbers():
    rules = parse_codeowners("# header\n\n*.py @a\n   # indented\n/docs/ @b @org/team\n")
    assert [(r.line, r.pattern, r.owners) for r in rules] == [
        (3, "*.py", ("@a",)),
        (5, "/docs/", ("@b", "@org/team")),
    ]


def test_parse_rule_without_owners_is_allowed():
    rules = parse_codeowners("/vendor/\n")
    assert rules[0].owners == ()


def test_last_match_wins():
    rules = parse_codeowners("* @all\n*.py @py\n/src/a.py @specific\n")
    assert effective_owners(rules, "src/a.py") == ("@specific",)
    assert effective_owners(rules, "src/b.py") == ("@py",)
    assert effective_owners(rules, "README.md") == ("@all",)


def test_empty_owner_rule_unowns_path_overriding_earlier_rule():
    rules = parse_codeowners("* @all\n/vendor/\n")
    assert effective_owners(rules, "vendor/x.js") == ()
    assert effective_owners(rules, "src/x.js") == ("@all",)


def test_unanchored_pattern_matches_at_any_depth():
    rules = parse_codeowners("docs @d\n")
    assert effective_owners(rules, "docs/a.md") == ("@d",)
    assert effective_owners(rules, "pkg/docs/a.md") == ("@d",)
    assert effective_owners(rules, "docs") == ("@d",)


def test_anchored_pattern_only_matches_from_root():
    rules = parse_codeowners("/docs @d\n")
    assert effective_owners(rules, "docs/a.md") == ("@d",)
    assert effective_owners(rules, "pkg/docs/a.md") == ()


def test_unanchored_file_pattern_matches_name_at_any_depth_only_exact():
    rules = parse_codeowners("Makefile @m\n")
    assert effective_owners(rules, "a/b/Makefile") == ("@m",)
    assert effective_owners(rules, "Makefile.bak") == ()


def test_directory_prefix_owns_everything_beneath_but_not_similar_names():
    rules = parse_codeowners("/src/core/ @core\n")
    assert effective_owners(rules, "src/core/x/y.py") == ("@core",)
    assert effective_owners(rules, "src/core2/x.py") == ()
    assert effective_owners(rules, "src/core") == ()


def test_trailing_star_matches_direct_children_only():
    rules = parse_codeowners("docs/* @d\n")
    assert effective_owners(rules, "docs/a.md") == ("@d",)
    assert effective_owners(rules, "docs/deep/a.md") == ()


def test_glob_wildcards_do_not_cross_slash():
    rules = parse_codeowners("*.js @js\nsrc/?.ts @t\n")
    assert effective_owners(rules, "x/a.js") == ("@js",)
    assert effective_owners(rules, "src/a.ts") == ("@t",)
    assert effective_owners(rules, "src/ab.ts") == ()


def test_double_star_spans_directories():
    rules = parse_codeowners("/apps/**/secrets.env @sec\n/lib/** @lib\n")
    assert effective_owners(rules, "apps/a/b/secrets.env") == ("@sec",)
    assert effective_owners(rules, "apps/secrets.env") == ("@sec",)
    assert effective_owners(rules, "lib/x/y") == ("@lib",)


def test_invalid_owner_rule_is_skipped_when_resolving():
    rules = parse_codeowners("* @good\n*.py notanowner\n")
    assert effective_owners(rules, "a.py") == ("@good",)


@pytest.mark.parametrize(
    "owner,valid",
    [
        ("@user", True),
        ("@org/team", True),
        ("dev@example.com", True),
        ("user", False),
        ("@-bad", False),
        ("@org/", False),
        ("@", False),
        ("a@b", False),
    ],
)
def test_is_valid_owner(owner, valid):
    assert is_valid_owner(owner) is valid


def test_audit_reports_invalid_owner_issue():
    report = audit_files("*.py nobody\n", ["a.py"])
    assert [(i.line, i.kind) for i in report.issues] == [(1, "invalid-owner")]
    assert report.unowned == ("a.py",)


def test_audit_reports_dead_rule_matching_no_files():
    report = audit_files("/gone/ @x\n*.py @p\n", ["a.py"])
    assert [(i.line, i.kind) for i in report.issues] == [(1, "dead")]


def test_audit_reports_shadowed_rule_when_later_rule_overrides_all_its_files():
    report = audit_files("*.py @old\n*.py @new\n", ["a.py", "pkg/b.py"])
    assert [(i.line, i.kind) for i in report.issues] == [(1, "shadowed")]
    assert report.owner_counts == {"@new": 2}


def test_rule_partly_overridden_is_not_shadowed():
    report = audit_files("* @all\n/src/a.py @a\n", ["src/a.py", "b.md"])
    assert report.issues == ()


def test_audit_counts_unowned_and_coverage_deterministically():
    files = ["src/a.py", "src/b.py", "docs/x.md", "README.md", "src/a.py"]
    text = "/src/ @team/core dev@example.com\n/docs/ @docs\n"
    report = audit_files(text, files)
    assert report.unowned == ("README.md",)
    assert report.owned == ("docs/x.md", "src/a.py", "src/b.py")
    assert report.owner_counts == {"@docs": 1, "@team/core": 2, "dev@example.com": 2}
    assert list(report.owner_counts) == sorted(report.owner_counts)
    assert report.coverage_percent == 75.0


def test_audit_empty_file_list_is_full_coverage():
    report = audit_files("* @all\n", [])
    assert report.coverage_percent == 100.0
    assert report.owned == () and report.unowned == ()
    assert report.owner_counts == {}


def test_audit_leading_slash_and_duplicates_are_normalised():
    report = audit_files("* @all\n", ["/a.py", "a.py", ""])
    assert report.owned == ("a.py",)
    assert report.coverage_percent == 100.0


def test_empty_pattern_raises_value_error():
    with pytest.raises(ValueError):
        parse_codeowners("/ @x\n")
