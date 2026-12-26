import unittest

from repo_ready.codeowners_audit_d25o6b_169 import (
    InvalidOwner,
    audit_ownership,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(text), path)
    return rule.valid_owners if rule else ()


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing note\n  \ndocs/ @docs\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (5, "docs/", ("@docs",)),
        ])

    def test_pattern_without_owners(self) -> None:
        (rule,) = parse_codeowners("vendor/\n")
        self.assertEqual(rule.owners, ())


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @everyone\n*.py @py\nsrc/legacy/ @legacy\n"
        self.assertEqual(owners_of(text, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(text, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        text = "src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@py",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        text = "docs @docs\n"
        self.assertEqual(owners_of(text, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(text, "pkg/docs/index.md"), ("@docs",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        text = "/docs @docs\n"
        self.assertEqual(owners_of(text, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(text, "pkg/docs/index.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        text = "app/build @build\n"
        self.assertEqual(owners_of(text, "app/build/out.bin"), ("@build",))
        self.assertEqual(owners_of(text, "lib/app/build/out.bin"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        text = "logs/ @ops\n"
        self.assertEqual(owners_of(text, "var/logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(text, "logs"), ())

    def test_single_star_segment_matches_direct_children(self) -> None:
        text = "docs/* @docs\n"
        self.assertEqual(owners_of(text, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(text, "docs/api/ref.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "web/a/b.js"), ("@js",))
        self.assertEqual(owners_of("file?.txt @q\n", "file1.txt"), ("@q",))
        self.assertEqual(owners_of("file?.txt @q\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x.log"), ("@ops",))
        self.assertEqual(owners_of("src/**/test_* @qa\n", "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of("src/**/test_* @qa\n", "src/x/y/test_a.py"), ("@qa",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("octocat", "@", "@-bad", "@org/", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestAudit(unittest.TestCase):
    FILES = ["README.md", "src/app.py", "src/util.py", "docs/guide.md", "scripts/run.sh"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership(parse_codeowners("*.py @py\ndocs/ @docs\n"), self.FILES)
        self.assertEqual(report.unowned, ("README.md", "scripts/run.sh"))
        self.assertEqual(report.coverage_percent, 60.0)

    def test_rule_without_owners_unowns_paths(self) -> None:
        report = audit_ownership(parse_codeowners("* @all\nscripts/\n"), self.FILES)
        self.assertEqual(report.unowned, ("scripts/run.sh",))
        self.assertEqual(report.owners_by_path["scripts/run.sh"], ())

    def test_per_owner_counts_are_deterministic(self) -> None:
        text = "* @all\n*.py @py @all\ndocs/ @docs\n"
        report = audit_ownership(parse_codeowners(text), reversed(self.FILES))
        self.assertEqual(list(report.owner_file_counts.items()), [
            ("@all", 4),
            ("@py", 2),
            ("@docs", 1),
        ])
        self.assertEqual(list(report.owners_by_path), sorted(self.FILES))
        self.assertEqual(report.coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        text = "src/ @src\n*.py @py\ntools/ @tools\n* @all\n"
        report = audit_ownership(parse_codeowners(text), self.FILES)
        summary = [(d.rule.line, d.reason, d.shadowed_by) for d in report.dead_rules]
        self.assertEqual(summary, [
            (1, "shadowed", (4,)),
            (2, "shadowed", (4,)),
            (3, "unmatched", ()),
        ])

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        report = audit_ownership(parse_codeowners("*.py @py\nsrc/app.py @app\n"), self.FILES)
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_ownership(parse_codeowners("* @all bogus\ndocs/ docs-team\n"), self.FILES)
        self.assertEqual(report.invalid_owners, (
            InvalidOwner(line=1, owner="bogus"),
            InvalidOwner(line=2, owner="docs-team"),
        ))
        self.assertEqual(report.unowned, ("docs/guide.md",))

    def test_empty_file_list(self) -> None:
        report = audit_ownership(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
