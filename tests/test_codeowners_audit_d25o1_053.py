import unittest

from repo_ready.codeowners_audit_d25o1_053 import (
    CodeownersRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseAndMatch(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# top\n\n*.py @py # trailing\n")
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py",)),))

    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "a.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/a.js"), ("@web",))
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/a.js"), ("@default",))

    def test_anchored_and_unanchored_patterns(self) -> None:
        self.assertEqual(owners_of("/build/ @a\n", "build/x"), ("@a",))
        self.assertEqual(owners_of("/build/ @a\n", "src/build/x"), ())
        self.assertEqual(owners_of("build/ @a\n", "src/build/x"), ("@a",))
        self.assertEqual(owners_of("*.md @a\n", "deep/er/x.md"), ("@a",))
        self.assertEqual(owners_of("docs/api @a\n", "src/docs/api/x"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @a\n", "docs/x.md"), ("@a",))
        self.assertEqual(owners_of("docs/* @a\n", "docs/sub/x.md"), ())
        self.assertEqual(owners_of("docs/** @a\n", "docs/sub/x.md"), ("@a",))
        self.assertEqual(owners_of("**/logs @a\n", "a/b/logs/x"), ("@a",))
        self.assertEqual(owners_of("file?.c @a\n", "file1.c"), ("@a",))


class TestAuditCoverage(unittest.TestCase):
    def test_counts_unowned_and_percentage(self) -> None:
        content = "*.py @py @org/core\n/docs/ @docs\n"
        files = ["z.txt", "b.py", "docs/a.md", "a.py", "a.py", "LICENSE"]
        report = audit_coverage(content, files)
        self.assertEqual(
            report.file_owners,
            (
                ("LICENSE", ()),
                ("a.py", ("@py", "@org/core")),
                ("b.py", ("@py", "@org/core")),
                ("docs/a.md", ("@docs",)),
                ("z.txt", ()),
            ),
        )
        self.assertEqual(
            report.owner_counts, (("@docs", 1), ("@org/core", 2), ("@py", 2))
        )
        self.assertEqual(report.unowned, ("LICENSE", "z.txt"))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report, audit_coverage(content, reversed(files)))

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("a @x\nb @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_repeated_owner_counts_once_per_file(self) -> None:
        report = audit_coverage("* @x @x\n", ["a"])
        self.assertEqual(report.owner_counts, (("@x", 1),))

    def test_dead_rules(self) -> None:
        content = "/src/a.py @old\n/unused/ @x\n*.py @new\n"
        report = audit_coverage(content, ["src/a.py"])
        self.assertEqual(
            report.dead_rules, (CodeownersRule(1, "/src/a.py", ("@old",)),)
        )

    def test_partly_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @a\n/src/ @b\n", ["x.py", "src/y.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owners_are_reported_and_line_skipped(self) -> None:
        report = audit_coverage("* @ok\n*.py nobody @-bad @fine\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "nobody"), InvalidOwner(2, "@-bad")),
        )
        self.assertEqual(report.file_owners, (("a.py", ("@ok",)),))
        self.assertEqual(report.dead_rules, ())

    def test_ownerless_rule_leaves_file_unowned(self) -> None:
        report = audit_coverage("* @a\n/vendor/\n", ["vendor/x"])
        self.assertEqual(report.unowned, ("vendor/x",))
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.coverage_percent, 0.0)

    def test_no_files(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.file_owners, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")

    def test_bad_paths_are_rejected(self) -> None:
        for path in ("/etc/passwd", "../x", "", "."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_coverage("* @a\n", [path])


if __name__ == "__main__":
    unittest.main()
