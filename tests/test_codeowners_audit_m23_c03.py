import unittest

from repo_ready.codeowners_audit_m23_c03 import (
    CodeownersRule,
    audit_coverage,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsingAndMatching(unittest.TestCase):
    def test_comments_are_ignored(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py # trailing\n")
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py",)),))

    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "a.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/a.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))

    def test_order_decides_precedence(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n*.py @py\n", "src/a.py"), ("@py",))

    def test_anchored_and_unanchored_patterns(self) -> None:
        self.assertEqual(owners_of("/docs/ @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("/docs/ @d\n", "x/docs/a.md"), ())
        self.assertEqual(owners_of("docs/ @d\n", "x/docs/a.md"), ("@d",))

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/x/a.md"), ())
        self.assertEqual(owners_of("a/**/?.c @c\n", "a/x/y/z.c"), ("@c",))


class TestAuditCoverage(unittest.TestCase):
    def test_effective_owners_counts_and_percentage(self) -> None:
        report = audit_coverage(
            "*.py @py @org/core\n/vendor/\n",
            ["vendor/c.py", "b.py", "README.md", "a.py", "./a.py"],
        )
        self.assertEqual(
            report.effective_owners,
            (
                ("README.md", ()),
                ("a.py", ("@py", "@org/core")),
                ("b.py", ("@py", "@org/core")),
                ("vendor/c.py", ()),
            ),
        )
        self.assertEqual(report.unowned, ("README.md", "vendor/c.py"))
        self.assertEqual(report.owner_counts, (("@org/core", 2), ("@py", 2)))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.invalid_owners, ())

    def test_input_order_does_not_change_report(self) -> None:
        content = "* @b @a\n"
        self.assertEqual(
            audit_coverage(content, ["y", "x"]), audit_coverage(content, ["x", "y"])
        )

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("/src/ @s\n", ["src/a", "src/b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_repeated_owner_counts_file_once(self) -> None:
        report = audit_coverage("* @a @a\n", ["f"])
        self.assertEqual(report.owner_counts, (("@a", 1),))

    def test_dead_rules(self) -> None:
        report = audit_coverage("*.py @py\n* @all\n", ["a.py"])
        self.assertEqual(
            [(issue.line, issue.kind) for issue in report.dead_rules],
            [(1, "shadowed")],
        )

    def test_invalid_owners_are_reported_and_grant_nothing(self) -> None:
        report = audit_coverage("* nobody @org/\n", ["a"])
        self.assertEqual(report.invalid_owners, ((1, "nobody"), (1, "@org/")))
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.dead_rules, ())

    def test_no_files(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.effective_owners, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_rejects_invalid_paths(self) -> None:
        for path in ("/etc/passwd", "../x", "", "."):
            with self.assertRaises(ValueError, msg=path):
                audit_coverage("* @a\n", [path])

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")


if __name__ == "__main__":
    unittest.main()
