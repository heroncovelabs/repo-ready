import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
)


def owners_of(content: str, *files: str) -> dict[str, tuple[str, ...]]:
    return dict(audit_coverage(content, files).file_owners)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(
            owners_of(content, "README.md", "lib/a.js", "web/a.js"),
            {"README.md": ("@default",), "lib/a.js": ("@js",), "web/a.js": ("@web",)},
        )

    def test_reversed_order_changes_winner(self) -> None:
        self.assertEqual(
            owners_of("/web/ @web\n* @default\n", "web/a.js"),
            {"web/a.js": ("@default",)},
        )

    def test_ownerless_rule_clears_ownership(self) -> None:
        report = audit_coverage("* @a\n/vendor/\n", ["vendor/x.c", "y.c"])
        self.assertEqual(report.unowned, ("vendor/x.c",))


class TestPatterns(unittest.TestCase):
    def test_anchored_and_unanchored(self) -> None:
        files = ("build/a", "src/build/b")
        self.assertEqual(
            owners_of("/build/ @a\n", *files),
            {"build/a": ("@a",), "src/build/b": ()},
        )
        self.assertEqual(
            owners_of("build/ @a\n", *files),
            {"build/a": ("@a",), "src/build/b": ("@a",)},
        )

    def test_directory_prefix_and_globs(self) -> None:
        self.assertEqual(
            owners_of(
                "# c\ndocs/* @d  # inline\n**/logs @l\n",
                "docs/a.md",
                "docs/sub/b.md",
                "x/logs/c",
            ),
            {"docs/a.md": ("@d",), "docs/sub/b.md": (), "x/logs/c": ("@l",)},
        )


class TestAudit(unittest.TestCase):
    def test_dead_rules(self) -> None:
        content = "*.py @a\n*.go @b\n* @c\n"
        report = audit_coverage(content, ["m.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3,)),
                DeadRule(2, "*.go", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_alive(self) -> None:
        report = audit_coverage("*.py @a\n/t/ @b\n", ["m.py", "t/n.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owners_are_reported_and_line_skipped(self) -> None:
        report = audit_coverage("* @a\n*.md bad @ok @-x\n", ["r.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "bad"), InvalidOwner(2, "@-x")),
        )
        self.assertEqual(report.file_owners, (("r.md", ("@a",)),))
        self.assertEqual(report.dead_rules, ())

    def test_counts_and_percentage_are_deterministic(self) -> None:
        content = "*.py @z @a @a\n*.md docs@example.com\n"
        files = ["b.py", "a.py", "r.md", "x.bin", "y.bin", "./a.py"]
        report = audit_coverage(content, files)
        self.assertEqual(
            report.owner_file_counts,
            (("@a", 2), ("@z", 2), ("docs@example.com", 1)),
        )
        self.assertEqual(report.unowned, ("x.bin", "y.bin"))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report, audit_coverage(content, reversed(files)))

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("*.py @a\n", ["a.py", "b.py", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_inputs(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        report = audit_coverage("", ["a"])
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.unowned, ("a",))


class TestErrors(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for content, files in ((b"", []), ("", "a.py"), ("", [1])):
            with self.subTest(content=content, files=files):
                with self.assertRaises(TypeError):
                    audit_coverage(content, files)

    def test_bad_paths(self) -> None:
        for path in ("", ".", "/etc/passwd", "../x"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    audit_coverage("", [path])


if __name__ == "__main__":
    unittest.main()
