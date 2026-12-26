import unittest

from repo_ready.codeowners_audit_d26o7c_072 import (
    InvalidOwner,
    audit_coverage,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n  \n\\#notes @docs\n")
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.py", ("@py",)), (5, "#notes", ("@docs",))],
        )

    def test_anchoring(self) -> None:
        rules = parse_codeowners("*.md @a\nbuild/ @a\n/build @a\ndocs/api @a\n")
        anchored = {rule.pattern: rule.anchored for rule in rules}
        self.assertEqual(
            anchored, {"*.md": False, "build/": False, "/build": True, "docs/api": True}
        )


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @ci\n", "src/build/out.o"), ("@ci",))
        self.assertEqual(owners_of("*.js @web\n", "a/b/c.js"), ("@web",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertEqual(owners_of("/build/ @ci\n", "build/out.o"), ("@ci",))
        self.assertEqual(owners_of("/build/ @ci\n", "src/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "x/docs/api/index.md"), ())

    def test_directory_prefix_and_trailing_slash(self) -> None:
        self.assertEqual(owners_of("/src @s\n", "src/pkg/mod.py"), ("@s",))
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())

    def test_globs(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(owners_of("**/tests/*.py @qa\n", "a/b/tests/t.py"), ("@qa",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("*.py @py\n* @all\n", "src/app.py"), ("@all",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @py bad!handle\n", "a.py"), ("@all",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "* @all\n"
        "*.py @py\n"
        "/docs/ @docs\n"
        "*.rs @rust\n"
        "/docs/*.md @writers @docs\n"
        "/vendor/\n"
        "*.go @go nobody\n"
    )
    PATHS = [
        "README.md",
        "src/app.py",
        "src/util.py",
        "docs/guide.md",
        "docs/index.md",
        "vendor/lib.c",
        "cmd/main.go",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.PATHS)

    def test_effective_owners_for_every_path(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "README.md": ("@all",),
                "cmd/main.go": ("@all",),
                "docs/guide.md": ("@writers", "@docs"),
                "docs/index.md": ("@writers", "@docs"),
                "src/app.py": ("@py",),
                "src/util.py": ("@py",),
                "vendor/lib.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.c",))
        report = audit_coverage("/src/ @s\n", ["src/a.py", "lib/b.py", "c.txt"])
        self.assertEqual(report.unowned, ("c.txt", "lib/b.py"))

    def test_dead_rules(self) -> None:
        dead = [(d.rule.line, d.reason, d.shadowed_by) for d in self.report.dead_rules]
        self.assertEqual(dead, [(3, "shadowed", (5,)), (4, "unmatched", ())])

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "nobody"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@all", 2), ("@docs", 2), ("@py", 2), ("@writers", 2)),
        )
        self.assertEqual(self.report.coverage_percent, 85.71)

    def test_report_is_deterministic(self) -> None:
        shuffled = audit_coverage(self.CONTENT, list(reversed(self.PATHS)))
        self.assertEqual(shuffled, self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
