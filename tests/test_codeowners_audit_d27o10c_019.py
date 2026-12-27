import unittest

from repo_ready.codeowners_audit_d27o10c_019 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_pattern_matches(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@a--b", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "tool.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/tool.py"), ("@src",))

    def test_precedence_follows_file_order_not_specificity(self) -> None:
        content = "src/app/ @app\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app/main.py"), ("@src",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\nMakefile @make\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/Makefile"), ("@make",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        for content in ("/build/ @build\n", "docs/build/ @build\n"):
            self.assertEqual(owners_of(content, "pkg/build/out.o"), ())
        self.assertEqual(owners_of("/build/ @build\n", "build/out.o"), ("@build",))
        self.assertEqual(owners_of("docs/build/ @b\n", "docs/build/x.md"), ("@b",))

    def test_directory_pattern_requires_contents(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())
        self.assertEqual(owners_of("logs @ops\n", "logs"), ("@ops",))
        self.assertEqual(owners_of("logs @ops\n", "logs/a/b.txt"), ("@ops",))

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(owners_of("**/tests/ @t\n", "a/b/tests/x.py"), ("@t",))
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())
        self.assertEqual(owners_of("src/*.py @s\n", "src/a/b.py"), ())

    def test_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(owners_of("* @all\nvendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.md @docs\n"
        "src/ @core\n"
        "src/legacy/ @legacy\n"
        "*.rs @rust\n"
        "/src/ @core @lead\n"
        "*.sh bad-handle\n"
    )
    FILES = ["src/b.py", "README.md", "src/legacy/old.py", "scripts/run.sh", "LICENSE", "src/b.py"]

    def test_effective_owners_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owners_by_path,
            {
                "LICENSE": (),
                "README.md": ("@docs",),
                "scripts/run.sh": (),
                "src/b.py": ("@core", "@lead"),
                "src/legacy/old.py": ("@core", "@lead"),
            },
        )
        self.assertEqual(report.unowned, ("LICENSE", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[1], "shadowed", (6,)),
                DeadRule(rules[2], "shadowed", (6,)),
                DeadRule(rules[3], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.owner_counts, {"@core": 2, "@docs": 1, "@lead": 2})
        self.assertEqual(list(report.owner_counts), ["@core", "@docs", "@lead"])
        self.assertEqual(report.total, 5)
        self.assertEqual(report.coverage_percent, 60.0)

    def test_report_is_deterministic_regardless_of_input_order(self) -> None:
        forward = audit_coverage(self.CONTENT, self.FILES)
        backward = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(forward, backward)

    def test_no_files_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "unmatched")

    def test_coverage_is_rounded(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @all\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
