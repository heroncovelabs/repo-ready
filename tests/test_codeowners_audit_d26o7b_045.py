import unittest

from repo_ready.codeowners_audit_d26o7b_045 import (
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
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n   # indented\n/docs/ @docs a@b.io\n")
        self.assertEqual(
            rules,
            (
                OwnerRule(line=3, pattern="*.py", owners=("@py",)),
                OwnerRule(line=5, pattern="/docs/", owners=("@docs", "a@b.io")),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n")[0].owners, ())


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/x.o"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "src/build/x.o"), ("@b",))

    def test_anchored_pattern_matches_root_only(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/x.o"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "src/build/x.o"), ())
        self.assertEqual(owners_of("src/build @b\n", "lib/src/build/x.o"), ())

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("docs/ @d\n", "docs/a/b/c.md"), ("@d",))
        self.assertEqual(owners_of("docs/ @d\n", "docs"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "web/app/main.js"), ("@js",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("src/**/test_?.py @t\n", "src/a/b/test_x.py"), ("@t",))
        self.assertEqual(owners_of("src/**/test_?.py @t\n", "src/test_x.py"), ("@t",))
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_matters(self) -> None:
        self.assertEqual(owners_of("*.py @py\n* @all\n", "src/app.py"), ("@all",))

    def test_later_empty_rule_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @bad!name\n", "a.py"), ("@all",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@alice", "@org/team-1", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a--b", "user@host"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "* @all\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/app.py @app\n"
        "/never/ @ghost\n"
        "*.cfg not-a-handle\n"
    )
    FILES = ["src/app.py", "./README.md", "src/lib.py", "/setup.cfg", "src/app.py"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(parse_codeowners("/src/ @core\n"), ["src/a.py", "docs/x.md", "tools/t.sh"])
        self.assertEqual(report.unowned, ("docs/x.md", "tools/t.sh"))
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.owner_counts, {"@core": 1})

    def test_assignments_and_owner_counts(self) -> None:
        report = audit_coverage(parse_codeowners(self.CONTENT), self.FILES)
        self.assertEqual(
            report.assignments,
            {
                "README.md": ("@docs",),
                "setup.cfg": ("@all",),
                "src/app.py": ("@app",),
                "src/lib.py": ("@core",),
            },
        )
        self.assertEqual(list(report.owner_counts.items()), [("@all", 1), ("@app", 1), ("@core", 1), ("@docs", 1)])
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @core\n/never/ @ghost\n"
        report = audit_coverage(parse_codeowners(content), ["src/a.py", "src/b.txt"])
        self.assertEqual(
            [(dead.rule.line, dead.reason) for dead in report.dead_rules],
            [(1, "shadowed"), (3, "unmatched")],
        )

    def test_invalid_owner_handles_reported(self) -> None:
        report = audit_coverage(parse_codeowners(self.CONTENT), self.FILES)
        self.assertEqual([(rule.line, owner) for rule, owner in report.invalid_owners], [(6, "not-a-handle")])

    def test_empty_file_list(self) -> None:
        report = audit_coverage(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())

    def test_deterministic_regardless_of_input_order(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(audit_coverage(rules, self.FILES), audit_coverage(rules, reversed(self.FILES)))


if __name__ == "__main__":
    unittest.main()
