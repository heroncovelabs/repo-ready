import unittest

from repo_ready.codeowners_audit_d24a6_127 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes", ("@me",)),
                OwnerRule(5, "/empty", ()),
            ),
        )
        self.assertTrue(rules[1].matches("#notes"))

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "dev@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        text = "*.js @web\nbuild @ops\n"
        self.assertEqual(owners_of(text, "app.js"), ("@web",))
        self.assertEqual(owners_of(text, "src/deep/app.js"), ("@web",))
        self.assertEqual(owners_of(text, "pkg/build/out.txt"), ("@ops",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        text = "/build @ops\nsrc/api @api\n"
        self.assertEqual(owners_of(text, "build/out.txt"), ("@ops",))
        self.assertEqual(owners_of(text, "pkg/build/out.txt"), ())
        self.assertEqual(owners_of(text, "src/api/v1.py"), ("@api",))
        self.assertEqual(owners_of(text, "lib/src/api/v1.py"), ())

    def test_directory_prefix_requires_contents(self) -> None:
        text = "docs/ @docs\n"
        self.assertEqual(owners_of(text, "docs/guide/intro.md"), ("@docs",))
        self.assertEqual(owners_of(text, "docs"), ())

    def test_glob_wildcards(self) -> None:
        text = "docs/* @top\n/src/**/test_?.py @qa\nlogs/** @ops\n"
        self.assertEqual(owners_of(text, "docs/a.md"), ("@top",))
        self.assertEqual(owners_of(text, "docs/sub/a.md"), ())
        self.assertEqual(owners_of(text, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(text, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(text, "src/test_ab.py"), ())
        self.assertEqual(owners_of(text, "logs/a/b.log"), ("@ops",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @default\n*.py @py\nsrc/legacy/ @legacy\n"
        self.assertEqual(owners_of(text, "README.md"), ("@default",))
        self.assertEqual(owners_of(text, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        text = "src/legacy/ @legacy\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@default",))

    def test_empty_owner_rule_unowns_path(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @default\n*.py @py not-a-handle\n", "a.py"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_full_report(self) -> None:
        text = (
            "*.md @docs\n"
            "*.py @py\n"
            "/src/ @core @py\n"
            "/ghost/ @nobody\n"
            "/tools/ bad-handle\n"
        )
        files = ["src/b.py", "./src/a.py", "README.md", "setup.py", "Makefile", "tools/x.sh", "src/a.py"]
        audit = audit_ownership(text, files)

        self.assertEqual(
            audit.owners_by_file,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "setup.py": ("@py",),
                "src/a.py": ("@core", "@py"),
                "src/b.py": ("@core", "@py"),
                "tools/x.sh": (),
            },
        )
        self.assertEqual(audit.unowned, ("Makefile", "tools/x.sh"))
        self.assertEqual(audit.owner_counts, {"@core": 2, "@docs": 1, "@py": 3})
        self.assertEqual(audit.coverage_percent, 66.67)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(5, "bad-handle"),))
        self.assertEqual(audit.dead_rules, (DeadRule(OwnerRule(4, "/ghost/", ("@nobody",)), ()),))

    def test_shadowed_dead_rule_reports_overriding_lines(self) -> None:
        text = "/src/*.py @old\n/src/ @core\n*.py @py\n"
        audit = audit_ownership(text, ["src/a.py", "src/b.py", "src/c.txt"])
        self.assertEqual(audit.dead_rules, (DeadRule(parse_codeowners(text)[0], (3,)),))

    def test_deterministic_regardless_of_input_order(self) -> None:
        text = "* @a\n*.py @b\n"
        files = ["z.py", "a.txt", "m/n.py"]
        first = audit_ownership(text, files)
        second = audit_ownership(parse_codeowners(text), reversed(files))
        self.assertEqual(first, second)
        self.assertEqual(list(first.owners_by_file), ["a.txt", "m/n.py", "z.py"])
        self.assertEqual(list(first.owner_counts), ["@a", "@b"])

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_ownership("* @a\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())
        self.assertEqual(audit.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
