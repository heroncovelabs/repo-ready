import unittest

from repo_ready.codeowners import CodeownersRule
from repo_ready.codeowners_audit_m23_a03 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_comments_directory_prefixes_and_globs(self) -> None:
        rules = parse_codeowners(
            "# comment\n\n*.py @py  # trailing\n/docs/ @org/docs\nsrc/**/test_?.py @qa\n"
        )
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
                CodeownersRule(5, "src/**/test_?.py", ("@qa",)),
            ),
        )
        self.assertEqual(owners_of("/docs/ @org/docs\n", "docs/a/b.md"), ("@org/docs",))
        self.assertEqual(owners_of("src/**/test_?.py @qa\n", "src/x/y/test_a.py"), ("@qa",))
        self.assertEqual(owners_of("src/**/test_?.py @qa\n", "src/x/test_ab.py"), ())


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tool.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @ci\n", "pkg/build/out.o"), ("@ci",))
        self.assertEqual(owners_of("*.md @docs\n", "a/b/c.md"), ("@docs",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @ci\n", "build/out.o"), ("@ci",))
        self.assertEqual(owners_of("/build/ @ci\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("docs/*.md @docs\n", "sub/docs/a.md"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.js @web\n"
        "/legacy/ @old\n"
        "* @all\n"
        "/src/ @core @org/platform\n"
        "/src/gen/\n"
        "*.rb bad-handle\n"
    )
    FILES = ["src/main.py", "src/util.py", "src/gen/api.py", "README.md", "./README.md"]

    def setUp(self) -> None:
        self.audit = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_and_unowned(self) -> None:
        self.assertEqual(
            self.audit.owners,
            {
                "README.md": ("@all",),
                "src/gen/api.py": (),
                "src/main.py": ("@core", "@org/platform"),
                "src/util.py": ("@core", "@org/platform"),
            },
        )
        self.assertEqual(self.audit.unowned, ("src/gen/api.py",))

    def test_dead_rules(self) -> None:
        rules = self.audit.rules
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(rules[0], "unmatched"),
                DeadRule(rules[1], "unmatched"),
            ),
        )

    def test_shadowed_rule(self) -> None:
        audit = audit_coverage("*.py @py\n* @all\n/src/ @src\n", ["src/a.py", "b.py"])
        self.assertEqual(audit.dead_rules, (DeadRule(audit.rules[0], "shadowed", (2, 3)),))

    def test_invalid_owner_handles(self) -> None:
        audit = audit_coverage("*.rb bad-handle @ok\n* @-bad x@y.io\n", [])
        self.assertEqual(
            audit.invalid_owners,
            (
                InvalidOwner(1, "*.rb", "bad-handle"),
                InvalidOwner(2, "*", "@-bad"),
            ),
        )
        self.assertEqual(audit.dead_rules, ())

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.audit.owner_counts, {"@all": 1, "@core": 2, "@org/platform": 2})
        self.assertEqual(list(self.audit.owner_counts), ["@all", "@core", "@org/platform"])
        self.assertEqual(self.audit.coverage_percent, 75.0)

    def test_coverage_rounding_and_empty(self) -> None:
        audit = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["a"]).unowned, ("a",))

    def test_deterministic_for_input_order(self) -> None:
        reordered = audit_coverage(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(reordered, self.audit)


if __name__ == "__main__":
    unittest.main()
