import unittest

from repo_ready.codeowners_audit_d24a6_063 import (
    audit,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)

TEXT = """\
# comment
*           @org/everyone

/docs/      @docs-team
*.py        @py-dev   # inline
/src/*.py   @src-dev
build/      @build
\\#hash      @hasher
/legacy/
"""


class TestCodeowners(unittest.TestCase):
    def test_parse_skips_comments(self) -> None:
        rules = parse_codeowners(TEXT)
        self.assertEqual(
            [r.pattern for r in rules],
            ["*", "/docs/", "*.py", "/src/*.py", "build/", "#hash", "/legacy/"],
        )
        self.assertEqual(rules[2].owners, ("@py-dev",))

    def test_precedence_last_match_wins(self) -> None:
        rules = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/everyone",))
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@src-dev",))
        self.assertEqual(resolve_owners(rules, "lib/a.py"), ("@py-dev",))
        self.assertEqual(resolve_owners(rules, "legacy/x"), ())

    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(match_pattern("/src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("/src/*.py", "x/src/a.py"))
        self.assertFalse(match_pattern("/src/*.py", "src/sub/a.py"))
        self.assertTrue(match_pattern("*.py", "a/b/c.py"))
        self.assertTrue(match_pattern("build/", "x/build/out.o"))
        self.assertFalse(match_pattern("/build/", "x/build/out.o"))
        self.assertTrue(match_pattern("docs/**/x.md", "docs/a/b/x.md"))
        self.assertTrue(match_pattern("docs/**/x.md", "docs/x.md"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("/docs/", "docs"))
        self.assertFalse(match_pattern("/docs/", "docsx/a.md"))

    def test_dead_rules_and_unowned(self) -> None:
        text = "*.py @a\n/src/ @b\n*.py @c\n/nothing/ @d\n/gap/\n"
        rep = audit(text, ["src/x.py", "src/y.txt", "gap/f", "z.py", "README"])
        reasons = {d.rule.line: d.reason for d in rep.dead_rules}
        self.assertEqual(reasons, {1: "shadowed", 4: "unmatched"})
        self.assertEqual(rep.unowned, ("README", "gap/f"))

    def test_counts_and_coverage_deterministic(self) -> None:
        text = "*.py @a\n/docs/ @b @c\n"
        files = ["b.py", "a.py", "docs/x.md", "n.txt"]
        r1 = audit(text, files)
        r2 = audit(text, list(reversed(files)))
        self.assertEqual(r1, r2)
        self.assertEqual(r1.owner_counts, (("@a", 2), ("@b", 1), ("@c", 1)))
        self.assertEqual(r1.coverage_percent, 75.0)
        self.assertEqual(r1.unowned, ("n.txt",))

    def test_invalid_owners(self) -> None:
        self.assertTrue(is_valid_owner("@user"))
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertFalse(is_valid_owner("user"))
        self.assertFalse(is_valid_owner("@"))
        rep = audit("* @ok bad\n", ["f"])
        self.assertEqual([i.owner for i in rep.invalid_owners], ["bad"])

    def test_empty(self) -> None:
        rep = audit("", [])
        self.assertEqual(rep.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
