import json
import unittest

from repo_ready.codeowners_audit_d26o7c_097 import (
    audit_codeowners,
    owners_for,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blanks(self) -> None:
        rules = parse_codeowners("# hi\n\n*.py @a # trailing\n  \n/docs/ @b @c\n")
        self.assertEqual([r.pattern for r in rules], ["*.py", "/docs/"])
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[1].owners, ("@b", "@c"))
        self.assertEqual(rules[1].line, 5)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/*.py @src\n")
        self.assertEqual(owners_for(rules, "README.md"), ("@all",))
        self.assertEqual(owners_for(rules, "x/y.py"), ("@py",))
        self.assertEqual(owners_for(rules, "src/y.py"), ("@src",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/build.sh @root\nutil.py @any\n")
        self.assertEqual(owners_for(rules, "build.sh"), ("@root",))
        self.assertEqual(owners_for(rules, "sub/build.sh"), ())
        self.assertEqual(owners_for(rules, "a/b/util.py"), ("@any",))
        self.assertEqual(owners_for(rules, "util.py"), ("@any",))

    def test_inner_slash_is_anchored(self) -> None:
        rules = parse_codeowners("docs/*.md @d\n")
        self.assertEqual(owners_for(rules, "docs/a.md"), ("@d",))
        self.assertEqual(owners_for(rules, "x/docs/a.md"), ())
        self.assertEqual(owners_for(rules, "docs/sub/a.md"), ())

    def test_directory_prefix(self) -> None:
        rules = parse_codeowners("docs/ @d\n/app/ @a\n")
        self.assertEqual(owners_for(rules, "docs/x/y.md"), ("@d",))
        self.assertEqual(owners_for(rules, "pkg/docs/y.md"), ("@d",))
        self.assertEqual(owners_for(rules, "app/main.py"), ("@a",))
        self.assertEqual(owners_for(rules, "x/app/main.py"), ())
        self.assertEqual(owners_for(rules, "docs"), ())

    def test_globstar(self) -> None:
        rules = parse_codeowners("/src/**/gen.py @g\n**/tests/ @t\n")
        self.assertEqual(owners_for(rules, "src/gen.py"), ("@g",))
        self.assertEqual(owners_for(rules, "src/a/b/gen.py"), ("@g",))
        self.assertEqual(owners_for(rules, "a/tests/t.py"), ("@t",))

    def test_empty_owner_rule_unowns(self) -> None:
        rules = parse_codeowners("* @a\n/vendor/\n")
        self.assertEqual(owners_for(rules, "vendor/x.c"), ())


class TestAudit(unittest.TestCase):
    TEXT = (
        "* @org/core\n"
        "docs/ @docs\n"
        "*.md @writer\n"
        "/gone/ @ghost\n"
        "docs/*.md @docs\n"
        "bad @@oops\n"
    )
    FILES = ["a.py", "docs/a.md", "docs/b.txt", "README.md", "bad"]

    def test_report(self) -> None:
        rep = audit_codeowners(self.TEXT, self.FILES)
        self.assertEqual(rep["total_files"], 5)
        self.assertEqual(rep["unowned_files"], ["bad"])
        self.assertEqual(rep["coverage_percent"], 80.0)
        self.assertEqual(
            rep["owner_counts"],
            {"@docs": 2, "@org/core": 1, "@writer": 1},
        )
        self.assertEqual(
            [(d["line"], d["reason"]) for d in rep["dead_rules"]],
            [(4, "matches no files")],
        )
        self.assertEqual(rep["invalid_owners"][0]["owner"], "@@oops")
        json.dumps(rep)

    def test_shadowed_dead_rule(self) -> None:
        rep = audit_codeowners("*.py @a\n* @b\n", ["x.py", "y.py"])
        self.assertEqual(rep["dead_rules"][0]["line"], 1)
        self.assertEqual(rep["dead_rules"][0]["reason"], "shadowed by later rules")
        self.assertEqual(rep["owner_counts"], {"@b": 2})

    def test_unowned_and_determinism(self) -> None:
        files = ["z", "a/b", "a/b", "c"]
        r1 = audit_codeowners("a/ @x\n", files)
        r2 = audit_codeowners("a/ @x\n", list(reversed(files)))
        self.assertEqual(r1, r2)
        self.assertEqual(r1["unowned_files"], ["c", "z"])
        self.assertEqual(r1["coverage_percent"], 33.33)

    def test_empty(self) -> None:
        rep = audit_codeowners("", [])
        self.assertEqual(rep["coverage_percent"], 100.0)


if __name__ == "__main__":
    unittest.main()
