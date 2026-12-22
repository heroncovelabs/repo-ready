import unittest

from repo_ready.glob_ignore_rule_matcher import (
    IgnoreRuleError,
    filter_ignored,
    is_ignored,
    parse_rule,
    parse_rules,
)


def ign(path, lines, is_dir=False):
    return is_ignored(path, parse_rules(lines), is_dir)


class TestParse(unittest.TestCase):
    def test_blank_and_comment(self):
        self.assertIsNone(parse_rule(""))
        self.assertIsNone(parse_rule("   "))
        self.assertIsNone(parse_rule("# c"))
        self.assertEqual(parse_rules(["", "#x", "a"])[0].pattern, "a")

    def test_flags(self):
        r = parse_rule("!build/")
        self.assertTrue(r.negated)
        self.assertTrue(r.dir_only)
        self.assertFalse(r.anchored)
        self.assertTrue(parse_rule("/a").anchored)
        self.assertTrue(parse_rule("a/b").anchored)

    def test_escaped_hash_and_bang(self):
        self.assertTrue(ign("#a", ["\\#a"]))
        self.assertTrue(ign("!a", ["\\!a"]))

    def test_errors(self):
        for bad in ["/", "!", "a//b", "a[", "a\\", "[]", "a\x00", "[z-a]"]:
            with self.assertRaises(IgnoreRuleError, msg=bad):
                parse_rule(bad)
        with self.assertRaises(IgnoreRuleError):
            parse_rule(5)  # type: ignore[arg-type]
        with self.assertRaises(IgnoreRuleError):
            parse_rules("abc")


class TestMatch(unittest.TestCase):
    def test_basename_any_depth(self):
        self.assertTrue(ign("x.log", ["*.log"]))
        self.assertTrue(ign("a/b/x.log", ["*.log"]))
        self.assertFalse(ign("a/x.logs", ["*.log"]))

    def test_anchored(self):
        self.assertTrue(ign("a", ["/a"]))
        self.assertFalse(ign("b/a", ["/a"]))
        self.assertTrue(ign("doc/x.txt", ["doc/*.txt"]))
        self.assertFalse(ign("z/doc/x.txt", ["doc/*.txt"]))
        self.assertFalse(ign("doc/s/x.txt", ["doc/*.txt"]))

    def test_dir_only(self):
        self.assertTrue(ign("build", ["build/"], is_dir=True))
        self.assertFalse(ign("build", ["build/"], is_dir=False))
        self.assertTrue(ign("build/out.o", ["build/"]))
        self.assertTrue(ign("src/build/out.o", ["build/"]))

    def test_negation(self):
        rules = ["*.log", "!keep.log"]
        self.assertTrue(ign("a.log", rules))
        self.assertFalse(ign("keep.log", rules))
        self.assertFalse(ign("x/keep.log", rules))
        self.assertTrue(ign("keep.log", ["!keep.log", "*.log"]))

    def test_cannot_reinclude_under_ignored_dir(self):
        rules = ["build/", "!build/keep.txt"]
        self.assertTrue(ign("build/keep.txt", rules))
        rules = ["build/*", "!build/keep.txt"]
        self.assertFalse(ign("build/keep.txt", rules))
        self.assertTrue(ign("build/other", rules))

    def test_double_star(self):
        self.assertTrue(ign("a/b/c/x", ["**/x"]))
        self.assertTrue(ign("x", ["**/x"]))
        self.assertTrue(ign("a/x/b", ["a/**/b"]))
        self.assertTrue(ign("a/b", ["a/**/b"]))
        self.assertTrue(ign("a/p/q/b", ["a/**/b"]))
        self.assertTrue(ign("abc/y", ["abc/**"]))
        self.assertFalse(ign("abc", ["abc/**"], is_dir=True))
        self.assertFalse(ign("axb", ["a/**/b"]))

    def test_wildcards(self):
        self.assertTrue(ign("ab", ["a?"]))
        self.assertFalse(ign("a", ["a?"]))
        self.assertTrue(ign("a1", ["a[0-9]"]))
        self.assertFalse(ign("ax", ["a[0-9]"]))
        self.assertTrue(ign("ax", ["a[!0-9]"]))
        self.assertTrue(ign("ax", ["a[^0-9]"]))
        self.assertFalse(ign("a1", ["a[!0-9]"]))
        self.assertTrue(ign("a]", ["a[]]"]))
        self.assertFalse(ign("a/b", ["a*b"]))

    def test_special_regex_chars_literal(self):
        self.assertTrue(ign("a.b", ["a.b"]))
        self.assertFalse(ign("axb", ["a.b"]))
        self.assertTrue(ign("a+b", ["a+b"]))

    def test_trailing_spaces(self):
        self.assertTrue(ign("a", ["a  "]))
        self.assertTrue(ign("a ", ["a\\ "]))
        self.assertFalse(ign("a", ["a\\ "]))

    def test_no_rules(self):
        self.assertFalse(is_ignored("a", []))

    def test_path_errors(self):
        for bad in ["", "/a", "a/", "a//b", "./a", "a/../b", "a\\b", "a/."]:
            with self.assertRaises(IgnoreRuleError, msg=bad):
                is_ignored(bad, [])
        with self.assertRaises(IgnoreRuleError):
            is_ignored(None, [])  # type: ignore[arg-type]
        with self.assertRaises(IgnoreRuleError):
            is_ignored("a", ["a"])  # type: ignore[list-item]
        with self.assertRaises(IgnoreRuleError):
            is_ignored("a", [], is_dir=1)  # type: ignore[arg-type]

    def test_filter_ignored_deterministic(self):
        rules = parse_rules(["*.log", "build/", "!keep.log"])
        out = filter_ignored(
            ["z.log", "keep.log", "a.log", "build", "a.log", "src/x.py"],
            rules,
            dirs=["build"],
        )
        self.assertEqual(out, ("a.log", "build", "z.log"))


if __name__ == "__main__":
    unittest.main()
