import unittest

from repo_ready.robots_txt_rule_evaluator_c23p1 import (
    RobotsTxtError,
    evaluate,
    is_allowed,
    parse_robots_txt,
    pattern_matches,
)

SAMPLE = """\
# comment
User-agent: *
Disallow: /private/
Allow: /private/public/
Disallow: /*.pdf$

User-agent: FooBot
User-agent: BarBot
Disallow: /foo
Allow: /foo
Crawl-delay: 2

Sitemap: https://example.com/s.xml
"""


class TestParse(unittest.TestCase):
    def test_groups(self) -> None:
        r = parse_robots_txt(SAMPLE)
        self.assertEqual(len(r.groups), 2)
        self.assertEqual(r.groups[1].agents, ("foobot", "barbot"))
        self.assertEqual(r.sitemaps, ("https://example.com/s.xml",))
        self.assertEqual(r.groups[0].rules[0].line, 3)

    def test_empty_disallow_ignored(self) -> None:
        r = parse_robots_txt("User-agent: *\nDisallow:\n")
        self.assertEqual(r.groups[0].rules, ())

    def test_errors(self) -> None:
        for bad in [
            "Disallow: /x\n",
            "User-agent: *\nFoo: bar\n",
            "User-agent: *\nnonsense\n",
            "User-agent: *\nDisallow: x\n",
            "User-agent: *\nDisallow: /a b\n",
            "User-agent:\n",
            "User-agent: a b\n",
            "User-agent: *\nCrawl-delay: x\n",
            "Crawl-delay: 1\n",
            "Sitemap:\n",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(RobotsTxtError):
                    parse_robots_txt(bad)
        with self.assertRaises(RobotsTxtError):
            parse_robots_txt(5)  # type: ignore[arg-type]


class TestMatching(unittest.TestCase):
    def test_pattern(self) -> None:
        self.assertTrue(pattern_matches("/a", "/abc"))
        self.assertFalse(pattern_matches("/a$", "/abc"))
        self.assertTrue(pattern_matches("/a$", "/a"))
        self.assertTrue(pattern_matches("/*.pdf$", "/x/y.pdf"))
        self.assertFalse(pattern_matches("/*.pdf$", "/x/y.pdf?q"))
        self.assertTrue(pattern_matches("/a.b", "/a.b"))
        self.assertFalse(pattern_matches("/a.b", "/axb"))
        with self.assertRaises(RobotsTxtError):
            pattern_matches("", "/")

    def test_longest_match(self) -> None:
        self.assertFalse(is_allowed(SAMPLE, "Other", "/private/x"))
        self.assertTrue(is_allowed(SAMPLE, "Other", "/private/public/x"))
        self.assertTrue(is_allowed(SAMPLE, "Other", "/open"))
        self.assertFalse(is_allowed(SAMPLE, "Other", "/d/a.pdf"))

    def test_tie_allow_wins(self) -> None:
        d = evaluate(parse_robots_txt(SAMPLE), "foobot/1.0", "/foo")
        self.assertTrue(d.allowed)
        self.assertTrue(d.rule is not None and d.rule.allow)

    def test_specific_group_replaces_star(self) -> None:
        # FooBot group has no /private rule, so star group is not used.
        self.assertTrue(is_allowed(SAMPLE, "FooBot", "/private/x"))

    def test_longest_agent_wins_and_merge(self) -> None:
        t = (
            "User-agent: bot\nDisallow: /a\n"
            "User-agent: botx\nDisallow: /b\n"
            "User-agent: botx\nDisallow: /c\n"
        )
        self.assertTrue(is_allowed(t, "botx", "/a"))
        self.assertFalse(is_allowed(t, "botx", "/b"))
        self.assertFalse(is_allowed(t, "botx", "/c"))
        self.assertFalse(is_allowed(t, "bot", "/a"))

    def test_no_group_allows(self) -> None:
        self.assertTrue(is_allowed("User-agent: x\nDisallow: /\n", "y", "/a"))
        d = evaluate(parse_robots_txt(""), "y", "/")
        self.assertTrue(d.allowed)
        self.assertIsNone(d.rule)

    def test_invalid_args(self) -> None:
        r = parse_robots_txt(SAMPLE)
        with self.assertRaises(RobotsTxtError):
            evaluate(r, "", "/")
        with self.assertRaises(RobotsTxtError):
            evaluate(r, "a", "x")
        with self.assertRaises(RobotsTxtError):
            evaluate("x", "a", "/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
