import unittest

from repo_ready.robots_txt_rule_evaluator_n23p1 import (
    RobotsError,
    Rule,
    is_allowed,
    parse_robots,
    pattern_matches,
)

ROBOTS = """\
# comment
User-agent: *
Disallow: /private/
Allow: /private/public/

User-agent: BotA
User-agent: BotB
Disallow: /a
Allow: /a/ok$
Sitemap: http://x/sitemap.xml
Crawl-delay: 2
"""


class TestParse(unittest.TestCase):
    def test_groups(self) -> None:
        groups = parse_robots(ROBOTS)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[1].agents, ("bota", "botb"))
        self.assertEqual(groups[0].rules[0], Rule(False, "/private/"))

    def test_empty_disallow_matches_nothing(self) -> None:
        self.assertEqual(parse_robots("User-agent: *\nDisallow:")[0].rules, ())
        self.assertTrue(is_allowed("User-agent: *\nDisallow:", "x", "/a"))

    def test_empty_text(self) -> None:
        self.assertEqual(parse_robots(""), ())
        self.assertTrue(is_allowed("", "x", "/a"))

    def test_errors(self) -> None:
        bad = [
            "Disallow: /x",
            "User-agent: *\nbogus: 1",
            "User-agent: *\nnocolon",
            "User-agent:\nDisallow: /",
            "User-agent: *\nDisallow: x",
            "User-agent: *\nCrawl-delay: abc",
            "User-agent: *\nCrawl-delay: -1",
            "User-agent: *\nSitemap:",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(RobotsError):
                parse_robots(text)
        with self.assertRaises(RobotsError):
            parse_robots(None)  # type: ignore[arg-type]


class TestMatching(unittest.TestCase):
    def test_pattern(self) -> None:
        self.assertTrue(pattern_matches("/a", "/abc"))
        self.assertTrue(pattern_matches("/*.php", "/x/y.php?q=1"))
        self.assertTrue(pattern_matches("/a$", "/a"))
        self.assertFalse(pattern_matches("/a$", "/ab"))
        self.assertFalse(pattern_matches("/a", "/b"))
        with self.assertRaises(RobotsError):
            pattern_matches(1, "/a")  # type: ignore[arg-type]

    def test_longest_match(self) -> None:
        self.assertFalse(is_allowed(ROBOTS, "other", "/private/x"))
        self.assertTrue(is_allowed(ROBOTS, "other", "/private/public/x"))
        self.assertTrue(is_allowed(ROBOTS, "other", "/open"))

    def test_tie_prefers_allow(self) -> None:
        text = "User-agent: *\nDisallow: /p\nAllow: /p\n"
        self.assertTrue(is_allowed(text, "x", "/p"))

    def test_specific_agent_and_case(self) -> None:
        self.assertFalse(is_allowed(ROBOTS, "BOTA/1.0", "/abc"))
        self.assertTrue(is_allowed(ROBOTS, "botb", "/a/ok"))
        self.assertFalse(is_allowed(ROBOTS, "botb", "/a/ok2"))
        # specific group replaces the * group
        self.assertTrue(is_allowed(ROBOTS, "bota", "/private/x"))

    def test_groups_merge(self) -> None:
        text = "User-agent: a\nDisallow: /x\nUser-agent: a\nDisallow: /y\n"
        self.assertFalse(is_allowed(text, "a", "/x"))
        self.assertFalse(is_allowed(text, "a", "/y"))

    def test_invalid_args(self) -> None:
        for ua, path in [("", "/a"), ("x", "a"), ("x", "")]:
            with self.subTest(ua=ua, path=path), self.assertRaises(RobotsError):
                is_allowed(ROBOTS, ua, path)

    def test_deterministic(self) -> None:
        self.assertEqual(parse_robots(ROBOTS), parse_robots(ROBOTS))


if __name__ == "__main__":
    unittest.main()
