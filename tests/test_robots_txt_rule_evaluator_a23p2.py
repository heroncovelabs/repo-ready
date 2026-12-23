import unittest

from repo_ready.robots_txt_rule_evaluator_a23p2 import (
    RobotsGroup,
    RobotsRule,
    find_matching_rule,
    is_allowed,
    parse_robots_txt,
    product_token,
    select_rules,
)

SAMPLE = """\
# Example robots.txt
User-agent: Googlebot
User-agent: bingbot/2.0
Disallow: /private/
Allow: /private/public/   # opened up

User-agent: *
Disallow: /tmp
Crawl-delay: 10

Sitemap: https://example.com/sitemap.xml
"""


class TestParse(unittest.TestCase):
    def test_groups_and_rules(self) -> None:
        groups = parse_robots_txt(SAMPLE)
        self.assertEqual(
            groups,
            (
                RobotsGroup(
                    ("googlebot", "bingbot"),
                    (RobotsRule(False, "/private/"), RobotsRule(True, "/private/public/")),
                ),
                RobotsGroup(("*",), (RobotsRule(False, "/tmp"),)),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_robots_txt(""), ())
        self.assertEqual(parse_robots_txt("# only a comment\n\n"), ())

    def test_rules_before_user_agent_ignored(self) -> None:
        groups = parse_robots_txt("Disallow: /x\nUser-agent: a\nDisallow: /y\n")
        self.assertEqual(groups, (RobotsGroup(("a",), (RobotsRule(False, "/y"),)),))

    def test_empty_rule_path_dropped_but_closes_agent_run(self) -> None:
        groups = parse_robots_txt("User-agent: a\nDisallow:\nUser-agent: b\nDisallow: /b\n")
        self.assertEqual(
            groups,
            (
                RobotsGroup(("a",), ()),
                RobotsGroup(("b",), (RobotsRule(False, "/b"),)),
            ),
        )

    def test_case_insensitive_keys_whitespace_bom_crlf(self) -> None:
        text = "\N{BYTE ORDER MARK}USER-AGENT :  MyBot \r\n  disALLOW:/a  \r\nALLOW: /a/b\r\n"
        self.assertEqual(
            parse_robots_txt(text),
            (RobotsGroup(("mybot",), (RobotsRule(False, "/a"), RobotsRule(True, "/a/b"))),),
        )

    def test_malformed_and_unknown_lines_ignored(self) -> None:
        text = "User-agent: a\nthis line has no colon\nNoindex: /z\nDisallow: /a\n"
        self.assertEqual(parse_robots_txt(text), (RobotsGroup(("a",), (RobotsRule(False, "/a"),)),))

    def test_invalid_user_agent_value_ignored(self) -> None:
        self.assertEqual(parse_robots_txt("User-agent: 123\nDisallow: /\n"), ())

    def test_duplicate_agents_collapsed(self) -> None:
        groups = parse_robots_txt("User-agent: a\nUser-agent: A\nDisallow: /\n")
        self.assertEqual(groups[0].user_agents, ("a",))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_robots_txt(b"User-agent: *")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_robots_txt(None)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_robots_txt(SAMPLE), parse_robots_txt(SAMPLE))


class TestProductToken(unittest.TestCase):
    def test_extracts_token(self) -> None:
        self.assertEqual(product_token("Googlebot/2.1 (+http://www.google.com/bot.html)"), "googlebot")
        self.assertEqual(product_token("  my_crawler-x "), "my_crawler-x")

    def test_invalid(self) -> None:
        for bad in ("", "   ", "/1.0", "123bot"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                product_token(bad)
        with self.assertRaises(TypeError):
            product_token(None)  # type: ignore[arg-type]


class TestSelectRules(unittest.TestCase):
    def test_specific_group_preferred_over_star(self) -> None:
        groups = parse_robots_txt(SAMPLE)
        self.assertEqual(
            select_rules(groups, "Googlebot"),
            (RobotsRule(False, "/private/"), RobotsRule(True, "/private/public/")),
        )
        self.assertEqual(select_rules(groups, "BINGBOT"), select_rules(groups, "googlebot"))

    def test_falls_back_to_star(self) -> None:
        self.assertEqual(select_rules(parse_robots_txt(SAMPLE), "OtherBot"), (RobotsRule(False, "/tmp"),))

    def test_no_matching_group(self) -> None:
        self.assertEqual(select_rules(parse_robots_txt("User-agent: a\nDisallow: /\n"), "b"), ())

    def test_groups_for_same_agent_are_merged(self) -> None:
        text = "User-agent: a\nDisallow: /x\n\nUser-agent: b\nDisallow: /y\n\nUser-agent: a\nAllow: /z\n"
        self.assertEqual(
            select_rules(parse_robots_txt(text), "a"),
            (RobotsRule(False, "/x"), RobotsRule(True, "/z")),
        )

    def test_matching_group_without_rules_does_not_fall_back(self) -> None:
        text = "User-agent: a\nDisallow:\n\nUser-agent: *\nDisallow: /\n"
        self.assertEqual(select_rules(parse_robots_txt(text), "a"), ())
        self.assertTrue(is_allowed(text, "a", "/anything"))
        self.assertFalse(is_allowed(text, "b", "/anything"))


class TestRuleMatching(unittest.TestCase):
    def test_prefix_match(self) -> None:
        rule = RobotsRule(False, "/fish")
        for path in ("/fish", "/fish.html", "/fish/salmon.html", "/fishheads?id=1"):
            self.assertTrue(rule.matches(path), path)
        for path in ("/Fish.asp", "/catfish", "/"):
            self.assertFalse(rule.matches(path), path)

    def test_wildcard(self) -> None:
        rule = RobotsRule(False, "/*.php")
        self.assertTrue(rule.matches("/index.php"))
        self.assertTrue(rule.matches("/a/b/index.php?x=1"))
        self.assertFalse(rule.matches("/index.html"))

    def test_end_anchor(self) -> None:
        rule = RobotsRule(False, "/*.php$")
        self.assertTrue(rule.matches("/index.php"))
        self.assertFalse(rule.matches("/index.php?x=1"))
        self.assertFalse(rule.matches("/index.php5"))
        self.assertTrue(RobotsRule(True, "/$").matches("/"))
        self.assertFalse(RobotsRule(True, "/$").matches("/a"))

    def test_regex_metacharacters_are_literal(self) -> None:
        rule = RobotsRule(False, "/a.b+(c)?")
        self.assertTrue(rule.matches("/a.b+(c)?d"))
        self.assertFalse(rule.matches("/axbb(c)"))

    def test_specificity_counts_octets(self) -> None:
        self.assertEqual(RobotsRule(True, "/abc").specificity, 4)
        self.assertEqual(RobotsRule(True, "/é").specificity, 3)


class TestEvaluate(unittest.TestCase):
    def test_longest_match_wins(self) -> None:
        groups = parse_robots_txt(SAMPLE)
        self.assertFalse(is_allowed(groups, "Googlebot", "/private/secret"))
        self.assertTrue(is_allowed(groups, "Googlebot", "/private/public/page"))
        self.assertEqual(
            find_matching_rule(groups, "Googlebot", "/private/public/page"),
            RobotsRule(True, "/private/public/"),
        )

    def test_longest_match_independent_of_order(self) -> None:
        text = "User-agent: *\nAllow: /page\nDisallow: /page/sub\n"
        self.assertTrue(is_allowed(text, "x", "/page/other"))
        self.assertFalse(is_allowed(text, "x", "/page/sub/1"))

    def test_tie_prefers_allow(self) -> None:
        for text in (
            "User-agent: *\nDisallow: /folder\nAllow: /folder\n",
            "User-agent: *\nAllow: /folder\nDisallow: /folder\n",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_allowed(text, "x", "/folder/page"))

    def test_wildcard_and_anchor_precedence(self) -> None:
        text = "User-agent: *\nDisallow: /*.gif$\nAllow: /images/ok.gif$\nDisallow: /\nAllow: /$\n"
        self.assertTrue(is_allowed(text, "x", "/"))
        self.assertFalse(is_allowed(text, "x", "/page"))
        self.assertTrue(is_allowed(text, "x", "/images/ok.gif"))
        self.assertFalse(is_allowed(text, "x", "/images/bad.gif"))

    def test_no_rules_or_no_match_allows(self) -> None:
        self.assertTrue(is_allowed("", "x", "/anything"))
        self.assertTrue(is_allowed(SAMPLE, "Googlebot", "/tmp"))
        self.assertIsNone(find_matching_rule(parse_robots_txt(SAMPLE), "x", "/ok"))

    def test_star_group_applies_to_unknown_agent(self) -> None:
        self.assertFalse(is_allowed(SAMPLE, "OtherBot/1.0", "/tmp/file"))

    def test_robots_txt_always_allowed(self) -> None:
        self.assertTrue(is_allowed("User-agent: *\nDisallow: /\n", "x", "/robots.txt"))
        self.assertFalse(is_allowed("User-agent: *\nDisallow: /\n", "x", "/robots.txt.bak"))

    def test_invalid_path(self) -> None:
        groups = parse_robots_txt(SAMPLE)
        for bad in ("", "private", "https://example.com/"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                is_allowed(groups, "x", bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                find_matching_rule(groups, "x", bad)
        with self.assertRaises(TypeError):
            is_allowed(groups, "x", None)  # type: ignore[arg-type]

    def test_invalid_user_agent(self) -> None:
        with self.assertRaises(ValueError):
            is_allowed(SAMPLE, "", "/robots.txt")
        with self.assertRaises(TypeError):
            is_allowed(SAMPLE, 42, "/")  # type: ignore[arg-type]

    def test_invalid_robots_input(self) -> None:
        with self.assertRaises(TypeError):
            is_allowed(None, "x", "/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
