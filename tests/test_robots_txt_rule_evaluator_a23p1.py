import unittest

from repo_ready.robots_txt_rule_evaluator_a23p1 import (
    Group,
    Rule,
    find_matching_rule,
    is_allowed,
    parse_robots_txt,
    select_rules,
)

SAMPLE = """\
# Example robots.txt
User-agent: Googlebot
User-agent: bingbot/2.0
Disallow: /private/
Allow: /private/public.html

User-agent: *
Disallow: /tmp
Crawl-delay: 10

Sitemap: https://example.com/sitemap.xml
"""


class ParseRobotsTxtTests(unittest.TestCase):
    def test_parses_groups_in_file_order(self) -> None:
        self.assertEqual(
            parse_robots_txt(SAMPLE),
            (
                Group(
                    ("googlebot", "bingbot"),
                    (Rule(False, "/private/"), Rule(True, "/private/public.html")),
                ),
                Group(("*",), (Rule(False, "/tmp"),)),
            ),
        )

    def test_empty_text_has_no_groups(self) -> None:
        self.assertEqual(parse_robots_txt(""), ())
        self.assertEqual(parse_robots_txt("\n# only a comment\n\n"), ())

    def test_keys_are_case_insensitive_and_whitespace_trimmed(self) -> None:
        text = "  USER-AGENT :  FooBot  \n  dIsAlLoW :  /a  \n ALLOW:/b\n"
        self.assertEqual(
            parse_robots_txt(text),
            (Group(("foobot",), (Rule(False, "/a"), Rule(True, "/b"))),),
        )

    def test_comments_are_stripped(self) -> None:
        text = "User-agent: a # crawler\nDisallow: /x # secret\n#Disallow: /y\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a",), (Rule(False, "/x"),)),)
        )

    def test_rules_before_any_user_agent_are_ignored(self) -> None:
        text = "Disallow: /orphan\nUser-agent: a\nDisallow: /kept\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a",), (Rule(False, "/kept"),)),)
        )

    def test_empty_rule_values_are_ignored(self) -> None:
        text = "User-agent: a\nDisallow:\nAllow:   \n"
        self.assertEqual(parse_robots_txt(text), (Group(("a",), ()),))

    def test_malformed_and_unknown_lines_are_ignored(self) -> None:
        text = "User-agent: a\nthis line has no separator\nNoindex: /z\nDisallow: /x\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a",), (Rule(False, "/x"),)),)
        )

    def test_user_agent_after_rules_starts_new_group(self) -> None:
        text = "User-agent: a\nDisallow: /1\nUser-agent: b\nDisallow: /2\n"
        self.assertEqual(
            parse_robots_txt(text),
            (
                Group(("a",), (Rule(False, "/1"),)),
                Group(("b",), (Rule(False, "/2"),)),
            ),
        )

    def test_consecutive_user_agents_share_group_across_blank_lines(self) -> None:
        text = "User-agent: a\n\nUser-agent: b\nDisallow: /x\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a", "b"), (Rule(False, "/x"),)),)
        )

    def test_unknown_key_does_not_split_user_agent_lines(self) -> None:
        text = "User-agent: a\nCrawl-delay: 5\nUser-agent: b\nDisallow: /x\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a", "b"), (Rule(False, "/x"),)),)
        )

    def test_user_agent_is_reduced_to_product_token(self) -> None:
        text = "User-agent: Mozilla/5.0 (compatible)\nUser-agent: *bot\nUser-agent: 123\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("mozilla", "*", "")),)
        )

    def test_leading_bom_and_crlf_line_endings(self) -> None:
        text = chr(0xFEFF) + "User-agent: a\r\nDisallow: /x\r\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a",), (Rule(False, "/x"),)),)
        )

    def test_value_may_contain_colons(self) -> None:
        text = "User-agent: a\nDisallow: /a:b\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a",), (Rule(False, "/a:b"),)),)
        )

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_robots_txt(SAMPLE), parse_robots_txt(SAMPLE))

    def test_rejects_non_str_text(self) -> None:
        for bad in (None, b"User-agent: *", 42, ["User-agent: *"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_robots_txt(bad)  # type: ignore[arg-type]


class RuleTests(unittest.TestCase):
    def test_prefix_match(self) -> None:
        rule = Rule(False, "/fish")
        for path in ("/fish", "/fish.html", "/fish/salmon.html", "/fishheads"):
            with self.subTest(path=path):
                self.assertTrue(rule.matches(path))
        for path in ("/Fish.asp", "/catfish", "/", "/fis"):
            with self.subTest(path=path):
                self.assertFalse(rule.matches(path))

    def test_wildcard_match(self) -> None:
        rule = Rule(False, "/*.php")
        self.assertTrue(rule.matches("/index.php"))
        self.assertTrue(rule.matches("/folder/any.php.file.html"))
        self.assertFalse(rule.matches("/windows.PHP"))
        self.assertFalse(rule.matches("/"))

    def test_end_anchor(self) -> None:
        rule = Rule(False, "/*.php$")
        self.assertTrue(rule.matches("/filename.php"))
        self.assertTrue(rule.matches("/folder/filename.php"))
        self.assertFalse(rule.matches("/filename.php?parameters"))
        self.assertFalse(rule.matches("/filename.php/"))

    def test_regex_metacharacters_are_literal(self) -> None:
        rule = Rule(False, "/a.b?c=(1)+")
        self.assertTrue(rule.matches("/a.b?c=(1)+&x"))
        self.assertFalse(rule.matches("/aXb?c=(1)+"))

    def test_dollar_only_anchors_at_end_of_pattern(self) -> None:
        rule = Rule(False, "/a$b")
        self.assertTrue(rule.matches("/a$b"))
        self.assertFalse(rule.matches("/a"))

    def test_bare_wildcard_matches_every_path(self) -> None:
        self.assertTrue(Rule(True, "/*").matches("/anything/at/all"))
        self.assertTrue(Rule(True, "*").matches("/"))

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(TypeError):
            Rule("yes", "/x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Rule(True, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Rule(True, "")


class SelectRulesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.groups = parse_robots_txt(SAMPLE)

    def test_specific_group_is_case_insensitive(self) -> None:
        expected = (Rule(False, "/private/"), Rule(True, "/private/public.html"))
        self.assertEqual(select_rules(self.groups, "GoogleBot"), expected)
        self.assertEqual(select_rules(self.groups, "bingbot"), expected)

    def test_falls_back_to_wildcard_group(self) -> None:
        self.assertEqual(select_rules(self.groups, "otherbot"), (Rule(False, "/tmp"),))

    def test_no_matching_group_yields_no_rules(self) -> None:
        groups = parse_robots_txt("User-agent: a\nDisallow: /\n")
        self.assertEqual(select_rules(groups, "b"), ())
        self.assertEqual(select_rules((), "b"), ())

    def test_groups_for_same_agent_are_merged_in_order(self) -> None:
        text = (
            "User-agent: a\nDisallow: /1\n"
            "User-agent: *\nDisallow: /w\n"
            "User-agent: A\nAllow: /2\n"
        )
        self.assertEqual(
            select_rules(parse_robots_txt(text), "a"),
            (Rule(False, "/1"), Rule(True, "/2")),
        )

    def test_specific_group_without_rules_still_overrides_wildcard(self) -> None:
        groups = parse_robots_txt(
            "User-agent: a\nAllow:\nUser-agent: *\nDisallow: /\n"
        )
        self.assertEqual(select_rules(groups, "a"), ())

    def test_rejects_invalid_user_agent(self) -> None:
        with self.assertRaises(TypeError):
            select_rules(self.groups, None)  # type: ignore[arg-type]
        for bad in ("", "*", "Googlebot/2.1", "my bot", "bot1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_rules(self.groups, bad)

    def test_rejects_invalid_groups(self) -> None:
        for bad in (None, "User-agent: *", [object()], 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                select_rules(bad, "a")  # type: ignore[arg-type]


class FindMatchingRuleTests(unittest.TestCase):
    def test_longest_match_wins(self) -> None:
        rules = (Rule(True, "/p"), Rule(False, "/"))
        self.assertEqual(find_matching_rule(rules, "/page"), Rule(True, "/p"))
        rules = (Rule(True, "/folder"), Rule(False, "/folder/"))
        self.assertEqual(find_matching_rule(rules, "/folder/page"), Rule(False, "/folder/"))

    def test_order_does_not_matter(self) -> None:
        rules = [Rule(False, "/"), Rule(True, "/a/b"), Rule(False, "/a")]
        for ordering in (rules, rules[::-1], rules[1:] + rules[:1]):
            with self.subTest(ordering=ordering):
                self.assertEqual(find_matching_rule(ordering, "/a/b/c"), Rule(True, "/a/b"))

    def test_allow_wins_ties(self) -> None:
        for rules in (
            (Rule(False, "/page"), Rule(True, "/page")),
            (Rule(True, "/page"), Rule(False, "/page")),
            (Rule(False, "/pa*e"), Rule(True, "/page")),
        ):
            with self.subTest(rules=rules):
                self.assertTrue(find_matching_rule(rules, "/page").allow)

    def test_pattern_length_counts_wildcards_and_anchor(self) -> None:
        rules = (Rule(True, "/$"), Rule(False, "/"))
        self.assertEqual(find_matching_rule(rules, "/"), Rule(True, "/$"))
        self.assertEqual(find_matching_rule(rules, "/x"), Rule(False, "/"))
        rules = (Rule(False, "/*.htm"), Rule(True, "/page"))
        self.assertEqual(find_matching_rule(rules, "/page.htm"), Rule(False, "/*.htm"))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(find_matching_rule((Rule(False, "/x"),), "/y"))
        self.assertIsNone(find_matching_rule((), "/y"))

    def test_rejects_invalid_arguments(self) -> None:
        for bad in (None, "/x", [Rule(True, "/"), "/x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                find_matching_rule(bad, "/x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_matching_rule((), None)  # type: ignore[arg-type]
        for bad in ("", "x", "http://example.com/"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                find_matching_rule((), bad)


class IsAllowedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.groups = parse_robots_txt(SAMPLE)

    def test_specific_group_rules(self) -> None:
        self.assertFalse(is_allowed(self.groups, "Googlebot", "/private/data"))
        self.assertTrue(is_allowed(self.groups, "Googlebot", "/private/public.html"))
        self.assertTrue(is_allowed(self.groups, "Googlebot", "/tmp/file"))

    def test_wildcard_group_rules(self) -> None:
        self.assertFalse(is_allowed(self.groups, "otherbot", "/tmp/file"))
        self.assertTrue(is_allowed(self.groups, "otherbot", "/private/data"))

    def test_everything_allowed_without_groups(self) -> None:
        self.assertTrue(is_allowed((), "a", "/anything"))
        self.assertTrue(is_allowed(parse_robots_txt("User-agent: b\nDisallow: /\n"), "a", "/x"))

    def test_disallow_all_and_robots_txt_exception(self) -> None:
        groups = parse_robots_txt("User-agent: *\nDisallow: /\n")
        self.assertFalse(is_allowed(groups, "a", "/"))
        self.assertFalse(is_allowed(groups, "a", "/index.html"))
        self.assertTrue(is_allowed(groups, "a", "/robots.txt"))

    def test_query_strings_and_anchors(self) -> None:
        groups = parse_robots_txt(
            "User-agent: *\nDisallow: /*?\nAllow: /*?lang=$\nDisallow: /*.pdf$\n"
        )
        self.assertFalse(is_allowed(groups, "a", "/search?q=1"))
        self.assertTrue(is_allowed(groups, "a", "/search?lang="))
        self.assertTrue(is_allowed(groups, "a", "/search"))
        self.assertFalse(is_allowed(groups, "a", "/doc.pdf"))
        self.assertTrue(is_allowed(groups, "a", "/doc.pdf.html"))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            is_allowed(SAMPLE, "a", "/")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            is_allowed(self.groups, "bad agent", "/")
        with self.assertRaises(ValueError):
            is_allowed(self.groups, "a", "robots.txt")
        with self.assertRaises(TypeError):
            is_allowed(self.groups, "a", b"/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
