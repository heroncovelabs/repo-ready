import unittest

from repo_ready.robots_txt_rule_evaluator_a23p1_d23m2_009 import (
    RobotsGroup,
    RobotsRule,
    find_matching_rule,
    is_allowed,
    parse_robots_txt,
    select_rules,
)


def allowed(content: str, path: str, user_agent: str = "ExampleBot") -> bool:
    return is_allowed(parse_robots_txt(content), user_agent, path)


class TestParse(unittest.TestCase):
    def test_groups_rules_and_line_numbers(self) -> None:
        content = (
            "# comment\n"
            "User-agent: ExampleBot\n"
            "user-agent: OtherBot/2.1\n"
            "Disallow: /private  # trailing comment\n"
            "\n"
            "Allow: /private/ok\n"
            "User-agent: *\n"
            "Disallow: /\n"
        )
        self.assertEqual(
            parse_robots_txt(content),
            (
                RobotsGroup(
                    ("examplebot", "otherbot"),
                    (RobotsRule(4, False, "/private"), RobotsRule(6, True, "/private/ok")),
                ),
                RobotsGroup(("*",), (RobotsRule(8, False, "/"),)),
            ),
        )

    def test_empty_content_has_no_groups(self) -> None:
        self.assertEqual(parse_robots_txt(""), ())
        self.assertEqual(parse_robots_txt("# only a comment\n\n"), ())

    def test_ignores_orphan_rules_unknown_directives_and_malformed_lines(self) -> None:
        content = (
            "Disallow: /orphan\n"
            "Sitemap: https://example.com/sitemap.xml\n"
            "User-agent: *\n"
            "Crawl-delay: 10\n"
            "this line has no colon\n"
            "Disallow:\n"
            "DISALLOW : /x\n"
        )
        self.assertEqual(
            parse_robots_txt(content), (RobotsGroup(("*",), (RobotsRule(7, False, "/x"),)),)
        )

    def test_trailing_user_agent_without_rules_forms_group(self) -> None:
        self.assertEqual(
            parse_robots_txt("User-agent: a\nDisallow: /\nUser-agent: b\n"),
            (
                RobotsGroup(("a",), (RobotsRule(2, False, "/"),)),
                RobotsGroup(("b",), ()),
            ),
        )

    def test_strips_byte_order_mark_and_handles_crlf(self) -> None:
        content = chr(0xFEFF) + "User-agent: *\r\nDisallow: /a\r\n"
        self.assertEqual(
            parse_robots_txt(content), (RobotsGroup(("*",), (RobotsRule(2, False, "/a"),)),)
        )

    def test_normalizes_rule_patterns(self) -> None:
        (group,) = parse_robots_txt("User-agent: *\nDisallow: /café/%7euser\n")
        self.assertEqual(group.rules[0].pattern, "/caf%C3%A9/%7Euser")

    def test_rejects_non_string_content(self) -> None:
        with self.assertRaises(TypeError):
            parse_robots_txt(b"User-agent: *")  # type: ignore[arg-type]


class TestGroupSelection(unittest.TestCase):
    CONTENT = (
        "User-agent: *\nDisallow: /star\n"
        "User-agent: examplebot\nDisallow: /specific\n"
        "User-agent: ExampleBot\nDisallow: /merged\n"
    )

    def test_specific_groups_are_merged_case_insensitively(self) -> None:
        rules = select_rules(parse_robots_txt(self.CONTENT), "EXAMPLEBOT")
        self.assertEqual([rule.pattern for rule in rules], ["/specific", "/merged"])

    def test_falls_back_to_star_group(self) -> None:
        rules = select_rules(parse_robots_txt(self.CONTENT), "UnknownBot")
        self.assertEqual([rule.pattern for rule in rules], ["/star"])

    def test_no_applicable_group_allows_everything(self) -> None:
        self.assertEqual(select_rules(parse_robots_txt("User-agent: a\nDisallow: /\n"), "b"), ())
        self.assertTrue(allowed("User-agent: a\nDisallow: /\n", "/anything", "b"))

    def test_matched_empty_group_does_not_fall_back(self) -> None:
        content = "User-agent: *\nDisallow: /\nUser-agent: ExampleBot\n"
        self.assertTrue(allowed(content, "/page"))
        self.assertFalse(allowed(content, "/page", "OtherBot"))

    def test_consecutive_user_agents_share_rules_across_blank_lines(self) -> None:
        content = "User-agent: ExampleBot\n\nUser-agent: *\nDisallow: /\n"
        self.assertFalse(allowed(content, "/page"))

    def test_product_token_must_match_exactly(self) -> None:
        content = "User-agent: Example\nDisallow: /\n"
        self.assertTrue(allowed(content, "/page", "ExampleBot"))


class TestMatching(unittest.TestCase):
    def test_prefix_match(self) -> None:
        content = "User-agent: *\nDisallow: /private\n"
        self.assertFalse(allowed(content, "/private"))
        self.assertFalse(allowed(content, "/private/page.html"))
        self.assertFalse(allowed(content, "/privateer"))
        self.assertTrue(allowed(content, "/public"))
        self.assertTrue(allowed(content, "/"))

    def test_longest_match_wins(self) -> None:
        content = "User-agent: *\nDisallow: /docs\nAllow: /docs/public\nDisallow: /docs/public/x\n"
        self.assertFalse(allowed(content, "/docs/secret"))
        self.assertTrue(allowed(content, "/docs/public/page"))
        self.assertFalse(allowed(content, "/docs/public/x1"))

    def test_longest_match_independent_of_order(self) -> None:
        content = "User-agent: *\nAllow: /a/b\nDisallow: /a\n"
        self.assertTrue(allowed(content, "/a/b/c"))
        self.assertFalse(allowed(content, "/a/c"))

    def test_allow_wins_on_equal_length(self) -> None:
        for content in (
            "User-agent: *\nDisallow: /page\nAllow: /page\n",
            "User-agent: *\nAllow: /page\nDisallow: /page\n",
        ):
            self.assertTrue(allowed(content, "/page"))

    def test_wildcard(self) -> None:
        content = "User-agent: *\nDisallow: /*.pdf\nDisallow: /a*b*c\n"
        self.assertFalse(allowed(content, "/files/report.pdf"))
        self.assertFalse(allowed(content, "/report.pdf?download=1"))
        self.assertTrue(allowed(content, "/report.html"))
        self.assertFalse(allowed(content, "/aXbYc"))
        self.assertTrue(allowed(content, "/acb"))

    def test_end_anchor(self) -> None:
        content = "User-agent: *\nDisallow: /*.php$\nDisallow: /exact$\n"
        self.assertFalse(allowed(content, "/index.php"))
        self.assertTrue(allowed(content, "/index.php?x=1"))
        self.assertTrue(allowed(content, "/index.phps"))
        self.assertFalse(allowed(content, "/exact"))
        self.assertTrue(allowed(content, "/exact/more"))

    def test_dollar_inside_pattern_is_literal(self) -> None:
        content = "User-agent: *\nDisallow: /price$list\n"
        self.assertFalse(allowed(content, "/price$list/2"))
        self.assertTrue(allowed(content, "/price"))

    def test_regex_metacharacters_are_literal(self) -> None:
        content = "User-agent: *\nDisallow: /a.b+(c)\n"
        self.assertFalse(allowed(content, "/a.b+(c)"))
        self.assertTrue(allowed(content, "/aXb+(c)"))

    def test_matching_is_case_sensitive(self) -> None:
        content = "User-agent: *\nDisallow: /Private\n"
        self.assertFalse(allowed(content, "/Private"))
        self.assertTrue(allowed(content, "/private"))

    def test_percent_encoding_is_normalized(self) -> None:
        content = "User-agent: *\nDisallow: /café\nDisallow: /%7euser\n"
        self.assertFalse(allowed(content, "/caf%c3%a9/menu"))
        self.assertFalse(allowed(content, "/café"))
        self.assertFalse(allowed(content, "/%7Euser/home"))

    def test_robots_txt_is_always_allowed(self) -> None:
        content = "User-agent: *\nDisallow: /\n"
        self.assertTrue(allowed(content, "/robots.txt"))
        self.assertTrue(allowed(content, "/robots.txt?v=2"))
        self.assertFalse(allowed(content, "/robots.txt.bak"))

    def test_find_matching_rule_reports_deciding_rule(self) -> None:
        groups = parse_robots_txt("User-agent: *\nDisallow: /a\nAllow: /a/b\n")
        self.assertEqual(find_matching_rule(groups, "bot", "/a/b/c"), RobotsRule(3, True, "/a/b"))
        self.assertEqual(find_matching_rule(groups, "bot", "/a/x"), RobotsRule(2, False, "/a"))
        self.assertIsNone(find_matching_rule(groups, "bot", "/z"))

    def test_results_are_deterministic(self) -> None:
        content = "User-agent: *\nDisallow: /*x\nAllow: /a*\n"
        groups = parse_robots_txt(content)
        first = [is_allowed(groups, "bot", path) for path in ("/ax", "/bx", "/a", "/b")]
        for _ in range(3):
            self.assertEqual(
                [is_allowed(groups, "bot", path) for path in ("/ax", "/bx", "/a", "/b")], first
            )
        self.assertEqual(first, [True, False, True, True])


class TestInvalidInput(unittest.TestCase):
    GROUPS = parse_robots_txt("User-agent: *\nDisallow: /\n")

    def test_rejects_malformed_user_agent(self) -> None:
        for user_agent in ("", "Example Bot", "ExampleBot/1.0", "*", "bot1"):
            with self.subTest(user_agent=user_agent), self.assertRaises(ValueError):
                is_allowed(self.GROUPS, user_agent, "/")

    def test_rejects_non_string_user_agent(self) -> None:
        with self.assertRaises(TypeError):
            select_rules(self.GROUPS, None)  # type: ignore[arg-type]

    def test_rejects_relative_or_empty_path(self) -> None:
        for path in ("", "page", "https://example.com/page"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                is_allowed(self.GROUPS, "bot", path)

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            find_matching_rule(self.GROUPS, "bot", 42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
