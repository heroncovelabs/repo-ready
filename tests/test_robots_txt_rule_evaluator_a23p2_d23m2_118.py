import unittest

from repo_ready.robots_txt_rule_evaluator_a23p2_d23m2_118 import (
    RobotsDecision,
    RobotsGroup,
    RobotsRule,
    evaluate_robots,
    parse_robots_txt,
    rules_for,
)


def allowed(content: str, path: str, agent: str = "bot") -> bool:
    return evaluate_robots(content, agent, path).allowed


class TestParse(unittest.TestCase):
    def test_groups_consecutive_user_agents(self) -> None:
        content = "User-agent: a\nUser-agent: b\nDisallow: /x\nUser-agent: c\nAllow: /y\n"
        self.assertEqual(
            parse_robots_txt(content),
            (
                RobotsGroup(("a", "b"), (RobotsRule(3, False, "/x"),)),
                RobotsGroup(("c",), (RobotsRule(5, True, "/y"),)),
            ),
        )

    def test_comments_case_bom_and_line_endings(self) -> None:
        content = "\ufeff# top\r\nUSER-AGENT : a # who\r\n\r\ndisALLOW:/x#why\rAllow: /y"
        self.assertEqual(
            parse_robots_txt(content),
            (RobotsGroup(("a",), (RobotsRule(4, False, "/x"), RobotsRule(5, True, "/y"))),),
        )

    def test_unrelated_and_malformed_lines_do_not_split_a_group(self) -> None:
        content = "User-agent: a\nSitemap: https://e.test/s\nnonsense\nUser-agent: b\nDisallow: /\n"
        self.assertEqual(parse_robots_txt(content)[0].user_agents, ("a", "b"))

    def test_rules_before_first_user_agent_are_ignored(self) -> None:
        self.assertEqual(parse_robots_txt("Disallow: /\n"), ())

    def test_empty_rule_ends_the_user_agent_list(self) -> None:
        content = "User-agent: a\nDisallow:\nUser-agent: b\nDisallow: /\n"
        self.assertEqual(
            parse_robots_txt(content),
            (
                RobotsGroup(("a",), ()),
                RobotsGroup(("b",), (RobotsRule(4, False, "/"),)),
            ),
        )

    def test_empty_content(self) -> None:
        self.assertEqual(parse_robots_txt(""), ())


class TestAgentSelection(unittest.TestCase):
    CONTENT = (
        "User-agent: *\nDisallow: /all\n"
        "User-agent: Bot\nDisallow: /one\n"
        "User-agent: bot\nDisallow: /two\n"
    )

    def test_named_groups_are_merged_and_replace_wildcard(self) -> None:
        rules = rules_for(parse_robots_txt(self.CONTENT), "BOT")
        self.assertEqual([rule.pattern for rule in rules], ["/one", "/two"])

    def test_unknown_agent_uses_wildcard(self) -> None:
        self.assertFalse(allowed(self.CONTENT, "/all", "other"))
        self.assertTrue(allowed(self.CONTENT, "/one", "other"))

    def test_partial_token_does_not_match(self) -> None:
        self.assertTrue(allowed(self.CONTENT, "/one", "bo"))

    def test_named_group_without_rules_allows_everything(self) -> None:
        content = "User-agent: *\nDisallow: /\nUser-agent: bot\nDisallow:\n"
        self.assertTrue(allowed(content, "/x"))

    def test_no_applicable_group(self) -> None:
        content = "User-agent: a\nDisallow: /\n"
        self.assertEqual(evaluate_robots(content, "bot", "/x"), RobotsDecision(True, None))


class TestPrecedence(unittest.TestCase):
    def test_longest_match_wins_in_either_order(self) -> None:
        for body in ("Disallow: /a\nAllow: /a/b\n", "Allow: /a/b\nDisallow: /a\n"):
            content = "User-agent: *\n" + body
            self.assertTrue(allowed(content, "/a/b/c"), body)
            self.assertFalse(allowed(content, "/a/c"), body)

    def test_longer_disallow_beats_allow(self) -> None:
        content = "User-agent: *\nAllow: /a\nDisallow: /a/b\n"
        self.assertEqual(
            evaluate_robots(content, "bot", "/a/b"),
            RobotsDecision(False, RobotsRule(3, False, "/a/b")),
        )

    def test_allow_wins_a_tie(self) -> None:
        content = "User-agent: *\nDisallow: /a\nAllow: /a\n"
        self.assertEqual(evaluate_robots(content, "bot", "/a").rule, RobotsRule(3, True, "/a"))

    def test_first_of_identical_rules_is_reported(self) -> None:
        content = "User-agent: *\nDisallow: /a\nDisallow: /a\n"
        self.assertEqual(evaluate_robots(content, "bot", "/a").rule, RobotsRule(2, False, "/a"))

    def test_robots_txt_is_always_allowed(self) -> None:
        self.assertTrue(allowed("User-agent: *\nDisallow: /\n", "/robots.txt"))


class TestMatching(unittest.TestCase):
    def check(self, pattern: str, yes: tuple[str, ...], no: tuple[str, ...]) -> None:
        rule = RobotsRule(1, False, pattern)
        for path in yes:
            self.assertTrue(rule.matches(path), (pattern, path))
        for path in no:
            self.assertFalse(rule.matches(path), (pattern, path))

    def test_prefix_is_case_sensitive(self) -> None:
        self.check("/a", ("/a", "/ab", "/a/b"), ("/A", "/b/a"))

    def test_wildcard(self) -> None:
        self.check("/a*/c", ("/a/c", "/a/b/c", "/axx/cd"), ("/a", "/c"))
        self.check("*.php", ("/x.php", "/a/x.php?q=1"), ("/x.ph",))
        self.check("/a*b*c", ("/abc", "/a1b2c3"), ("/acb",))

    def test_end_anchor(self) -> None:
        self.check("/a$", ("/a",), ("/ab", "/a/"))
        self.check("/*.pdf$", ("/x.pdf", "/x.pdf.pdf"), ("/x.pdf?v=1",))
        self.check("/ab*b$", ("/abb", "/abxb"), ("/ab",))
        self.check("/a*$", ("/a", "/abc"), ("/b",))

    def test_dollar_inside_pattern_is_literal(self) -> None:
        self.check("/a$b", ("/a$b",), ("/a",))

    def test_empty_pattern_matches_nothing(self) -> None:
        self.check("", (), ("/",))

    def test_percent_encoding_is_normalized(self) -> None:
        self.check("/caf\u00e9", ("/caf%c3%a9", "/caf\u00e9"), ("/cafe",))
        self.check("/%7Eme", ("/~me",), ("/me",))
        self.check("/a%2fb", ("/a%2Fb",), ("/a/b",))

    def test_many_wildcards_on_non_matching_path(self) -> None:
        self.check("/" + "*a" * 50 + "b", (), ("/" + "a" * 2000,))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_arguments(self) -> None:
        for args in ((b"", "bot", "/"), ("", None, "/"), ("", "bot", None)):
            with self.assertRaises(TypeError):
                evaluate_robots(*args)

    def test_blank_user_agent(self) -> None:
        for agent in ("", "  "):
            with self.assertRaises(ValueError):
                evaluate_robots("", agent, "/")

    def test_path_must_be_absolute(self) -> None:
        for path in ("", "a/b", "https://e.test/a"):
            with self.assertRaises(ValueError):
                evaluate_robots("", "bot", path)


if __name__ == "__main__":
    unittest.main()
