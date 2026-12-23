import unittest

from repo_ready.robots_txt_rule_evaluator_a23p1_d23m2_129 import (
    RobotsDecision,
    RobotsGroup,
    RobotsRule,
    evaluate,
    parse_robots_txt,
    rules_for,
)


def allowed(content: str, path: str, agent: str = "bot") -> bool:
    return evaluate(parse_robots_txt(content), agent, path).allowed


class TestParse(unittest.TestCase):
    def test_groups_agents_rules_and_line_numbers(self) -> None:
        content = (
            "# header\n"
            "User-Agent: a\n"
            "user-agent: b  # trailing\n"
            "DISALLOW: /x\n"
            "\n"
            "Sitemap: https://example.com/s.xml\n"
            "Allow:/x/y\n"
            "User-agent: c\n"
            "Disallow:\n"
        )
        self.assertEqual(
            parse_robots_txt(content),
            (
                RobotsGroup(
                    ("a", "b"),
                    (RobotsRule(4, False, "/x"), RobotsRule(7, True, "/x/y")),
                ),
                RobotsGroup(("c",), (RobotsRule(9, False, ""),)),
            ),
        )

    def test_bom_and_mixed_newlines(self) -> None:
        groups = parse_robots_txt("\ufeffUser-agent: *\r\nDisallow: /a\rAllow: /b")
        self.assertEqual(
            groups,
            (RobotsGroup(("*",), (RobotsRule(2, False, "/a"), RobotsRule(3, True, "/b"))),),
        )

    def test_ignores_malformed_lines_and_orphan_rules(self) -> None:
        content = "Disallow: /\nnonsense\nUser-agent:\nUser-agent: a\n"
        self.assertEqual(parse_robots_txt(content), (RobotsGroup(("a",), ()),))

    def test_empty_content(self) -> None:
        self.assertEqual(parse_robots_txt(""), ())

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_robots_txt(b"User-agent: *")  # type: ignore[arg-type]


class TestGroupSelection(unittest.TestCase):
    CONTENT = (
        "User-agent: *\nDisallow: /star\n"
        "User-agent: Bot\nDisallow: /one\n"
        "User-agent: other\nDisallow: /other\n"
        "User-agent: BOT\nDisallow: /two\n"
    )

    def test_named_groups_are_combined_case_insensitively(self) -> None:
        rules = rules_for(parse_robots_txt(self.CONTENT), "bot")
        self.assertEqual([rule.pattern for rule in rules], ["/one", "/two"])
        self.assertTrue(allowed(self.CONTENT, "/star"))

    def test_falls_back_to_star(self) -> None:
        self.assertFalse(allowed(self.CONTENT, "/star", "unknown"))
        self.assertTrue(allowed(self.CONTENT, "/one", "unknown"))

    def test_partial_name_does_not_match(self) -> None:
        self.assertTrue(allowed(self.CONTENT, "/one", "bo"))

    def test_named_group_without_rules_overrides_star(self) -> None:
        content = "User-agent: *\nDisallow: /\nUser-agent: bot\n"
        self.assertTrue(allowed(content, "/a"))

    def test_no_applicable_group_allows(self) -> None:
        groups = parse_robots_txt("User-agent: x\nDisallow: /\n")
        self.assertEqual(evaluate(groups, "bot", "/a"), RobotsDecision(True, None))


class TestPrecedence(unittest.TestCase):
    def test_longest_match_wins_regardless_of_order(self) -> None:
        for content in (
            "User-agent: *\nAllow: /a/b\nDisallow: /a\n",
            "User-agent: *\nDisallow: /a\nAllow: /a/b\n",
        ):
            self.assertTrue(allowed(content, "/a/b/c"))
            self.assertFalse(allowed(content, "/a/c"))

    def test_longer_disallow_beats_allow(self) -> None:
        self.assertFalse(allowed("User-agent: *\nAllow: /a\nDisallow: /a/b\n", "/a/b"))

    def test_allow_wins_tie(self) -> None:
        groups = parse_robots_txt("User-agent: *\nDisallow: /a\nAllow: /a\n")
        self.assertEqual(
            evaluate(groups, "bot", "/a"),
            RobotsDecision(True, RobotsRule(3, True, "/a")),
        )

    def test_earliest_line_reported_for_duplicates(self) -> None:
        groups = parse_robots_txt("User-agent: *\nDisallow: /a\nDisallow: /a\n")
        decision = evaluate(groups, "bot", "/a")
        self.assertEqual(decision, RobotsDecision(False, RobotsRule(2, False, "/a")))

    def test_empty_disallow_allows_everything(self) -> None:
        self.assertTrue(allowed("User-agent: *\nDisallow:\n", "/a"))


class TestMatching(unittest.TestCase):
    def check(self, pattern: str, hits: tuple[str, ...], misses: tuple[str, ...]) -> None:
        rule = RobotsRule(1, False, pattern)
        for path in hits:
            self.assertTrue(rule.matches(path), (pattern, path))
        for path in misses:
            self.assertFalse(rule.matches(path), (pattern, path))

    def test_prefix_is_case_sensitive(self) -> None:
        self.check("/Ab", ("/Ab", "/Abc", "/Ab/c"), ("/ab", "/x/Ab", "/A"))

    def test_wildcard(self) -> None:
        self.check("/a*/c", ("/a/c", "/axx/y/c", "/a/cd"), ("/a", "/b/c"))

    def test_end_anchor(self) -> None:
        self.check("/a$", ("/a",), ("/ab", "/a/"))

    def test_wildcard_with_end_anchor(self) -> None:
        self.check("/*.php$", ("/i.php", "/d/i.php", "/a.php.php"), ("/i.php?x=1", "/php"))

    def test_pieces_must_not_overlap(self) -> None:
        self.check("/ab*b$", ("/abb", "/abxb"), ("/ab",))
        self.check("/*aa*aa", ("/aaaa",), ("/aaa",))

    def test_trailing_wildcard_and_literal_specials(self) -> None:
        self.check("/a*", ("/a", "/abc"), ("/b",))
        self.check("/a.?$b", ("/a.?$b",), ("/axxb",))

    def test_empty_pattern_matches_nothing(self) -> None:
        self.check("", (), ("/", ""))


class TestInvalidInput(unittest.TestCase):
    def test_path_must_start_with_slash(self) -> None:
        for path in ("", "a", "https://example.com/a"):
            with self.assertRaises(ValueError):
                evaluate((), "bot", path)

    def test_blank_user_agent(self) -> None:
        for agent in ("", "  "):
            with self.assertRaises(ValueError):
                evaluate((), agent, "/")

    def test_non_string_arguments(self) -> None:
        with self.assertRaises(TypeError):
            evaluate((), None, "/")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate((), "bot", None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
