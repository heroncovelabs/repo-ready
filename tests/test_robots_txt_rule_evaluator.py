import textwrap
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.robots_txt_rule_evaluator import (
    RobotsDecision,
    RobotsGroup,
    RobotsRule,
    evaluate,
    is_allowed,
    parse_robots_txt,
)


def robots(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


SAMPLE = robots(
    """
    # Example robots.txt
    User-agent: Googlebot
    User-agent: bingbot
    Disallow: /private/
    Allow: /private/public.html

    User-agent: *
    Disallow: /tmp/  # scratch space
    Sitemap: https://example.com/sitemap.xml
    """
)


class TestParse(unittest.TestCase):
    def test_groups_and_rules_in_file_order(self) -> None:
        groups = parse_robots_txt(SAMPLE)
        self.assertEqual(
            groups,
            (
                RobotsGroup(
                    ("googlebot", "bingbot"),
                    (
                        RobotsRule(allow=False, path="/private/", line=4),
                        RobotsRule(allow=True, path="/private/public.html", line=5),
                    ),
                ),
                RobotsGroup(("*",), (RobotsRule(allow=False, path="/tmp/", line=8),)),
            ),
        )

    def test_keys_are_case_insensitive_and_whitespace_tolerant(self) -> None:
        groups = parse_robots_txt("USER-AGENT :  Foo\n  DISALLOW:/a  \nallow :/a/b\n")
        self.assertEqual(groups[0].user_agents, ("foo",))
        self.assertEqual(
            groups[0].rules,
            (RobotsRule(False, "/a", 2), RobotsRule(True, "/a/b", 3)),
        )

    def test_crlf_line_endings(self) -> None:
        groups = parse_robots_txt("User-agent: *\r\nDisallow: /x\r\n")
        self.assertEqual(groups, (RobotsGroup(("*",), (RobotsRule(False, "/x", 2),)),))

    def test_user_agent_after_rules_starts_new_group(self) -> None:
        groups = parse_robots_txt("User-agent: a\nDisallow: /a\nUser-agent: b\nDisallow: /b\n")
        self.assertEqual([g.user_agents for g in groups], [("a",), ("b",)])

    def test_unknown_directives_do_not_end_group(self) -> None:
        groups = parse_robots_txt("User-agent: a\nCrawl-delay: 5\nUser-agent: b\nDisallow: /x\n")
        self.assertEqual(groups, (RobotsGroup(("a", "b"), (RobotsRule(False, "/x", 4),)),))

    def test_rules_before_any_user_agent_are_ignored(self) -> None:
        groups = parse_robots_txt("Disallow: /orphan\nUser-agent: *\nDisallow: /x\n")
        self.assertEqual(groups, (RobotsGroup(("*",), (RobotsRule(False, "/x", 3),)),))

    def test_empty_values_and_malformed_lines_are_dropped(self) -> None:
        text = "User-agent: *\nDisallow:\nAllow:\nthis line has no colon\n# comment only\n"
        self.assertEqual(parse_robots_txt(text), (RobotsGroup(("*",), ()),))

    def test_empty_user_agent_value_is_ignored(self) -> None:
        self.assertEqual(parse_robots_txt("User-agent:\nDisallow: /\n"), ())

    def test_empty_input(self) -> None:
        self.assertEqual(parse_robots_txt(""), ())

    def test_parse_is_deterministic(self) -> None:
        self.assertEqual(parse_robots_txt(SAMPLE), parse_robots_txt(SAMPLE))

    def test_non_string_input_raises_type_error(self) -> None:
        for bad in (None, b"User-agent: *", 42, ["User-agent: *"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_robots_txt(bad)  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        rule = RobotsRule(False, "/x", 1)
        with self.assertRaises(FrozenInstanceError):
            rule.path = "/y"  # type: ignore[misc]


class TestGroupSelection(unittest.TestCase):
    def test_specific_group_beats_wildcard(self) -> None:
        self.assertTrue(is_allowed(SAMPLE, "Googlebot", "/tmp/file"))
        self.assertFalse(is_allowed(SAMPLE, "Googlebot", "/private/x"))

    def test_falls_back_to_wildcard_group(self) -> None:
        self.assertFalse(is_allowed(SAMPLE, "OtherBot", "/tmp/file"))
        self.assertTrue(is_allowed(SAMPLE, "OtherBot", "/private/x"))

    def test_user_agent_is_case_insensitive_and_uses_product_token(self) -> None:
        self.assertFalse(is_allowed(SAMPLE, "GOOGLEBOT", "/private/x"))
        self.assertFalse(is_allowed(SAMPLE, "Googlebot/2.1 (+http://www.google.com/bot.html)", "/private/x"))
        self.assertFalse(is_allowed(SAMPLE, "  bingbot  ", "/private/x"))

    def test_versioned_user_agent_line_matches_token(self) -> None:
        text = "User-agent: Googlebot/1.2\nDisallow: /\n"
        self.assertFalse(is_allowed(text, "googlebot", "/page"))

    def test_token_must_match_exactly_not_by_prefix(self) -> None:
        text = "User-agent: googlebot-news\nDisallow: /\n"
        self.assertTrue(is_allowed(text, "googlebot", "/page"))
        self.assertFalse(is_allowed(text, "googlebot-news", "/page"))

    def test_groups_for_same_agent_are_merged(self) -> None:
        text = "User-agent: a\nDisallow: /one\n\nUser-agent: b\nDisallow: /b\n\nUser-agent: a\nDisallow: /two\n"
        self.assertFalse(is_allowed(text, "a", "/one"))
        self.assertFalse(is_allowed(text, "a", "/two"))
        self.assertTrue(is_allowed(text, "a", "/b"))

    def test_matching_group_without_rules_allows_everything(self) -> None:
        text = "User-agent: a\nDisallow:\n\nUser-agent: *\nDisallow: /\n"
        self.assertTrue(is_allowed(text, "a", "/anything"))
        self.assertFalse(is_allowed(text, "b", "/anything"))

    def test_no_matching_group_and_no_wildcard_allows(self) -> None:
        text = "User-agent: a\nDisallow: /\n"
        self.assertEqual(evaluate(text, "b", "/x"), RobotsDecision(allowed=True, rule=None))

    def test_empty_robots_allows_everything(self) -> None:
        self.assertTrue(is_allowed("", "bot", "/"))


class TestPathMatching(unittest.TestCase):
    def check(self, text: str, cases: dict) -> None:
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertIs(is_allowed(text, "bot", path), expected)

    def test_prefix_matching(self) -> None:
        self.check(
            "User-agent: *\nDisallow: /fish\n",
            {"/fish": False, "/fish.html": False, "/fish/salmon": False, "/Fish": True, "/catfish": True},
        )

    def test_disallow_root_blocks_everything(self) -> None:
        self.check("User-agent: *\nDisallow: /\n", {"/": False, "/a/b?c=d": False})

    def test_wildcard(self) -> None:
        self.check(
            "User-agent: *\nDisallow: /*.php\n",
            {"/index.php": False, "/a/b.php?x=1": False, "/php": True, "/index.html": True},
        )

    def test_end_anchor(self) -> None:
        self.check(
            "User-agent: *\nDisallow: /*.php$\n",
            {"/index.php": False, "/index.php?x=1": True, "/index.phps": True},
        )

    def test_dollar_in_middle_is_literal(self) -> None:
        self.check("User-agent: *\nDisallow: /a$b\n", {"/a$b": False, "/a": True})

    def test_regex_metacharacters_are_literal(self) -> None:
        self.check(
            "User-agent: *\nDisallow: /a.b+(c)?\n",
            {"/a.b+(c)?": False, "/axb+(c)?": True, "/a.bb(c)": True},
        )

    def test_longest_match_wins(self) -> None:
        text = "User-agent: *\nDisallow: /folder/\nAllow: /folder/page\nDisallow: /folder/page/secret\n"
        self.check(
            text,
            {"/folder/x": False, "/folder/page": True, "/folder/page/secret/1": False, "/other": True},
        )

    def test_longest_match_wins_regardless_of_order(self) -> None:
        text = "User-agent: *\nAllow: /p\nDisallow: /\n"
        self.check(text, {"/page": True, "/x": False})
        decision = evaluate(text, "bot", "/page")
        self.assertEqual(decision.rule, RobotsRule(True, "/p", 2))

    def test_tie_prefers_allow(self) -> None:
        for text in (
            "User-agent: *\nAllow: /page\nDisallow: /page\n",
            "User-agent: *\nDisallow: /page\nAllow: /page\n",
            "User-agent: *\nDisallow: /pag*\nAllow: /page\n",
        ):
            with self.subTest(text=text):
                decision = evaluate(text, "bot", "/page")
                self.assertTrue(decision.allowed)
                self.assertTrue(decision.rule is not None and decision.rule.allow)

    def test_wildcard_length_counts_toward_precedence(self) -> None:
        text = "User-agent: *\nAllow: /a\nDisallow: /*a*\n"
        self.check(text, {"/a": False})

    def test_no_matching_rule_allows(self) -> None:
        self.assertEqual(
            evaluate("User-agent: *\nDisallow: /x\n", "bot", "/y"),
            RobotsDecision(allowed=True, rule=None),
        )

    def test_decision_reports_winning_rule(self) -> None:
        decision = evaluate(SAMPLE, "bingbot", "/private/public.html")
        self.assertEqual(decision, RobotsDecision(True, RobotsRule(True, "/private/public.html", 5)))

    def test_accepts_pre_parsed_groups(self) -> None:
        groups = parse_robots_txt(SAMPLE)
        self.assertEqual(evaluate(groups, "Googlebot", "/private/a"), evaluate(SAMPLE, "Googlebot", "/private/a"))
        self.assertFalse(is_allowed(list(groups), "OtherBot", "/tmp/"))

    def test_rule_matches_method(self) -> None:
        rule = RobotsRule(False, "/a*z$", 1)
        self.assertTrue(rule.matches("/abcz"))
        self.assertFalse(rule.matches("/abcz/"))


class TestInvalidArguments(unittest.TestCase):
    def test_non_string_user_agent(self) -> None:
        for bad in (None, 1, b"bot"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluate(SAMPLE, bad, "/")  # type: ignore[arg-type]

    def test_invalid_user_agent_token(self) -> None:
        for bad in ("", "   ", "*", "/2.1", "bot1", "bad.bot"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(SAMPLE, bad, "/")

    def test_non_string_path(self) -> None:
        for bad in (None, 1, b"/"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluate(SAMPLE, "bot", bad)  # type: ignore[arg-type]

    def test_path_must_start_with_slash(self) -> None:
        for bad in ("", "page", "https://example.com/page"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                is_allowed(SAMPLE, "bot", bad)

    def test_non_string_robots(self) -> None:
        with self.assertRaises(TypeError):
            evaluate(None, "bot", "/")  # type: ignore[arg-type]

    def test_groups_must_be_robots_groups(self) -> None:
        with self.assertRaises(TypeError):
            evaluate([("*", ())], "bot", "/")  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
