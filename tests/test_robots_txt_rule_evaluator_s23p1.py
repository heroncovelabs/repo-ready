import unittest

from repo_ready.robots_txt_rule_evaluator_s23p1 import (
    Decision,
    Group,
    Rule,
    evaluate,
    is_allowed,
    parse_robots_txt,
    rules_for,
)


def allowed(text: str, path: str, user_agent: str = "examplebot") -> bool:
    return is_allowed(parse_robots_txt(text), user_agent, path)


class ParseRobotsTxtTests(unittest.TestCase):
    def test_parses_groups_in_file_order(self) -> None:
        text = (
            "User-agent: alpha\n"
            "Disallow: /private\n"
            "Allow: /private/ok\n"
            "\n"
            "User-agent: *\n"
            "Disallow: /tmp/\n"
        )
        self.assertEqual(
            parse_robots_txt(text),
            (
                Group(
                    ("alpha",),
                    (Rule(False, "/private"), Rule(True, "/private/ok")),
                ),
                Group(("*",), (Rule(False, "/tmp/"),)),
            ),
        )

    def test_consecutive_user_agents_share_a_group(self) -> None:
        text = "user-agent: A\nuser-agent: B\ndisallow: /x\n"
        self.assertEqual(
            parse_robots_txt(text), (Group(("a", "b"), (Rule(False, "/x"),)),)
        )

    def test_user_agent_after_rule_starts_new_group(self) -> None:
        text = "user-agent: a\ndisallow: /x\nuser-agent: b\ndisallow: /y\n"
        groups = parse_robots_txt(text)
        self.assertEqual([g.user_agents for g in groups], [("a",), ("b",)])

    def test_blank_lines_and_other_records_do_not_split_groups(self) -> None:
        text = (
            "user-agent: a\n"
            "\n"
            "crawl-delay: 5\n"
            "user-agent: b\n"
            "sitemap: https://example.com/sitemap.xml\n"
            "disallow: /x\n"
            "\n"
            "allow: /x/y\n"
        )
        self.assertEqual(
            parse_robots_txt(text),
            (Group(("a", "b"), (Rule(False, "/x"), Rule(True, "/x/y"))),),
        )

    def test_comments_whitespace_and_key_case(self) -> None:
        text = "# header\n  USER-AGENT :  Bot  # trailing\n\tDISALLOW:/a#b\n"
        self.assertEqual(parse_robots_txt(text), (Group(("bot",), (Rule(False, "/a"),)),))

    def test_line_endings_and_bom(self) -> None:
        text = chr(0xFEFF) + "user-agent: a\r\ndisallow: /x\rallow: /y\n"
        self.assertEqual(
            parse_robots_txt(text),
            (Group(("a",), (Rule(False, "/x"), Rule(True, "/y"))),),
        )

    def test_ignores_malformed_and_orphan_lines(self) -> None:
        text = (
            "disallow: /before-any-agent\n"
            "this line has no colon\n"
            "user-agent:\n"
            "user-agent: a\n"
            "disallow: relative/path\n"
            "disallow:\n"
            "allow: *.gif$\n"
        )
        self.assertEqual(parse_robots_txt(text), (Group(("a",), (Rule(True, "*.gif$"),)),))

    def test_group_without_rules_is_kept(self) -> None:
        self.assertEqual(parse_robots_txt("user-agent: a\n"), (Group(("a",), ()),))

    def test_empty_input(self) -> None:
        self.assertEqual(parse_robots_txt(""), ())
        self.assertEqual(parse_robots_txt("# only a comment\n\n"), ())

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"user-agent: *", 42, ["user-agent: *"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_robots_txt(bad)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        text = "user-agent: *\ndisallow: /a\nallow: /a/b\n"
        self.assertEqual(parse_robots_txt(text), parse_robots_txt(text))


class RulesForTests(unittest.TestCase):
    def setUp(self) -> None:
        self.groups = parse_robots_txt(
            "user-agent: alpha\ndisallow: /a\n"
            "user-agent: *\ndisallow: /star\n"
            "user-agent: Alpha\nallow: /b\n"
        )

    def test_merges_all_matching_groups_case_insensitively(self) -> None:
        self.assertEqual(
            rules_for(self.groups, "ALPHA"), (Rule(False, "/a"), Rule(True, "/b"))
        )

    def test_falls_back_to_star_group(self) -> None:
        self.assertEqual(rules_for(self.groups, "other-bot"), (Rule(False, "/star"),))

    def test_no_matching_group_and_no_star(self) -> None:
        groups = parse_robots_txt("user-agent: alpha\ndisallow: /\n")
        self.assertEqual(rules_for(groups, "beta"), ())
        self.assertEqual(rules_for((), "beta"), ())

    def test_token_is_not_a_prefix_match(self) -> None:
        groups = parse_robots_txt("user-agent: alpha\ndisallow: /\n")
        self.assertEqual(rules_for(groups, "alphabot"), ())

    def test_rejects_invalid_user_agent(self) -> None:
        for bad in ("", "*", "bot/2.1", "my bot", "bot1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rules_for(self.groups, bad)
        with self.assertRaises(TypeError):
            rules_for(self.groups, None)  # type: ignore[arg-type]

    def test_rejects_invalid_groups(self) -> None:
        for bad in (None, "user-agent: *", [Group(("*",), ()), "x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                rules_for(bad, "bot")  # type: ignore[arg-type]


class EvaluateTests(unittest.TestCase):
    def test_no_rules_allows_everything(self) -> None:
        self.assertTrue(allowed("", "/anything"))
        self.assertTrue(allowed("user-agent: *\ndisallow:\n", "/anything"))

    def test_disallow_prefix(self) -> None:
        text = "user-agent: *\ndisallow: /private\n"
        self.assertFalse(allowed(text, "/private"))
        self.assertFalse(allowed(text, "/private/page.html"))
        self.assertFalse(allowed(text, "/private-notes"))
        self.assertTrue(allowed(text, "/public"))
        self.assertTrue(allowed(text, "/"))

    def test_disallow_root_blocks_everything(self) -> None:
        self.assertFalse(allowed("user-agent: *\ndisallow: /\n", "/x/y?z=1"))

    def test_longest_match_wins_regardless_of_order(self) -> None:
        for text in (
            "user-agent: *\ndisallow: /shop\nallow: /shop/public\n",
            "user-agent: *\nallow: /shop/public\ndisallow: /shop\n",
        ):
            with self.subTest(text=text):
                self.assertTrue(allowed(text, "/shop/public/item"))
                self.assertFalse(allowed(text, "/shop/cart"))

    def test_longer_disallow_beats_shorter_allow(self) -> None:
        text = "user-agent: *\nallow: /\ndisallow: /admin\n"
        self.assertFalse(allowed(text, "/admin/users"))
        self.assertTrue(allowed(text, "/home"))

    def test_tie_prefers_allow(self) -> None:
        for text in (
            "user-agent: *\ndisallow: /page\nallow: /page\n",
            "user-agent: *\nallow: /page\ndisallow: /page\n",
        ):
            with self.subTest(text=text):
                decision = evaluate(parse_robots_txt(text), "bot", "/page")
                self.assertEqual(decision, Decision(True, Rule(True, "/page")))

    def test_wildcard(self) -> None:
        text = "user-agent: *\ndisallow: /*.php\nallow: /*/public/*\n"
        self.assertFalse(allowed(text, "/index.php"))
        self.assertFalse(allowed(text, "/dir/page.php?x=1"))
        self.assertTrue(allowed(text, "/index.html"))
        self.assertTrue(allowed(text, "/a/public/b"))

    def test_leading_star_pattern(self) -> None:
        text = "user-agent: *\ndisallow: *private\n"
        self.assertFalse(allowed(text, "/my/private/page"))
        self.assertTrue(allowed(text, "/my/public/page"))

    def test_end_anchor(self) -> None:
        text = "user-agent: *\ndisallow: /*.gif$\n"
        self.assertFalse(allowed(text, "/images/cat.gif"))
        self.assertTrue(allowed(text, "/images/cat.gif?size=2"))
        self.assertTrue(allowed(text, "/images/cat.gifs"))

    def test_exact_path_anchor(self) -> None:
        text = "user-agent: *\ndisallow: /$\n"
        self.assertFalse(allowed(text, "/"))
        self.assertTrue(allowed(text, "/page"))

    def test_dollar_inside_pattern_is_literal(self) -> None:
        text = "user-agent: *\ndisallow: /a$b\n"
        self.assertFalse(allowed(text, "/a$b/c"))
        self.assertTrue(allowed(text, "/a"))

    def test_regex_metacharacters_are_literal(self) -> None:
        text = "user-agent: *\ndisallow: /a.b+(c)?\n"
        self.assertFalse(allowed(text, "/a.b+(c)?d"))
        self.assertTrue(allowed(text, "/aXb+(c)?d"))

    def test_matching_is_case_sensitive(self) -> None:
        text = "user-agent: *\ndisallow: /Private\n"
        self.assertFalse(allowed(text, "/Private"))
        self.assertTrue(allowed(text, "/private"))

    def test_specific_group_overrides_star(self) -> None:
        text = (
            "user-agent: *\ndisallow: /\n"
            "user-agent: goodbot\ndisallow: /secret\n"
        )
        self.assertTrue(allowed(text, "/page", "GoodBot"))
        self.assertFalse(allowed(text, "/secret", "goodbot"))
        self.assertFalse(allowed(text, "/page", "otherbot"))

    def test_robots_txt_is_always_allowed(self) -> None:
        groups = parse_robots_txt("user-agent: *\ndisallow: /\n")
        self.assertEqual(evaluate(groups, "bot", "/robots.txt"), Decision(True, None))
        self.assertFalse(is_allowed(groups, "bot", "/robots.txt.bak"))

    def test_decision_reports_deciding_rule(self) -> None:
        groups = parse_robots_txt("user-agent: *\ndisallow: /a\nallow: /a/b\n")
        self.assertEqual(evaluate(groups, "bot", "/a/x"), Decision(False, Rule(False, "/a")))
        self.assertEqual(evaluate(groups, "bot", "/a/b"), Decision(True, Rule(True, "/a/b")))
        self.assertEqual(evaluate(groups, "bot", "/z"), Decision(True, None))

    def test_accepts_hand_built_groups(self) -> None:
        groups = [Group(("bot",), (Rule(False, "/x"),))]
        self.assertFalse(is_allowed(groups, "bot", "/x"))

    def test_rejects_invalid_path(self) -> None:
        groups = parse_robots_txt("user-agent: *\ndisallow: /\n")
        for bad in ("", "page", "http://example.com/", "/a b", "/a\nb", "/a\x00"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(groups, "bot", bad)
        with self.assertRaises(TypeError):
            evaluate(groups, "bot", None)  # type: ignore[arg-type]

    def test_rejects_invalid_user_agent_and_groups(self) -> None:
        with self.assertRaises(ValueError):
            is_allowed((), "bad agent", "/")
        with self.assertRaises(TypeError):
            is_allowed("user-agent: *", "bot", "/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
