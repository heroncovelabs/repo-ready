import pytest

from repo_ready.robots_txt_rule_evaluator_m23p1 import (
    RobotsDecision,
    RobotsGroup,
    RobotsRule,
    evaluate,
    is_allowed,
    parse_robots_txt,
    rule_matches,
    select_rules,
)

SAMPLE = """\
# Example robots.txt
User-agent: Googlebot
User-agent: bingbot
Disallow: /private/
Allow: /private/public-page.html

User-agent: *
Disallow: /
Allow: /public/
Sitemap: https://example.com/sitemap.xml
"""


# --- parsing -----------------------------------------------------------------


def test_parse_groups_and_rules() -> None:
    assert parse_robots_txt(SAMPLE) == (
        RobotsGroup(
            ("googlebot", "bingbot"),
            (
                RobotsRule(allow=False, pattern="/private/"),
                RobotsRule(allow=True, pattern="/private/public-page.html"),
            ),
        ),
        RobotsGroup(
            ("*",),
            (RobotsRule(allow=False, pattern="/"), RobotsRule(allow=True, pattern="/public/")),
        ),
    )


def test_parse_empty_and_comment_only() -> None:
    assert parse_robots_txt("") == ()
    assert parse_robots_txt("# nothing here\n\n   \n") == ()


def test_parse_case_insensitive_fields_and_inline_comments() -> None:
    text = "USER-AGENT: FooBot # the foo crawler\nDISALLOW: /a # secret\nallow:/b\n"
    assert parse_robots_txt(text) == (
        RobotsGroup(("foobot",), (RobotsRule(False, "/a"), RobotsRule(True, "/b"))),
    )


def test_parse_handles_crlf_line_endings() -> None:
    text = "User-agent: *\r\nDisallow: /x\r\n"
    assert parse_robots_txt(text) == (RobotsGroup(("*",), (RobotsRule(False, "/x"),)),)


def test_parse_user_agent_after_rule_starts_new_group() -> None:
    text = "User-agent: a\nDisallow: /1\nUser-agent: b\nDisallow: /2\n"
    assert parse_robots_txt(text) == (
        RobotsGroup(("a",), (RobotsRule(False, "/1"),)),
        RobotsGroup(("b",), (RobotsRule(False, "/2"),)),
    )


def test_parse_group_without_rules_is_kept() -> None:
    assert parse_robots_txt("User-agent: lonely\n") == (RobotsGroup(("lonely",), ()),)


def test_parse_ignores_rules_before_any_user_agent() -> None:
    text = "Disallow: /orphan\nUser-agent: *\nDisallow: /x\n"
    assert parse_robots_txt(text) == (RobotsGroup(("*",), (RobotsRule(False, "/x"),)),)


def test_parse_ignores_unknown_and_malformed_lines() -> None:
    text = (
        "User-agent: *\n"
        "Crawl-delay: 10\n"
        "this line has no colon\n"
        "Sitemap: https://example.com/s.xml\n"
        "Disallow: /x\n"
    )
    assert parse_robots_txt(text) == (RobotsGroup(("*",), (RobotsRule(False, "/x"),)),)


def test_parse_unknown_field_does_not_split_group() -> None:
    text = "User-agent: a\nCrawl-delay: 5\nUser-agent: b\nDisallow: /x\n"
    assert parse_robots_txt(text) == (RobotsGroup(("a", "b"), (RobotsRule(False, "/x"),)),)


def test_parse_skips_empty_and_non_path_rule_values() -> None:
    text = "User-agent: *\nDisallow:\nDisallow: relative\nAllow: *.css\n"
    assert parse_robots_txt(text) == (RobotsGroup(("*",), (RobotsRule(True, "*.css"),)),)


def test_parse_empty_user_agent_value_is_ignored() -> None:
    text = "User-agent:\nUser-agent: a\nDisallow: /x\n"
    assert parse_robots_txt(text) == (RobotsGroup(("a",), (RobotsRule(False, "/x"),)),)


def test_parse_is_deterministic() -> None:
    assert parse_robots_txt(SAMPLE) == parse_robots_txt(SAMPLE)


@pytest.mark.parametrize("bad", [None, b"User-agent: *", 42, ["User-agent: *"]])
def test_parse_rejects_non_string(bad: object) -> None:
    with pytest.raises(TypeError):
        parse_robots_txt(bad)  # type: ignore[arg-type]


# --- group selection ---------------------------------------------------------


def test_select_rules_exact_agent_case_insensitive_with_version() -> None:
    groups = parse_robots_txt(SAMPLE)
    assert select_rules(groups, "GoogleBot/2.1") == groups[0].rules
    assert select_rules(groups, "bingbot") == groups[0].rules


def test_select_rules_falls_back_to_wildcard() -> None:
    groups = parse_robots_txt(SAMPLE)
    assert select_rules(groups, "OtherBot") == groups[1].rules


def test_select_rules_no_matching_group() -> None:
    groups = parse_robots_txt("User-agent: a\nDisallow: /\n")
    assert select_rules(groups, "b") == ()


def test_select_rules_merges_duplicate_groups_in_order() -> None:
    text = "User-agent: a\nDisallow: /1\n\nUser-agent: *\nDisallow: /w\n\nUser-agent: A\nAllow: /2\n"
    assert select_rules(parse_robots_txt(text), "a") == (
        RobotsRule(False, "/1"),
        RobotsRule(True, "/2"),
    )


def test_select_rules_specific_group_overrides_wildcard_entirely() -> None:
    text = "User-agent: *\nDisallow: /\n\nUser-agent: a\nDisallow: /only\n"
    assert is_allowed(text, "a", "/anything") is True
    assert is_allowed(text, "other", "/anything") is False


@pytest.mark.parametrize("bad", ["", "   ", "bot 1.0", "bot!", "/2.1", "*"])
def test_select_rules_rejects_invalid_user_agent(bad: str) -> None:
    with pytest.raises(ValueError):
        select_rules((), bad)


def test_select_rules_rejects_non_string_user_agent() -> None:
    with pytest.raises(TypeError):
        select_rules((), None)  # type: ignore[arg-type]


# --- pattern matching --------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("/", "/anything", True),
        ("/fish", "/fish", True),
        ("/fish", "/fish.html", True),
        ("/fish", "/fishheads/yummy.html", True),
        ("/fish", "/Fish.asp", False),
        ("/fish", "/catfish", False),
        ("/fish/", "/fish", False),
        ("/fish*", "/fishheads", True),
        ("/*.php", "/index.php", True),
        ("/*.php", "/folder/filename.php?parameters", True),
        ("/*.php", "/windows.PHP", False),
        ("/*.php$", "/filename.php", True),
        ("/*.php$", "/filename.php?parameters", False),
        ("/*.php$", "/filename.php/", False),
        ("/fish*.php", "/fishheads/catfish.php?p=1", True),
        ("/fish*.php", "/Fish.PHP", False),
        ("*.css", "/style/site.css", True),
        ("/a**b", "/axxb", True),
        ("/$", "/", True),
        ("/$", "/x", False),
        ("/a.b+c", "/a.b+c", True),
        ("/a.b+c", "/axb+c", False),
        ("/q?x=1", "/q?x=1&y=2", True),
    ],
)
def test_rule_matches(pattern: str, path: str, expected: bool) -> None:
    assert rule_matches(pattern, path) is expected


def test_rule_matches_rejects_non_string_pattern() -> None:
    with pytest.raises(TypeError):
        rule_matches(None, "/")  # type: ignore[arg-type]


# --- evaluation --------------------------------------------------------------


@pytest.mark.parametrize(
    ("agent", "path", "expected"),
    [
        ("Googlebot", "/", True),
        ("Googlebot", "/private/", False),
        ("Googlebot", "/private/secret.html", False),
        ("Googlebot", "/private/public-page.html", True),
        ("bingbot/1.0", "/private/x", False),
        ("OtherBot", "/", False),
        ("OtherBot", "/public/page", True),
        ("OtherBot", "/publicity", False),
    ],
)
def test_is_allowed_sample(agent: str, path: str, expected: bool) -> None:
    assert is_allowed(SAMPLE, agent, path) is expected


def test_longest_match_wins_regardless_of_order() -> None:
    longer_disallow_first = "User-agent: *\nDisallow: /folder/page\nAllow: /folder\n"
    longer_disallow_last = "User-agent: *\nAllow: /folder\nDisallow: /folder/page\n"
    for text in (longer_disallow_first, longer_disallow_last):
        assert evaluate(text, "bot", "/folder/page.html") == RobotsDecision(
            allowed=False, rule=RobotsRule(False, "/folder/page")
        )
        assert evaluate(text, "bot", "/folder/other") == RobotsDecision(
            allowed=True, rule=RobotsRule(True, "/folder")
        )


def test_tie_prefers_allow() -> None:
    for text in (
        "User-agent: *\nDisallow: /page\nAllow: /page\n",
        "User-agent: *\nAllow: /page\nDisallow: /page\n",
    ):
        assert evaluate(text, "bot", "/page") == RobotsDecision(True, RobotsRule(True, "/page"))


def test_wildcard_pattern_length_counts_characters() -> None:
    text = "User-agent: *\nAllow: /$\nDisallow: /\n"
    assert is_allowed(text, "bot", "/") is True
    assert is_allowed(text, "bot", "/page") is False

    text = "User-agent: *\nAllow: /*.html\nDisallow: /dir/\n"
    assert evaluate(text, "bot", "/dir/a.html").rule == RobotsRule(True, "/*.html")


def test_no_matching_rule_allows() -> None:
    text = "User-agent: *\nDisallow: /blocked\n"
    assert evaluate(text, "bot", "/open") == RobotsDecision(allowed=True, rule=None)


def test_empty_robots_allows_everything() -> None:
    assert evaluate("", "bot", "/anything") == RobotsDecision(allowed=True, rule=None)


def test_empty_disallow_allows_everything() -> None:
    assert is_allowed("User-agent: *\nDisallow:\n", "bot", "/x") is True


def test_robots_txt_is_always_allowed() -> None:
    text = "User-agent: *\nDisallow: /\n"
    assert evaluate(text, "bot", "/robots.txt") == RobotsDecision(allowed=True, rule=None)
    assert is_allowed(text, "bot", "/robots.txt?x") is False


def test_evaluate_accepts_parsed_groups() -> None:
    groups = parse_robots_txt(SAMPLE)
    assert evaluate(groups, "Googlebot", "/private/a") == evaluate(SAMPLE, "Googlebot", "/private/a")
    assert evaluate((), "bot", "/x") == RobotsDecision(True, None)


@pytest.mark.parametrize("bad", ["", "page", "https://example.com/"])
def test_evaluate_rejects_relative_path(bad: str) -> None:
    with pytest.raises(ValueError):
        evaluate(SAMPLE, "bot", bad)


def test_evaluate_rejects_non_string_path() -> None:
    with pytest.raises(TypeError):
        evaluate(SAMPLE, "bot", None)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 1, [RobotsGroup(("*",), ())], ("not a group",)])
def test_evaluate_rejects_invalid_robots(bad: object) -> None:
    with pytest.raises(TypeError):
        evaluate(bad, "bot", "/")  # type: ignore[arg-type]


def test_evaluate_rejects_invalid_user_agent() -> None:
    with pytest.raises(ValueError):
        evaluate(SAMPLE, "bad agent", "/")
