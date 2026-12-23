import pytest

from repo_ready.glob_ignore_rule_matcher_a23p1 import (
    IgnoreDecision,
    IgnoreRule,
    IgnoreRuleError,
    filter_paths,
    is_ignored,
    match_path,
    parse_rule,
    parse_rules,
)


def ignored(text: str, path: str, *, is_dir: bool = False) -> bool:
    return is_ignored(path, parse_rules(text), is_dir=is_dir)


# --- parsing -----------------------------------------------------------------


@pytest.mark.parametrize("line", ["", "   ", "# comment", "#", "\n", "# trailing newline\n"])
def test_blank_and_comment_lines_are_skipped(line: str) -> None:
    assert parse_rule(line) is None


def test_parse_rule_flags() -> None:
    rule = parse_rule("!/build/out/", 7)
    assert isinstance(rule, IgnoreRule)
    assert rule.source == "!/build/out/"
    assert rule.pattern == "build/out"
    assert rule.negated is True
    assert rule.directory_only is True
    assert rule.anchored is True
    assert rule.line_number == 7


def test_parse_rule_plain_name_is_unanchored() -> None:
    rule = parse_rule("*.log")
    assert rule is not None
    assert (rule.negated, rule.directory_only, rule.anchored) == (False, False, False)
    assert rule.line_number == 0


def test_trailing_slash_alone_does_not_anchor() -> None:
    rule = parse_rule("cache/")
    assert rule is not None
    assert rule.directory_only is True
    assert rule.anchored is False


def test_escaped_hash_and_bang_are_literal() -> None:
    hash_rule = parse_rule("\\#notes")
    bang_rule = parse_rule("\\!important")
    assert hash_rule is not None and hash_rule.pattern == "#notes"
    assert bang_rule is not None and bang_rule.pattern == "!important"
    assert bang_rule.negated is False
    assert is_ignored("#notes", [hash_rule])
    assert is_ignored("!important", [bang_rule])


def test_trailing_spaces_trimmed_unless_escaped() -> None:
    rules = parse_rules(["foo   ", "bar\\ "])
    assert [rule.pattern for rule in rules] == ["foo", "bar\\ "]
    assert is_ignored("foo", rules)
    assert is_ignored("bar ", rules)
    assert not is_ignored("bar", rules)


def test_line_endings_are_stripped() -> None:
    rule = parse_rule("dist\r\n")
    assert rule is not None and rule.source == "dist"


def test_parse_rules_from_text_keeps_order_and_line_numbers() -> None:
    rules = parse_rules("# header\n*.pyc\n\n!keep.pyc\nbuild/\n")
    assert [(rule.line_number, rule.source) for rule in rules] == [
        (2, "*.pyc"),
        (4, "!keep.pyc"),
        (5, "build/"),
    ]


def test_parse_rules_accepts_iterables() -> None:
    assert parse_rules(iter(["a", "# c", "b"])) == parse_rules("a\n# c\nb")


def test_parse_rules_is_deterministic() -> None:
    text = "*.log\n!/keep.log\nnode_modules/\n"
    assert parse_rules(text) == parse_rules(text)


# --- matching: basics ----------------------------------------------------------


def test_no_rules_ignores_nothing() -> None:
    decision = match_path("src/app.py", [])
    assert decision == IgnoreDecision("src/app.py", False, None, None)


def test_unanchored_name_matches_at_any_depth() -> None:
    assert ignored("*.log", "debug.log")
    assert ignored("*.log", "a/b/debug.log")
    assert not ignored("*.log", "debug.log.txt")


def test_unanchored_name_matches_directory_and_contents() -> None:
    assert ignored("node_modules", "node_modules", is_dir=True)
    assert ignored("node_modules", "pkg/node_modules/lib/index.js")


def test_leading_slash_anchors_to_root() -> None:
    assert ignored("/TODO", "TODO")
    assert not ignored("/TODO", "docs/TODO")


def test_middle_slash_anchors_to_root() -> None:
    assert ignored("doc/frotz", "doc/frotz")
    assert not ignored("doc/frotz", "a/doc/frotz")


def test_question_mark_matches_one_non_slash_char() -> None:
    assert ignored("file?.txt", "file1.txt")
    assert not ignored("file?.txt", "file10.txt")
    assert not ignored("a?b", "a/b")


def test_star_does_not_cross_slash() -> None:
    assert ignored("/src/*.py", "src/app.py")
    assert not ignored("/src/*.py", "src/pkg/app.py")


def test_double_star_inside_segment_acts_as_single_star() -> None:
    assert ignored("/a**b", "axyzb")
    assert not ignored("/a**b", "ax/yb")


def test_character_classes() -> None:
    assert ignored("[abc].txt", "b.txt")
    assert not ignored("[abc].txt", "d.txt")
    assert ignored("log[0-9]", "log5")
    assert not ignored("log[0-9]", "logx")


@pytest.mark.parametrize("pattern", ["[!0-9]x", "[^0-9]x"])
def test_negated_character_classes(pattern: str) -> None:
    assert ignored(pattern, "ax")
    assert not ignored(pattern, "1x")


def test_character_class_with_leading_bracket_and_escapes() -> None:
    assert ignored("[]a]", "]")
    assert ignored("[]a]", "a")
    assert ignored("[\\-z]", "-")
    assert not ignored("[\\-z]", "y")


def test_character_class_range_never_matches_slash() -> None:
    assert not ignored("/a[%-0]b", "a/b")
    assert ignored("/a[%-0]b", "a.b")


def test_regex_metacharacters_are_literal() -> None:
    assert ignored("a+b(c).txt", "a+b(c).txt")
    assert not ignored("a+b(c).txt", "aab(c).txt")


def test_backslash_escapes_glob_characters() -> None:
    assert ignored("\\*.txt", "*.txt")
    assert not ignored("\\*.txt", "a.txt")


def test_matching_is_case_sensitive() -> None:
    assert not ignored("README", "readme")


# --- matching: double star -----------------------------------------------------


def test_leading_double_star_matches_any_depth() -> None:
    assert ignored("**/foo", "foo")
    assert ignored("**/foo", "a/b/foo")
    assert ignored("**/foo/bar", "x/foo/bar")
    assert not ignored("**/foo/bar", "x/foo/baz")


def test_trailing_double_star_matches_contents_only() -> None:
    assert ignored("abc/**", "abc/x")
    assert ignored("abc/**", "abc/x/y.txt")
    assert not ignored("abc/**", "abc", is_dir=True)


def test_middle_double_star_matches_zero_or_more_dirs() -> None:
    assert ignored("a/**/b", "a/b")
    assert ignored("a/**/b", "a/x/b")
    assert ignored("a/**/b", "a/x/y/b")
    assert not ignored("a/**/b", "a/xb")


def test_lone_double_star_matches_everything() -> None:
    assert ignored("**", "anything")
    assert ignored("**", "deep/nested/file")


# --- matching: directory-only rules ---------------------------------------------


def test_directory_only_rule_needs_directory() -> None:
    assert ignored("build/", "build", is_dir=True)
    assert not ignored("build/", "build")


def test_trailing_slash_in_path_marks_directory() -> None:
    assert ignored("build/", "build/")
    assert match_path("build/", parse_rules("build/")).path == "build"


def test_directory_only_rule_ignores_contents() -> None:
    assert ignored("build/", "build/out/app.bin")
    assert ignored("build/", "pkg/build/app.bin")


def test_anchored_directory_only_rule() -> None:
    assert ignored("/build/", "build/x")
    assert not ignored("/build/", "pkg/build/x")


# --- matching: negation and precedence ------------------------------------------


def test_last_matching_rule_wins() -> None:
    text = "*.log\n!keep.log\n"
    assert ignored(text, "debug.log")
    assert not ignored(text, "keep.log")
    assert ignored("!keep.log\n*.log\n", "keep.log")


def test_negation_decision_reports_rule() -> None:
    rules = parse_rules("*.log\n!keep.log\n")
    decision = match_path("sub/keep.log", rules)
    assert decision.ignored is False
    assert decision.rule is rules[1]
    assert decision.matched_path == "sub/keep.log"


def test_negation_cannot_reinclude_inside_ignored_directory() -> None:
    rules = parse_rules("build/\n!build/keep.txt\n")
    decision = match_path("build/keep.txt", rules)
    assert decision.ignored is True
    assert decision.rule is rules[0]
    assert decision.matched_path == "build"


def test_reinclude_directory_then_ignore_contents_pattern() -> None:
    rules = parse_rules("/*\n!/src/\n/src/*.tmp\n")
    assert is_ignored("README.md", rules)
    assert not is_ignored("src", rules, is_dir=True)
    assert not is_ignored("src/app.py", rules)
    assert is_ignored("src/scratch.tmp", rules)


def test_negated_contents_after_double_star_exclusion() -> None:
    rules = parse_rules("logs/**\n!logs/keep.txt\n")
    assert is_ignored("logs/a.txt", rules)
    assert not is_ignored("logs/keep.txt", rules)


def test_ignored_decision_reports_matching_rule() -> None:
    rules = parse_rules("*.pyc\n")
    decision = match_path("pkg/mod.pyc", rules)
    assert decision == IgnoreDecision("pkg/mod.pyc", True, rules[0], "pkg/mod.pyc")


# --- filter_paths ----------------------------------------------------------------


def test_filter_paths_sorted_and_deduplicated() -> None:
    rules = parse_rules("*.pyc\nbuild/\n")
    paths = ["src/b.py", "build/", "src/a.pyc", "src/a.py", "src/b.py", "build/x"]
    assert filter_paths(paths, rules) == ("src/a.py", "src/b.py")


def test_filter_paths_keeps_directory_slash() -> None:
    assert filter_paths(["docs/", "a"], parse_rules("a")) == ("docs/",)


# --- invalid input ---------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    ["!", "/", "!/", "a//b", "foo\\", "[abc", "a/[!x", "foo\\/", "a\nb"],
)
def test_invalid_rules_raise(line: str) -> None:
    with pytest.raises(IgnoreRuleError):
        parse_rule(line)


@pytest.mark.parametrize("value", [None, 3, b"*.log"])
def test_non_string_rule_raises(value: object) -> None:
    with pytest.raises(IgnoreRuleError, match="string"):
        parse_rule(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("line_number", [-1, True, 1.5])
def test_invalid_line_number_raises(line_number: object) -> None:
    with pytest.raises(IgnoreRuleError, match="line_number"):
        parse_rule("a", line_number)  # type: ignore[arg-type]


def test_parse_rules_rejects_non_iterable() -> None:
    with pytest.raises(IgnoreRuleError):
        parse_rules(42)  # type: ignore[arg-type]


def test_parse_rules_rejects_non_string_items() -> None:
    with pytest.raises(IgnoreRuleError):
        parse_rules(["a", 1])  # type: ignore[list-item]


def test_parse_rules_error_on_bad_line() -> None:
    with pytest.raises(IgnoreRuleError, match="unterminated"):
        parse_rules("ok\n[bad\n")


@pytest.mark.parametrize(
    "path",
    ["", "/abs/path", "a//b", "./a", "a/../b", "a/.", "win\\path", "nul\0byte", "/"],
)
def test_invalid_paths_raise(path: str) -> None:
    with pytest.raises(IgnoreRuleError):
        match_path(path, [])


def test_non_string_path_raises() -> None:
    with pytest.raises(IgnoreRuleError, match="path must be a string"):
        is_ignored(None, [])  # type: ignore[arg-type]


def test_non_bool_is_dir_raises() -> None:
    with pytest.raises(IgnoreRuleError, match="is_dir"):
        is_ignored("a", [], is_dir=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("rules", ["*.log", ["*.log"], 5])
def test_rules_must_be_parsed_rule_objects(rules: object) -> None:
    with pytest.raises(IgnoreRuleError, match="IgnoreRule"):
        match_path("a.log", rules)  # type: ignore[arg-type]


@pytest.mark.parametrize("paths", ["a.txt", 7])
def test_filter_paths_rejects_bad_paths_argument(paths: object) -> None:
    with pytest.raises(IgnoreRuleError, match="paths"):
        filter_paths(paths, [])  # type: ignore[arg-type]


def test_filter_paths_propagates_invalid_path() -> None:
    with pytest.raises(IgnoreRuleError):
        filter_paths(["ok", "../escape"], [])
