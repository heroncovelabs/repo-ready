import pytest

from repo_ready.glob_ignore_rule_matcher_n23p1 import (
    IgnoreRule,
    IgnoreRuleError,
    MatchResult,
    evaluate,
    is_ignored,
    parse_rule,
    parse_rules,
    partition_paths,
)


def ignored(rules_text: str, path: str, *, is_dir: bool = False) -> bool:
    return is_ignored(path, parse_rules(rules_text), is_dir=is_dir)


# --- parsing ---------------------------------------------------------------


@pytest.mark.parametrize("line", ["", "   ", "# comment", "#"])
def test_parse_rule_skips_blank_and_comment_lines(line: str) -> None:
    assert parse_rule(line) is None


def test_parse_rule_leading_space_before_hash_is_a_pattern() -> None:
    rule = parse_rule(" #x")
    assert isinstance(rule, IgnoreRule)
    assert rule.matches(" #x")


def test_parse_rule_flags() -> None:
    rule = parse_rule("!/build/", 7)
    assert rule is not None
    assert rule.negated is True
    assert rule.directory_only is True
    assert rule.anchored is True
    assert rule.line_number == 7
    assert rule.pattern == "!/build/"


def test_parse_rule_unanchored_name() -> None:
    rule = parse_rule("*.log")
    assert rule is not None
    assert (rule.negated, rule.directory_only, rule.anchored) == (False, False, False)


def test_parse_rule_middle_slash_anchors() -> None:
    rule = parse_rule("docs/build")
    assert rule is not None and rule.anchored is True


def test_parse_rule_strips_unescaped_trailing_spaces() -> None:
    rule = parse_rule("foo   ")
    assert rule is not None and rule.pattern == "foo"
    assert rule.matches("foo")


def test_parse_rule_keeps_escaped_trailing_space() -> None:
    rule = parse_rule("foo\\    ")
    assert rule is not None and rule.pattern == "foo\\ "
    assert rule.matches("foo ")
    assert not rule.matches("foo")


def test_parse_rule_double_backslash_does_not_escape_space() -> None:
    rule = parse_rule("foo\\\\  ")
    assert rule is not None and rule.pattern == "foo\\\\"
    assert rule.matches("foo\\")


def test_parse_rules_from_text_and_lines_agree() -> None:
    text = "# header\n*.pyc\n\n!keep.pyc\nbuild/\n"
    from_text = parse_rules(text)
    from_lines = parse_rules(text.splitlines())
    assert from_text == from_lines
    assert [rule.line_number for rule in from_text] == [2, 4, 5]
    assert [rule.pattern for rule in from_text] == ["*.pyc", "!keep.pyc", "build/"]


def test_parse_rules_empty_source() -> None:
    assert parse_rules("") == ()
    assert parse_rules([]) == ()


# --- basic matching --------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("app.log", True),
        ("logs/app.log", True),
        ("a/b/c/app.log", True),
        ("app.log.txt", False),
        ("applog", False),
    ],
)
def test_unanchored_wildcard_matches_at_any_depth(path: str, expected: bool) -> None:
    assert ignored("*.log", path) is expected


def test_unanchored_name_matches_directory_and_contents() -> None:
    assert ignored("node_modules", "node_modules", is_dir=True)
    assert ignored("node_modules", "pkg/node_modules/x/index.js")


def test_anchored_leading_slash_matches_only_at_root() -> None:
    assert ignored("/todo.txt", "todo.txt")
    assert not ignored("/todo.txt", "sub/todo.txt")


def test_anchored_middle_slash_matches_relative_to_root() -> None:
    assert ignored("doc/frotz", "doc/frotz")
    assert not ignored("doc/frotz", "a/doc/frotz")


def test_star_does_not_cross_slash() -> None:
    assert ignored("doc/*.txt", "doc/notes.txt")
    assert not ignored("doc/*.txt", "doc/server/arch.txt")


def test_question_mark_matches_one_non_slash_char() -> None:
    assert ignored("file?.txt", "file1.txt")
    assert not ignored("file?.txt", "file10.txt")
    assert not ignored("a?b", "a/b")


def test_character_classes() -> None:
    assert ignored("file[0-9].txt", "file5.txt")
    assert not ignored("file[0-9].txt", "filex.txt")
    assert ignored("file[!0-9].txt", "filex.txt")
    assert ignored("file[^0-9].txt", "filex.txt")
    assert not ignored("file[!0-9].txt", "file5.txt")


def test_character_class_edge_cases() -> None:
    assert ignored("[]]", "]")
    assert ignored("[a-]", "-")
    assert ignored("[\\]]", "]")
    assert not ignored("a[!x]b", "a/b")
    # An unterminated class is a literal bracket.
    assert ignored("a[b", "a[b")
    assert not ignored("a[b", "ab")


def test_escaped_special_characters_are_literal() -> None:
    assert ignored("\\#notes", "#notes")
    assert ignored("\\!important", "!important")
    assert ignored("\\*", "*")
    assert not ignored("\\*", "x")


def test_regex_metacharacters_are_literal() -> None:
    assert ignored("a+b(c).txt", "a+b(c).txt")
    assert not ignored("a.b", "axb")


# --- double asterisk -------------------------------------------------------


@pytest.mark.parametrize("path", ["foo", "a/foo", "a/b/foo"])
def test_leading_double_star_matches_everywhere(path: str) -> None:
    assert ignored("**/foo", path)


def test_leading_double_star_with_subpath() -> None:
    assert ignored("**/foo/bar", "foo/bar")
    assert ignored("**/foo/bar", "x/y/foo/bar")
    assert not ignored("**/foo/bar", "foo/x/bar")


def test_trailing_double_star_matches_contents_not_directory() -> None:
    assert ignored("abc/**", "abc/x")
    assert ignored("abc/**", "abc/x/y.txt")
    assert not ignored("abc/**", "abc", is_dir=True)
    assert not ignored("abc/**", "z/abc/x")


@pytest.mark.parametrize(("path", "expected"), [("a/b", True), ("a/x/b", True), ("a/x/y/b", True), ("a/xb", False)])
def test_middle_double_star_matches_zero_or_more_directories(path: str, expected: bool) -> None:
    assert ignored("a/**/b", path) is expected


def test_lone_double_star_matches_everything() -> None:
    assert ignored("**", "x")
    assert ignored("**", "x/y/z")


def test_double_star_inside_segment_acts_like_star() -> None:
    assert ignored("foo**bar", "fooXbar")
    assert not ignored("foo**bar", "foo/bar")


# --- directory-only rules --------------------------------------------------


def test_directory_only_rule_skips_files() -> None:
    assert ignored("build/", "build", is_dir=True)
    assert not ignored("build/", "build")


def test_directory_only_rule_ignores_contents() -> None:
    assert ignored("build/", "build/out.o")
    assert ignored("build/", "src/build/out.o")


def test_trailing_slash_in_path_marks_directory() -> None:
    assert ignored("build/", "build/")
    result = evaluate("build/", parse_rules("build/"))
    assert result.path == "build"


def test_anchored_directory_only_rule() -> None:
    assert ignored("/out/", "out/a.txt")
    assert not ignored("/out/", "src/out/a.txt")


# --- negation and precedence -----------------------------------------------


def test_negation_reincludes_file() -> None:
    rules = "*.log\n!important.log"
    assert ignored(rules, "debug.log")
    assert not ignored(rules, "important.log")


def test_last_matching_rule_wins() -> None:
    assert ignored("!a.txt\na.txt", "a.txt")
    assert not ignored("a.txt\n!a.txt", "a.txt")
    assert ignored("a.txt\n!a.txt\na.txt", "a.txt")


def test_negation_cannot_reinclude_inside_ignored_directory() -> None:
    rules = "build/\n!build/keep.txt"
    assert ignored(rules, "build/keep.txt")
    result = evaluate("build/keep.txt", parse_rules(rules))
    assert result.rule is not None and result.rule.pattern == "build/"


def test_reinclude_via_contents_pattern_and_negated_subpath() -> None:
    rules = "/*\n!/foo\n/foo/*\n!/foo/bar"
    assert ignored(rules, "other.txt")
    assert not ignored(rules, "foo", is_dir=True)
    assert ignored(rules, "foo/baz")
    assert not ignored(rules, "foo/bar")
    assert not ignored(rules, "foo/bar/deep.txt")


def test_negated_directory_reinclusion_after_ignore() -> None:
    rules = "logs/\n!logs/"
    assert not ignored(rules, "logs/today.txt")


def test_negation_only_rule_never_ignores() -> None:
    result = evaluate("keep.txt", parse_rules("!keep.txt"))
    assert result.ignored is False
    assert result.rule is not None and result.rule.negated


# --- evaluate / partition ---------------------------------------------------


def test_evaluate_without_match_returns_no_rule() -> None:
    assert evaluate("src/main.py", parse_rules("*.log")) == MatchResult(path="src/main.py", ignored=False, rule=None)


def test_evaluate_with_no_rules() -> None:
    assert evaluate("a/b", []).ignored is False


def test_evaluate_accepts_generator_of_rules() -> None:
    rules = parse_rules("*.tmp")
    assert is_ignored("x/y.tmp", (rule for rule in rules))


def test_partition_paths_sorted_and_deduplicated() -> None:
    rules = parse_rules("*.log\nbuild/\n!keep.log")
    included, ignored_paths = partition_paths(
        ["z.py", "build/", "a.log", "keep.log", "build/x.o", "a.log", "src/b.log", "src/"],
        rules,
    )
    assert included == ("keep.log", "src/", "z.py")
    assert ignored_paths == ("a.log", "build/", "build/x.o", "src/b.log")


def test_partition_paths_is_deterministic_regardless_of_order() -> None:
    rules = parse_rules("*.log")
    paths = ["c.log", "b.txt", "a.log", "d.txt"]
    assert partition_paths(paths, rules) == partition_paths(list(reversed(paths)), rules)


def test_partition_paths_empty() -> None:
    assert partition_paths([], parse_rules("*")) == ((), ())


# --- error handling ---------------------------------------------------------


@pytest.mark.parametrize("line", ["/", "!", "!/", "//", "a//b", "foo//"])
def test_parse_rule_rejects_empty_patterns_and_segments(line: str) -> None:
    with pytest.raises(IgnoreRuleError):
        parse_rule(line)


@pytest.mark.parametrize("line", ["a\nb", "a\rb", "a\0b"])
def test_parse_rule_rejects_multiline_or_nul(line: str) -> None:
    with pytest.raises(IgnoreRuleError, match="single line"):
        parse_rule(line)


def test_parse_rule_rejects_lone_trailing_backslash() -> None:
    with pytest.raises(IgnoreRuleError, match="lone backslash"):
        parse_rule("foo\\")


def test_parse_rule_rejects_invalid_character_range() -> None:
    with pytest.raises(IgnoreRuleError, match="line 3"):
        parse_rule("[z-a]", 3)


@pytest.mark.parametrize("line_number", [0, -1, True, 1.5])
def test_parse_rule_rejects_bad_line_number(line_number: object) -> None:
    with pytest.raises(IgnoreRuleError, match="line_number"):
        parse_rule("foo", line_number)  # type: ignore[arg-type]


def test_parse_rule_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_rule(42)  # type: ignore[arg-type]


def test_parse_rules_rejects_non_iterable_and_reports_line() -> None:
    with pytest.raises(TypeError):
        parse_rules(42)  # type: ignore[arg-type]
    with pytest.raises(IgnoreRuleError, match="line 2"):
        parse_rules(["ok", "/"])
    with pytest.raises(TypeError):
        parse_rules(["ok", None])  # type: ignore[list-item]


@pytest.mark.parametrize("path", ["", "/abs", "a//b", "./a", "a/../b", "a/.", "a\\b", "a\0b", "/"])
def test_evaluate_rejects_invalid_paths(path: str) -> None:
    with pytest.raises(IgnoreRuleError):
        evaluate(path, parse_rules("*"))


def test_evaluate_rejects_non_string_path() -> None:
    with pytest.raises(TypeError):
        evaluate(None, [])  # type: ignore[arg-type]


def test_evaluate_rejects_text_or_foreign_rules() -> None:
    with pytest.raises(TypeError, match="parse_rules"):
        evaluate("a", "*.log")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="IgnoreRule"):
        evaluate("a", ["*.log"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        evaluate("a", 5)  # type: ignore[arg-type]


def test_partition_paths_rejects_bad_inputs() -> None:
    with pytest.raises(TypeError):
        partition_paths("a.log", [])  # type: ignore[arg-type]
    with pytest.raises(IgnoreRuleError):
        partition_paths(["ok", "../bad"], [])
