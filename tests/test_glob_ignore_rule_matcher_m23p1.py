from __future__ import annotations

import pytest

from repo_ready.glob_ignore_rule_matcher_m23p1 import (
    IgnoreDecision,
    IgnoreRule,
    IgnoreRuleError,
    evaluate,
    filter_paths,
    is_ignored,
    normalize_path,
    parse_rule,
    parse_rules,
)


def rule(line: str) -> IgnoreRule:
    parsed = parse_rule(line)
    assert parsed is not None
    return parsed


# --- parsing -------------------------------------------------------------


@pytest.mark.parametrize("line", ["", "   ", "# comment", "#", "#!not negated"])
def test_parse_rule_skips_blanks_and_comments(line: str) -> None:
    assert parse_rule(line) is None


def test_parse_rule_flags() -> None:
    parsed = rule("!/build/")
    assert parsed.pattern == "!/build/"
    assert parsed.negated
    assert parsed.directory_only
    assert parsed.anchored
    assert parsed.line_number == 1


def test_parse_rule_plain_pattern_is_unanchored() -> None:
    parsed = rule("*.log")
    assert not parsed.negated
    assert not parsed.directory_only
    assert not parsed.anchored


def test_middle_slash_anchors_rule() -> None:
    assert rule("doc/frotz").anchored
    assert not rule("frotz/").anchored


def test_trailing_spaces_are_trimmed_unless_escaped() -> None:
    assert rule("foo   ").pattern == "foo"
    assert rule("foo\\   ").pattern == "foo\\ "
    assert is_ignored([rule("foo\\ ")], "foo ")
    assert not is_ignored([rule("foo\\ ")], "foo")


def test_escaped_hash_and_bang_are_literal() -> None:
    hashed = rule("\\#notes")
    assert is_ignored([hashed], "#notes")
    banged = rule("\\!important")
    assert not banged.negated
    assert is_ignored([banged], "!important")


def test_parse_rules_from_text_counts_lines_and_handles_crlf() -> None:
    rules = parse_rules("# header\r\n\r\n*.log\r\n!keep.log\r\n")
    assert [r.pattern for r in rules] == ["*.log", "!keep.log"]
    assert [r.line_number for r in rules] == [3, 4]


def test_parse_rules_from_iterable() -> None:
    rules = parse_rules(iter(["a", "", "b/"]))
    assert [(r.pattern, r.line_number) for r in rules] == [("a", 1), ("b/", 3)]


def test_parse_rules_is_deterministic() -> None:
    text = "*.pyc\n!/keep.pyc\nbuild/\n"
    assert parse_rules(text) == parse_rules(text)


@pytest.mark.parametrize(
    "line",
    ["!", "/", "!/", "a//b", "foo\\", "a\\/b", "[z-a]"],
)
def test_parse_rule_rejects_malformed_patterns(line: str) -> None:
    with pytest.raises(IgnoreRuleError):
        parse_rule(line)


@pytest.mark.parametrize("line", ["a\nb", "a\rb", "a\0b"])
def test_parse_rule_rejects_control_characters(line: str) -> None:
    with pytest.raises(IgnoreRuleError, match="single line"):
        parse_rule(line)


@pytest.mark.parametrize("line", [None, 3, b"*.log"])
def test_parse_rule_rejects_non_strings(line: object) -> None:
    with pytest.raises(IgnoreRuleError, match="must be a string"):
        parse_rule(line)  # type: ignore[arg-type]


@pytest.mark.parametrize("line_number", [0, -1, True, 1.0])
def test_parse_rule_rejects_bad_line_numbers(line_number: object) -> None:
    with pytest.raises(IgnoreRuleError, match="line_number"):
        parse_rule("a", line_number)  # type: ignore[arg-type]


def test_parse_rules_reports_line_number_of_error() -> None:
    with pytest.raises(IgnoreRuleError, match="line 3"):
        parse_rules("ok\n\nbad\\")


@pytest.mark.parametrize("source", [None, 5])
def test_parse_rules_rejects_non_iterables(source: object) -> None:
    with pytest.raises(IgnoreRuleError, match="rules source"):
        parse_rules(source)  # type: ignore[arg-type]


def test_parse_rules_rejects_non_string_items() -> None:
    with pytest.raises(IgnoreRuleError, match="must be a string"):
        parse_rules(["a", 1])  # type: ignore[list-item]


# --- matching single rules ----------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("*.log", "debug.log", True),
        ("*.log", "logs/deep/debug.log", True),
        ("*.log", "debug.log.txt", False),
        ("debug?.log", "debug1.log", True),
        ("debug?.log", "debug10.log", False),
        ("debug[0-9].log", "debug7.log", True),
        ("debug[0-9].log", "debugx.log", False),
        ("debug[!0-9].log", "debugx.log", True),
        ("debug[^0-9].log", "debug7.log", False),
        ("[]]", "]", True),
        ("a[\\-]b", "a-b", True),
        ("[abc", "[abc", True),
        ("\\*", "*", True),
        ("\\*", "x", False),
        ("/root.txt", "root.txt", True),
        ("/root.txt", "sub/root.txt", False),
        ("doc/frotz", "doc/frotz", True),
        ("doc/frotz", "a/doc/frotz", False),
        ("doc/*.txt", "doc/a.txt", True),
        ("doc/*.txt", "doc/sub/a.txt", False),
        ("**/foo", "foo", True),
        ("**/foo", "a/b/foo", True),
        ("**/foo/bar", "x/foo/bar", True),
        ("a/**/b", "a/b", True),
        ("a/**/b", "a/x/y/b", True),
        ("a/**/b", "a/xb", False),
        ("a/**", "a/x", True),
        ("a/**", "a/x/y", True),
        ("a/**", "a", False),
        ("**", "anything/at/all", True),
        ("a**b", "axxb", True),
        ("a**b", "a/b", False),
        ("a[.-0]b", "a/b", False),
    ],
)
def test_rule_matches(pattern: str, path: str, expected: bool) -> None:
    assert rule(pattern).matches(path) is expected


def test_star_and_question_mark_do_not_cross_slash() -> None:
    assert not rule("a*b").matches("a/b")
    assert not rule("a?b").matches("a/b")


def test_matching_is_case_sensitive() -> None:
    assert not rule("*.LOG").matches("debug.log")


def test_directory_only_rule_requires_directory() -> None:
    build = rule("build/")
    assert not build.matches("build")
    assert build.matches("build", is_dir=True)
    assert build.matches("build/")
    assert build.matches("src/build", is_dir=True)


def test_rule_matches_ignores_ancestors() -> None:
    assert not rule("build/").matches("build/out.o")


# --- evaluation ----------------------------------------------------------


def test_no_rules_means_not_ignored() -> None:
    decision = evaluate([], "src/app.py")
    assert decision == IgnoreDecision("src/app.py", False, False, None)


def test_last_matching_rule_wins() -> None:
    rules = parse_rules("*.log\n!keep.log\n")
    assert is_ignored(rules, "debug.log")
    assert not is_ignored(rules, "keep.log")
    decision = evaluate(rules, "keep.log")
    assert decision.rule is not None and decision.rule.pattern == "!keep.log"

    reordered = parse_rules("!keep.log\n*.log\n")
    assert is_ignored(reordered, "keep.log")


def test_ignored_directory_ignores_contents() -> None:
    rules = parse_rules("build/\n")
    decision = evaluate(rules, "build/sub/out.o")
    assert decision.ignored
    assert decision.rule is not None and decision.rule.pattern == "build/"
    assert not is_ignored(rules, "build")
    assert is_ignored(rules, "build", is_dir=True)


def test_negation_cannot_reinclude_file_in_ignored_directory() -> None:
    rules = parse_rules("build/\n!build/keep.txt\n")
    assert is_ignored(rules, "build/keep.txt")


def test_negation_reincludes_when_only_contents_are_ignored() -> None:
    rules = parse_rules("build/*\n!build/keep.txt\n")
    assert not is_ignored(rules, "build/keep.txt")
    assert is_ignored(rules, "build/other.txt")
    assert not is_ignored(rules, "build", is_dir=True)


def test_negated_directory_reincludes_subtree() -> None:
    rules = parse_rules("/*\n!/src/\n")
    assert is_ignored(rules, "README.md")
    assert not is_ignored(rules, "src/pkg/mod.py")
    assert evaluate(rules, "src/pkg/mod.py").rule is None
    decision = evaluate(rules, "src", is_dir=True)
    assert decision.rule is not None and decision.rule.negated


def test_unanchored_directory_rule_matches_at_any_depth() -> None:
    rules = parse_rules("node_modules/\n")
    assert is_ignored(rules, "web/node_modules/react/index.js")
    assert not is_ignored(rules, "web/node_modules_backup/x.js")


def test_evaluate_normalizes_path() -> None:
    decision = evaluate(parse_rules("*.o"), "./src//main.o")
    assert decision.path == "src/main.o"
    assert decision.ignored


def test_trailing_slash_marks_directory() -> None:
    decision = evaluate(parse_rules("out/"), "out/")
    assert decision.is_dir
    assert decision.ignored


# --- filtering -----------------------------------------------------------


def test_filter_paths_is_sorted_deduplicated_and_normalized() -> None:
    rules = parse_rules("*.pyc\nbuild/\n!keep.pyc\n")
    paths = [
        "src/b.py",
        "src/a.pyc",
        "./src/b.py",
        "build/",
        "build/x.py",
        "keep.pyc",
        "docs/",
        "a.py",
    ]
    assert filter_paths(rules, paths) == ("a.py", "docs/", "keep.pyc", "src/b.py")
    assert filter_paths(rules, reversed(paths)) == filter_paths(rules, paths)


def test_filter_paths_rejects_string() -> None:
    with pytest.raises(IgnoreRuleError, match="not a string"):
        filter_paths([], "a.py")


# --- invalid input -------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("", "name a file"),
        (".", "name a file"),
        ("./", "name a file"),
        ("/etc/passwd", "relative"),
        ("a/../b", "'..'"),
        ("a\nb", "control"),
        (None, "must be a string"),
    ],
)
def test_invalid_paths_are_rejected(path: object, message: str) -> None:
    with pytest.raises(IgnoreRuleError, match=message):
        evaluate([], path)  # type: ignore[arg-type]


def test_normalize_path() -> None:
    assert normalize_path("a/./b//c/") == "a/b/c"
    assert normalize_path("dir\\name") == "dir\\name"


def test_is_dir_must_be_bool() -> None:
    with pytest.raises(IgnoreRuleError, match="is_dir"):
        is_ignored([], "a", is_dir=1)  # type: ignore[arg-type]
    with pytest.raises(IgnoreRuleError, match="is_dir"):
        rule("a").matches("a", is_dir="yes")  # type: ignore[arg-type]


def test_rules_must_be_parsed_rule_objects() -> None:
    with pytest.raises(IgnoreRuleError, match="parse_rules"):
        is_ignored("*.log", "a.log")  # type: ignore[arg-type]
    with pytest.raises(IgnoreRuleError, match="expected IgnoreRule"):
        is_ignored(["*.log"], "a.log")  # type: ignore[list-item]
    with pytest.raises(IgnoreRuleError, match="sequence of IgnoreRule"):
        is_ignored(None, "a.log")  # type: ignore[arg-type]
