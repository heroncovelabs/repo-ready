from __future__ import annotations

import pytest

from repo_ready.glob_ignore_rule_matcher_c23p1 import (
    IgnoreRule,
    compile_rules,
    is_ignored,
    parse_rule,
    validate_relative_path,
)


def _ignored(lines: list[str], path: str, is_dir: bool = False) -> bool:
    return is_ignored(compile_rules(lines), path, is_dir)


# --- parse_rule -------------------------------------------------------------


def test_parse_rule_plain_pattern_fields() -> None:
    rule = parse_rule("*.pyc")
    assert isinstance(rule, IgnoreRule)
    assert rule.source == "*.pyc"
    assert rule.negated is False
    assert rule.dir_only is False
    assert rule.anchored is False


def test_parse_rule_negation_and_dir_only_flags() -> None:
    rule = parse_rule("!build/")
    assert rule is not None
    assert rule.negated is True
    assert rule.dir_only is True
    assert rule.anchored is False


def test_parse_rule_anchored_when_slash_inside() -> None:
    rule = parse_rule("docs/*.md")
    assert rule is not None
    assert rule.anchored is True


def test_parse_rule_leading_slash_is_anchored() -> None:
    rule = parse_rule("/build")
    assert rule is not None
    assert rule.anchored is True
    assert rule.matches("build", False)
    assert not rule.matches("sub/build", False)


@pytest.mark.parametrize("line", ["", "   ", "# comment", "#"])
def test_parse_rule_skips_blank_and_comment_lines(line: str) -> None:
    assert parse_rule(line) is None


def test_parse_rule_leading_spaces_are_significant() -> None:
    rule = parse_rule("   # literal")
    assert rule is not None
    assert rule.matches("   # literal", False)


def test_parse_rule_escaped_hash_is_literal() -> None:
    assert _ignored(["\\#notes"], "#notes")
    assert not _ignored(["\\#notes"], "notes")


def test_parse_rule_escaped_bang_is_literal() -> None:
    assert _ignored(["\\!important"], "!important")
    assert not _ignored(["\\!important"], "important")


def test_parse_rule_trailing_spaces_are_stripped() -> None:
    assert _ignored(["foo   "], "foo")


def test_parse_rule_escaped_trailing_space_is_kept() -> None:
    assert _ignored(["foo\\ "], "foo ")
    assert not _ignored(["foo\\ "], "foo")


def test_parse_rule_crlf_line_endings_are_tolerated() -> None:
    assert _ignored(["foo\r\n"], "foo")


def test_parse_rule_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_rule(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_rule(b"foo")  # type: ignore[arg-type]


@pytest.mark.parametrize("line", ["!", "/", "!/", "//", "a//b", "a/b//"])
def test_parse_rule_rejects_empty_pattern_or_segments(line: str) -> None:
    with pytest.raises(ValueError):
        parse_rule(line)


def test_parse_rule_rejects_unterminated_bracket() -> None:
    with pytest.raises(ValueError):
        parse_rule("[abc")


def test_parse_rule_rejects_trailing_backslash() -> None:
    with pytest.raises(ValueError):
        parse_rule("foo\\")


def test_compile_rules_skips_blanks_and_keeps_order() -> None:
    rules = compile_rules(["", "# c", "*.log", "!keep.log"])
    assert [r.source for r in rules] == ["*.log", "!keep.log"]


def test_compile_rules_propagates_errors() -> None:
    with pytest.raises(ValueError):
        compile_rules(["ok", "["])
    with pytest.raises(TypeError):
        compile_rules(["ok", 3])  # type: ignore[list-item]


def test_compile_rules_empty_input_returns_empty_tuple() -> None:
    assert compile_rules([]) == ()


# --- wildcards --------------------------------------------------------------


def test_star_matches_within_one_segment_only() -> None:
    assert _ignored(["docs/*.md"], "docs/a.md")
    assert not _ignored(["docs/*.md"], "docs/x/a.md")


def test_question_mark_matches_one_non_slash_char() -> None:
    assert _ignored(["a?c"], "abc")
    assert not _ignored(["a?c"], "ac")
    assert not _ignored(["a?c"], "a/c")


def test_unanchored_star_matches_at_any_depth() -> None:
    assert _ignored(["*.pyc"], "pkg/mod/x.pyc")
    assert _ignored(["*.pyc"], "x.pyc")


def test_character_class_and_ranges() -> None:
    assert _ignored(["file[0-9].txt"], "file7.txt")
    assert not _ignored(["file[0-9].txt"], "fileX.txt")


def test_negated_character_class_does_not_match_slash() -> None:
    assert _ignored(["a[!b]c"], "axc")
    assert not _ignored(["a[!b]c"], "abc")
    assert not _ignored(["a[!b]c"], "a/c")
    assert _ignored(["a[^b]c"], "axc")


def test_character_class_with_leading_closing_bracket() -> None:
    assert _ignored(["x[]]y"], "x]y")


def test_escaped_metacharacters_are_literal() -> None:
    assert _ignored(["a\\*b"], "a*b")
    assert not _ignored(["a\\*b"], "axb")
    assert _ignored(["a\\[b"], "a[b")


def test_regex_metacharacters_are_literal() -> None:
    assert _ignored(["a+b(c).txt"], "a+b(c).txt")
    assert not _ignored(["a+b(c).txt"], "aab(c)xtxt")


# --- anchoring --------------------------------------------------------------


def test_anchored_pattern_matches_only_from_root() -> None:
    assert _ignored(["/build"], "build")
    assert not _ignored(["/build"], "src/build")


def test_middle_slash_pattern_is_anchored() -> None:
    assert _ignored(["src/gen"], "src/gen")
    assert not _ignored(["src/gen"], "other/src/gen")


# --- double star ------------------------------------------------------------


def test_leading_double_star_matches_any_depth() -> None:
    assert _ignored(["**/foo"], "foo")
    assert _ignored(["**/foo"], "a/b/foo")
    assert _ignored(["**/foo"], "a/foo/bar")  # ancestor directory "a/foo" is ignored
    assert not _ignored(["**/foo"], "a/foobar")


def test_trailing_double_star_matches_contents_only() -> None:
    assert _ignored(["abc/**"], "abc/x")
    assert _ignored(["abc/**"], "abc/x/y")
    assert not _ignored(["abc/**"], "abc")


def test_middle_double_star_matches_zero_or_more_dirs() -> None:
    assert _ignored(["a/**/b"], "a/b")
    assert _ignored(["a/**/b"], "a/x/y/b")
    assert not _ignored(["a/**/b"], "a/xb")


def test_bare_double_star_matches_everything() -> None:
    assert _ignored(["**"], "anything")
    assert _ignored(["**"], "a/b/c")


def test_double_star_inside_segment_acts_like_star() -> None:
    assert _ignored(["a**b"], "axxb")
    assert not _ignored(["a**b"], "a/b")


# --- directory-only rules ---------------------------------------------------


def test_dir_only_rule_matches_directory_not_file() -> None:
    assert _ignored(["dist/"], "dist", is_dir=True)
    assert not _ignored(["dist/"], "dist", is_dir=False)


def test_dir_only_rule_ignores_files_under_directory() -> None:
    assert _ignored(["dist/"], "dist/app.js", is_dir=False)
    assert _ignored(["dist/"], "pkg/dist/app.js", is_dir=False)


def test_dir_only_rule_at_depth() -> None:
    assert _ignored(["cache/"], "src/cache", is_dir=True)


def test_file_pattern_matches_file_and_dir_alike() -> None:
    assert _ignored([".env"], ".env", is_dir=False)
    assert _ignored([".env"], ".env", is_dir=True)


def test_dir_only_anchored_rule() -> None:
    assert _ignored(["/out/"], "out", is_dir=True)
    assert not _ignored(["/out/"], "a/out", is_dir=True)


# --- negation ---------------------------------------------------------------


def test_last_matching_rule_wins() -> None:
    assert _ignored(["*.log", "!keep.log"], "a.log")
    assert not _ignored(["*.log", "!keep.log"], "keep.log")


def test_reignore_after_negation() -> None:
    assert _ignored(["*.log", "!keep.log", "keep.log"], "keep.log")


def test_negation_without_prior_match_is_noop() -> None:
    assert not _ignored(["!keep.log"], "keep.log")


def test_negation_cannot_reinclude_file_in_ignored_dir() -> None:
    assert _ignored(["build/", "!build/keep.txt"], "build/keep.txt")


def test_negated_directory_reincludes_its_contents() -> None:
    assert not _ignored(["logs/*", "!logs/keep/"], "logs/keep/a.txt")
    assert _ignored(["logs/*", "!logs/keep/"], "logs/other/a.txt") is True


def test_negation_of_directory_rule_applies_to_dir_only_flag() -> None:
    assert not _ignored(["build/", "!build/"], "build", is_dir=False)
    assert not _ignored(["build/", "!build/"], "build", is_dir=True)


def test_ignored_parent_dir_beats_later_negation_of_child_pattern() -> None:
    assert _ignored(["vendor", "!vendor/lib.py"], "vendor/lib.py")


def test_empty_rules_ignore_nothing() -> None:
    assert not _ignored([], "a/b/c.txt")


# --- is_ignored input validation -------------------------------------------


def test_is_ignored_accepts_iterable_of_rules() -> None:
    rules = (parse_rule(line) for line in ["*.tmp"])
    assert is_ignored(rules, "x.tmp") is True  # type: ignore[arg-type]


@pytest.mark.parametrize("path", ["", "/abs/path", "a//b", "a/./b", "a/../b", "dir/", "."])
def test_is_ignored_rejects_invalid_paths(path: str) -> None:
    with pytest.raises(ValueError):
        _ignored(["*"], path)


def test_is_ignored_rejects_non_string_path() -> None:
    with pytest.raises(TypeError):
        _ignored(["*"], None)  # type: ignore[arg-type]


def test_is_ignored_rejects_non_bool_is_dir() -> None:
    with pytest.raises(TypeError):
        is_ignored(compile_rules(["*"]), "a", is_dir=1)  # type: ignore[arg-type]


def test_is_ignored_is_deterministic_across_calls() -> None:
    rules = compile_rules(["*.log", "!keep.log", "build/"])
    results = [is_ignored(rules, "keep.log") for _ in range(3)]
    assert results == [False, False, False]


def test_validate_relative_path_returns_path() -> None:
    assert validate_relative_path("src/a.py") == "src/a.py"


@pytest.mark.parametrize("path", ["", "/x", "a/", "a//b", "a/.", "a/..", "./a"])
def test_validate_relative_path_rejects_bad_paths(path: str) -> None:
    with pytest.raises(ValueError):
        validate_relative_path(path)


def test_validate_relative_path_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        validate_relative_path(5)  # type: ignore[arg-type]


def test_hidden_file_names_are_regular_names() -> None:
    assert _ignored([".DS_Store"], "a/.DS_Store")
    assert _ignored(["__pycache__/"], "pkg/__pycache__", is_dir=True)
