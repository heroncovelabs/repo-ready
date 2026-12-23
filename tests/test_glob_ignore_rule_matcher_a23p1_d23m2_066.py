import dataclasses
import unittest

from repo_ready.glob_ignore_rule_matcher_a23p1_d23m2_066 import (
    IgnoreMatcher,
    is_ignored,
    normalize_path,
    parse_rules,
)


class MatcherTestCase(unittest.TestCase):
    def assert_decisions(self, text: str, *, ignored=(), included=()) -> None:
        matcher = IgnoreMatcher.from_text(text)
        for path in ignored:
            with self.subTest(rules=text, ignored=path):
                self.assertTrue(matcher.is_ignored(path))
        for path in included:
            with self.subTest(rules=text, included=path):
                self.assertFalse(matcher.is_ignored(path))


class TestParsing(MatcherTestCase):
    def test_blank_lines_and_comments_are_skipped_and_numbering_kept(self) -> None:
        rules = parse_rules("# comment\n\n   \n*.pyc\n!keep.pyc\n")
        self.assertEqual([(rule.line, rule.source) for rule in rules], [(4, "*.pyc"), (5, "!keep.pyc")])

    def test_rule_flags(self) -> None:
        (rule,) = parse_rules("!/docs/build/")
        self.assertEqual(rule.pattern, "docs/build")
        self.assertTrue(rule.negated)
        self.assertTrue(rule.directory_only)
        self.assertTrue(rule.anchored)

    def test_bare_markers_yield_no_rule(self) -> None:
        self.assertEqual(parse_rules("!\n/\n!/\n"), ())

    def test_bom_and_crlf(self) -> None:
        self.assert_decisions("\ufeffa\r\nb\r\n", ignored=["a", "b"])

    def test_escaped_hash_and_bang(self) -> None:
        self.assert_decisions("\\#notes\n\\!important", ignored=["#notes", "!important"])

    def test_trailing_spaces(self) -> None:
        self.assert_decisions("plain   ", ignored=["plain"], included=["plain "])
        self.assert_decisions("kept\\ ", ignored=["kept "], included=["kept"])
        self.assert_decisions("two\\\\  ", ignored=["two\\"])

    def test_leading_spaces_are_significant(self) -> None:
        self.assert_decisions("  a", ignored=["  a"], included=["a"])

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(b"*.pyc")

    def test_rules_are_immutable(self) -> None:
        (rule,) = parse_rules("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True


class TestPatterns(MatcherTestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assert_decisions("*.log", ignored=["a.log", "x/y/a.log", ".log"], included=["a.log.bak", "a.LOG"])

    def test_leading_or_middle_slash_anchors_to_root(self) -> None:
        self.assert_decisions("/todo", ignored=["todo"], included=["sub/todo"])
        self.assert_decisions("doc/*.txt", ignored=["doc/a.txt"], included=["x/doc/a.txt", "doc/sub/a.txt"])

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assert_decisions("a/*c", ignored=["a/bc", "a/c"], included=["a/b/c"])
        self.assert_decisions("a?b", ignored=["axb"], included=["a/b", "ab", "axxb"])
        self.assert_decisions("a/b[!x]c", ignored=["a/byc"], included=["a/b/c", "a/bxc"])

    def test_leading_double_star(self) -> None:
        self.assert_decisions("**/foo/bar", ignored=["foo/bar", "a/b/foo/bar"], included=["xfoo/bar", "foo/x/bar"])

    def test_middle_double_star(self) -> None:
        self.assert_decisions("a/**/b", ignored=["a/b", "a/x/b", "a/x/y/b"], included=["ab", "a/xb", "z/a/b"])

    def test_trailing_double_star_matches_contents_only(self) -> None:
        self.assert_decisions("abc/**", ignored=["abc/x", "abc/x/y"], included=["abc", "z/abc/x"])
        self.assertFalse(is_ignored("abc/**", "abc", is_dir=True))

    def test_other_star_runs_act_like_one_star(self) -> None:
        self.assert_decisions("a/x**y", ignored=["a/xzzy"], included=["a/x/y"])
        self.assert_decisions("**", ignored=["a", "a/b"])

    def test_character_classes(self) -> None:
        self.assert_decisions("f[0-2a]", ignored=["f0", "f2", "fa"], included=["f3", "fb"])
        self.assert_decisions("f[^0-9]", ignored=["fx"], included=["f1"])
        self.assert_decisions("f[]-]", ignored=["f]", "f-"], included=["fx"])
        self.assert_decisions("f[[:digit:][:upper:]]", ignored=["f7", "fQ"], included=["fq"])
        self.assert_decisions("f[\\]]", ignored=["f]"], included=["f\\"])
        self.assert_decisions("f[z-a]", included=["fa", "fm", "fz"])

    def test_escaped_wildcards_are_literal(self) -> None:
        self.assert_decisions("a\\*b", ignored=["a*b"], included=["axb"])
        self.assert_decisions("\\[x]", ignored=["[x]"], included=["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_decisions("a.(b)+$", ignored=["a.(b)+$"], included=["axb"])

    def test_malformed_rules_match_nothing(self) -> None:
        for pattern in ("a[", "a[bc", "a[[:nope:]]", "a\\", "a[\\", "a[b-\\"):
            self.assert_decisions(pattern, included=["a", "a[", "ab", "a\\", pattern])

    def test_many_stars_do_not_backtrack_exponentially(self) -> None:
        self.assertFalse(is_ignored("*a" * 30 + "b", "a" * 200))


class TestDirectoryOnly(MatcherTestCase):
    def test_matches_directories_but_not_files(self) -> None:
        matcher = IgnoreMatcher.from_text("build/")
        self.assertFalse(matcher.is_ignored("build"))
        self.assertTrue(matcher.is_ignored("build", is_dir=True))
        self.assertTrue(matcher.is_ignored("build/"))
        self.assertTrue(matcher.is_ignored("src/build/"))

    def test_covers_everything_below_the_directory(self) -> None:
        self.assert_decisions("build/", ignored=["build/a", "x/build/y/z"], included=["x/build"])

    def test_anchored_directory_rule(self) -> None:
        self.assert_decisions("/out/", ignored=["out/a"], included=["x/out/a", "out"])

    def test_double_star_slash_matches_only_directories(self) -> None:
        self.assert_decisions("**/", ignored=["a/", "a/b"], included=["a"])


class TestNegation(MatcherTestCase):
    def test_last_matching_rule_wins(self) -> None:
        self.assert_decisions("*.log\n!keep.log", ignored=["a.log"], included=["keep.log", "x/keep.log"])
        self.assert_decisions("!keep.log\n*.log", ignored=["keep.log"])

    def test_cannot_reinclude_below_an_ignored_directory(self) -> None:
        self.assert_decisions("logs/\n!logs/keep.log", ignored=["logs/keep.log"])

    def test_can_reinclude_when_only_contents_are_ignored(self) -> None:
        self.assert_decisions("logs/*\n!logs/keep.log", ignored=["logs/a.log"], included=["logs/keep.log"])

    def test_reincluding_the_directory_restores_descent(self) -> None:
        self.assert_decisions(
            "/*\n!/src/\n/src/*\n!/src/pkg/",
            ignored=["README", "src/a.py"],
            included=["src/pkg/a.py"],
        )

    def test_directory_only_negation_does_not_reinclude_files(self) -> None:
        self.assert_decisions("*\n!*/", ignored=["a", "d/a"], included=["d/"])


class TestMatchResult(MatcherTestCase):
    def test_unmatched_path(self) -> None:
        result = IgnoreMatcher.from_text("a").match("b")
        self.assertEqual((result.ignored, result.rule, result.matched_path), (False, None, None))

    def test_reports_negating_rule(self) -> None:
        result = IgnoreMatcher.from_text("*\n!b").match("./b")
        self.assertFalse(result.ignored)
        self.assertEqual((result.path, result.rule.line, result.matched_path), ("b", 2, "b"))

    def test_reports_ignored_parent(self) -> None:
        result = IgnoreMatcher.from_text("vendor/\n!*.py").match("vendor/lib/a.py")
        self.assertTrue(result.ignored)
        self.assertEqual((result.rule.line, result.matched_path), (1, "vendor"))

    def test_rule_matches_ignores_negation_and_parents(self) -> None:
        (rule,) = parse_rules("!a/")
        self.assertTrue(rule.matches("a/"))
        self.assertFalse(rule.matches("a/b"))

    def test_empty_matcher_includes_everything(self) -> None:
        self.assertFalse(IgnoreMatcher().is_ignored("a/b"))


class TestFilter(MatcherTestCase):
    def test_output_is_sorted_unique_and_independent_of_input_order(self) -> None:
        matcher = IgnoreMatcher.from_text("*.pyc\ncache/")
        paths = ["b.py", "a.pyc", "cache/x", "./b.py", "a/", "cache"]
        expected = ("a/", "b.py", "cache")
        self.assertEqual(matcher.filter(paths), expected)
        self.assertEqual(matcher.filter(reversed(paths)), expected)


class TestPathValidation(MatcherTestCase):
    def test_normalizes_dot_and_empty_components(self) -> None:
        self.assertEqual(normalize_path("./a//./b"), ("a/b", False))
        self.assertEqual(normalize_path("a/"), ("a", True))
        self.assertEqual(normalize_path("a/."), ("a", True))

    def test_backslash_is_not_a_separator(self) -> None:
        self.assertEqual(normalize_path("a\\b"), ("a\\b", False))

    def test_invalid_paths_raise(self) -> None:
        for path in ("", ".", "./", "/a", "..", "a/../b", "a\x00b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                IgnoreMatcher().match(path)

    def test_non_string_path_raises(self) -> None:
        with self.assertRaises(TypeError):
            IgnoreMatcher().match(None)


if __name__ == "__main__":
    unittest.main()
