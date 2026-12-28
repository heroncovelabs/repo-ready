import unittest

from repo_ready.d28a_path_allowlist_074 import (
    PathAllowlist,
    PathAllowlistError,
    PathDecision,
    PathRule,
    compile_rule,
    evaluate_paths,
    filter_allowed_paths,
    normalize_repo_path,
)


class NormalizeTests(unittest.TestCase):
    def test_plain_path_unchanged(self) -> None:
        self.assertEqual(normalize_repo_path("src/a.py"), "src/a.py")

    def test_leading_dot_slash_removed(self) -> None:
        self.assertEqual(normalize_repo_path("./src/a.py"), "src/a.py")

    def test_repeated_slashes_removed(self) -> None:
        self.assertEqual(normalize_repo_path("src//pkg///a.py"), "src/pkg/a.py")

    def test_trailing_slash_removed(self) -> None:
        self.assertEqual(normalize_repo_path("src/pkg/"), "src/pkg")

    def test_inner_dot_segments_removed(self) -> None:
        self.assertEqual(normalize_repo_path("src/./pkg/./a.py"), "src/pkg/a.py")

    def test_single_character_name_is_valid(self) -> None:
        self.assertEqual(normalize_repo_path("a"), "a")

    def test_dotfile_name_is_not_traversal(self) -> None:
        self.assertEqual(normalize_repo_path(".github/x.yml"), ".github/x.yml")

    def test_dotdot_inside_name_is_not_traversal(self) -> None:
        self.assertEqual(normalize_repo_path("a..b/c..d"), "a..b/c..d")

    def test_non_string_rejected(self) -> None:
        for bad in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "string"):
                normalize_repo_path(bad)  # type: ignore[arg-type]

    def test_empty_and_whitespace_rejected(self) -> None:
        for bad in ("", "   ", "\t"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "non-empty"):
                normalize_repo_path(bad)

    def test_root_only_rejected(self) -> None:
        for bad in (".", "./", "././"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "below"):
                normalize_repo_path(bad)

    def test_parent_traversal_rejected(self) -> None:
        for bad in ("..", "../a.py", "src/../a.py", "src/pkg/../../x", "a/.."):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, r"'\.\.'"):
                normalize_repo_path(bad)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "absolute"):
            normalize_repo_path("/etc/passwd")

    def test_drive_letter_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_repo_path("C:/x/a.py")

    def test_backslash_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "POSIX"):
            normalize_repo_path("src\\a.py")

    def test_nul_byte_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_repo_path("src/a\x00.py")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


class RuleTests(unittest.TestCase):
    def test_star_matches_one_segment(self) -> None:
        rule = compile_rule("src/*.py")
        self.assertTrue(rule.matches("src/a.py"))
        self.assertFalse(rule.matches("src/pkg/a.py"))

    def test_star_does_not_match_empty_name_across_levels(self) -> None:
        self.assertFalse(compile_rule("src/*/x.py").matches("src/x.py"))

    def test_question_mark_matches_single_char(self) -> None:
        rule = compile_rule("docs/?.md")
        self.assertTrue(rule.matches("docs/a.md"))
        self.assertFalse(rule.matches("docs/ab.md"))
        self.assertFalse(rule.matches("docs/.md"))

    def test_bracket_class(self) -> None:
        rule = compile_rule("v[0-9].txt")
        self.assertTrue(rule.matches("v3.txt"))
        self.assertFalse(rule.matches("va.txt"))

    def test_negated_bracket_class(self) -> None:
        rule = compile_rule("v[!0-9].txt")
        self.assertTrue(rule.matches("va.txt"))
        self.assertFalse(rule.matches("v3.txt"))

    def test_globstar_matches_zero_segments(self) -> None:
        self.assertTrue(compile_rule("src/**/a.py").matches("src/a.py"))

    def test_globstar_matches_many_segments(self) -> None:
        self.assertTrue(compile_rule("src/**/a.py").matches("src/x/y/z/a.py"))

    def test_leading_globstar(self) -> None:
        rule = compile_rule("**/conftest.py")
        self.assertTrue(rule.matches("conftest.py"))
        self.assertTrue(rule.matches("tests/unit/conftest.py"))
        self.assertFalse(rule.matches("tests/unit/conftest.pyc"))

    def test_trailing_globstar(self) -> None:
        rule = compile_rule("src/**")
        self.assertTrue(rule.matches("src/a/b.py"))
        self.assertFalse(rule.matches("other/a.py"))

    def test_globstar_inside_segment_is_plain_star(self) -> None:
        # "a**" is not the recursive token; it behaves like "a*" for one segment.
        rule = compile_rule("src/a**")
        self.assertTrue(rule.matches("src/abc"))
        self.assertFalse(rule.matches("src/a/b"))

    def test_literal_pattern_exact_only(self) -> None:
        rule = compile_rule("src/a.py")
        self.assertTrue(rule.matches("src/a.py"))
        self.assertFalse(rule.matches("src/a.py.bak"))
        self.assertFalse(rule.matches("src"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(compile_rule("src/A.py").matches("src/a.py"))

    def test_pattern_is_normalized(self) -> None:
        rule = compile_rule("./src//*.py/")
        self.assertEqual(rule.pattern, "src/*.py")
        self.assertTrue(rule.matches("src/a.py"))

    def test_matches_normalizes_path(self) -> None:
        self.assertTrue(compile_rule("src/*.py").matches("./src/a.py"))

    def test_matches_rejects_traversal_path(self) -> None:
        with self.assertRaises(PathAllowlistError):
            compile_rule("src/*").matches("src/../etc/passwd")

    def test_pattern_empty_rejected(self) -> None:
        for bad in ("", "./", "."):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                compile_rule(bad)

    def test_pattern_traversal_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"'\.\.'"):
            compile_rule("src/../*")

    def test_pattern_absolute_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "absolute"):
            compile_rule("/src/*")

    def test_pattern_non_string_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "string"):
            compile_rule(42)  # type: ignore[arg-type]

    def test_rule_is_frozen_dataclass(self) -> None:
        rule = compile_rule("a/*")
        self.assertIsInstance(rule, PathRule)
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class AllowlistTests(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist.from_patterns(
            allow=["src/**", "tests/test_*.py", "README.md"],
            deny=["src/generated/**", "src/**/secret*"],
        )

    def test_allowed_by_glob(self) -> None:
        self.assertEqual(self.allowlist.decide("src/pkg/a.py"), PathDecision("src/pkg/a.py", True, "allowed"))

    def test_allowed_literal(self) -> None:
        self.assertTrue(self.allowlist.is_allowed("README.md"))

    def test_not_allowlisted(self) -> None:
        self.assertEqual(
            self.allowlist.decide("docs/x.md"),
            PathDecision("docs/x.md", False, "not allowlisted"),
        )

    def test_deny_overrides_allow(self) -> None:
        self.assertEqual(
            self.allowlist.decide("src/generated/x.py"),
            PathDecision("src/generated/x.py", False, "denied"),
        )

    def test_deny_pattern_with_globstar_in_middle(self) -> None:
        self.assertFalse(self.allowlist.is_allowed("src/pkg/secret_key.txt"))
        self.assertTrue(self.allowlist.is_allowed("src/pkg/public.txt"))

    def test_deny_applies_to_literal_allow(self) -> None:
        allowlist = PathAllowlist.from_patterns(allow=["a.py"], deny=["a.py"])
        self.assertEqual(allowlist.decide("a.py").reason, "denied")

    def test_empty_allowlist_allows_nothing(self) -> None:
        empty = PathAllowlist.from_patterns()
        self.assertFalse(empty.is_allowed("a.py"))
        self.assertEqual(empty.decide("a.py").reason, "not allowlisted")

    def test_deny_only_allows_nothing(self) -> None:
        self.assertFalse(PathAllowlist.from_patterns(deny=["a/**"]).is_allowed("b/c.py"))

    def test_allow_star_star_allows_all_nested(self) -> None:
        allowlist = PathAllowlist.from_patterns(allow=["**"])
        self.assertTrue(allowlist.is_allowed("x"))
        self.assertTrue(allowlist.is_allowed("a/b/c/d.txt"))

    def test_decide_normalizes_input(self) -> None:
        self.assertEqual(self.allowlist.decide("./src//pkg/a.py/").path, "src/pkg/a.py")

    def test_decide_rejects_traversal(self) -> None:
        with self.assertRaises(PathAllowlistError):
            self.allowlist.decide("src/../../etc/passwd")

    def test_allowlist_patterns_sorted_and_deduplicated(self) -> None:
        a = PathAllowlist.from_patterns(allow=["b/*", "a/*", "./a/*"], deny=["z", "y"])
        self.assertEqual([r.pattern for r in a.allow], ["a/*", "b/*"])
        self.assertEqual([r.pattern for r in a.deny], ["y", "z"])

    def test_equal_inputs_give_equal_allowlists(self) -> None:
        a = PathAllowlist.from_patterns(allow=["b", "a"])
        b = PathAllowlist.from_patterns(allow=["a", "b"])
        self.assertEqual(a, b)

    def test_string_instead_of_sequence_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            PathAllowlist.from_patterns(allow="src/*")  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            PathAllowlist.from_patterns(deny="src/*")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "sequence"):
            PathAllowlist.from_patterns(allow=3)  # type: ignore[arg-type]

    def test_malformed_entry_reports_field_and_cause(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"invalid allow entry.*absolute"):
            PathAllowlist.from_patterns(allow=["src/*", "/abs"])
        with self.assertRaisesRegex(PathAllowlistError, r"invalid deny entry.*'\.\.'"):
            PathAllowlist.from_patterns(deny=["../x"])

    def test_malformed_entry_none_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "invalid allow entry"):
            PathAllowlist.from_patterns(allow=[None])  # type: ignore[list-item]

    def test_direct_construction_validates_types(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "tuple of PathRule"):
            PathAllowlist(allow=("src/*",))  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "deny must be"):
            PathAllowlist(allow=(), deny=[compile_rule("a")])  # type: ignore[arg-type]


class EvaluateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist.from_patterns(allow=["src/**"], deny=["src/private/**"])

    def test_empty_input_gives_empty_output(self) -> None:
        self.assertEqual(evaluate_paths([], self.allowlist), ())
        self.assertEqual(filter_allowed_paths([], self.allowlist), ())

    def test_output_sorted_by_path(self) -> None:
        result = evaluate_paths(["src/z.py", "docs/a.md", "src/a.py"], self.allowlist)
        self.assertEqual([d.path for d in result], ["docs/a.md", "src/a.py", "src/z.py"])

    def test_duplicates_collapse_after_normalization(self) -> None:
        result = evaluate_paths(["./src/a.py", "src//a.py", "src/a.py"], self.allowlist)
        self.assertEqual(result, (PathDecision("src/a.py", True, "allowed"),))

    def test_output_independent_of_input_order(self) -> None:
        paths = ["src/b.py", "src/private/k", "docs/x", "src/a.py"]
        self.assertEqual(
            evaluate_paths(paths, self.allowlist),
            evaluate_paths(list(reversed(paths)), self.allowlist),
        )

    def test_filter_returns_only_allowed_sorted(self) -> None:
        paths = ["src/c.py", "src/private/k", "docs/x", "src/a.py"]
        self.assertEqual(
            filter_allowed_paths(paths, self.allowlist),
            ("src/a.py", "src/c.py"),
        )

    def test_generator_input_accepted(self) -> None:
        gen = (p for p in ["src/a.py", "x"])
        self.assertEqual(len(evaluate_paths(gen, self.allowlist)), 2)

    def test_one_bad_path_fails_whole_batch(self) -> None:
        with self.assertRaises(PathAllowlistError):
            evaluate_paths(["src/a.py", "../evil"], self.allowlist)

    def test_non_string_item_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "string"):
            evaluate_paths(["src/a.py", None], self.allowlist)  # type: ignore[list-item]

    def test_single_string_input_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            evaluate_paths("src/a.py", self.allowlist)  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            filter_allowed_paths("src/a.py", self.allowlist)  # type: ignore[arg-type]

    def test_non_iterable_input_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable"):
            evaluate_paths(5, self.allowlist)  # type: ignore[arg-type]

    def test_wrong_allowlist_type_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a PathAllowlist"):
            evaluate_paths(["a"], ["src/*"])  # type: ignore[arg-type]

    def test_decision_ordering_is_deterministic(self) -> None:
        a = PathDecision("a", True, "allowed")
        b = PathDecision("a", False, "denied")
        self.assertEqual(sorted([a, b]), [b, a])


if __name__ == "__main__":
    unittest.main()
