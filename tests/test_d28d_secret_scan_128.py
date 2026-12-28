import math
import unittest

from repo_ready.d28d_secret_scan_128 import (
    DEFAULT_RULES,
    MAX_ENTROPY_BITS,
    REDACTED,
    SecretFinding,
    TokenRule,
    scan_lines,
    scan_text,
    shannon_entropy,
)

# Secret-shaped fixtures are built at run time so no credential literal appears in this file.
AWS_PREFIX = "AK" + "IA"
AWS_KEY = AWS_PREFIX + "IOSFODNN7" + "EXAMPLE"  # 20 characters
GITHUB_PAT = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"  # 40 characters
SLACK_TOKEN = "xo" + "xb-" + "1" * 12
HIGH_ENTROPY = "Q9x7Lm2Kd8Ptz4Rw1Vb6Nc3Zs5Hj0Gf"  # 32 characters, entropy above 4.0
LOW_ENTROPY = "a" * 32


class TestShannonEntropy(unittest.TestCase):
    def test_empty_string_has_zero_entropy(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)

    def test_single_repeated_character_has_zero_entropy(self) -> None:
        self.assertEqual(shannon_entropy("aaaa"), 0.0)

    def test_two_equal_halves_have_one_bit(self) -> None:
        self.assertAlmostEqual(shannon_entropy("ab"), 1.0)

    def test_four_distinct_characters_have_two_bits(self) -> None:
        self.assertAlmostEqual(shannon_entropy("abcd"), 2.0)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"abc", 123, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                shannon_entropy(bad)  # type: ignore[arg-type]


class TestTokenRuleValidation(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        rule = TokenRule(name="x")
        self.assertEqual((rule.prefix, rule.min_length, rule.min_entropy), ("", 1, 0.0))

    def test_name_must_be_non_empty_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenRule(name=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenRule(name="")

    def test_prefix_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenRule(name="x", prefix=AWS_PREFIX.encode())  # type: ignore[arg-type]

    def test_min_length_must_be_int_not_bool(self) -> None:
        for bad in (True, 2.0, "8", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenRule(name="x", min_length=bad)  # type: ignore[arg-type]

    def test_min_length_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            TokenRule(name="x", min_length=0)
        with self.assertRaises(ValueError):
            TokenRule(name="x", min_length=-3)

    def test_min_entropy_must_be_number_not_bool(self) -> None:
        for bad in (True, "3.0", None, [1.0]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenRule(name="x", min_entropy=bad)  # type: ignore[arg-type]

    def test_min_entropy_must_be_finite(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenRule(name="x", min_entropy=bad)

    def test_min_entropy_huge_int_is_range_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            TokenRule(name="x", min_entropy=10**400)
        with self.assertRaises(ValueError):
            TokenRule(name="x", min_entropy=-(10**400))

    def test_min_entropy_range_bounds(self) -> None:
        self.assertEqual(TokenRule(name="x", min_entropy=0).min_entropy, 0)
        self.assertEqual(TokenRule(name="x", min_entropy=MAX_ENTROPY_BITS).min_entropy, MAX_ENTROPY_BITS)
        with self.assertRaises(ValueError):
            TokenRule(name="x", min_entropy=-0.1)
        with self.assertRaises(ValueError):
            TokenRule(name="x", min_entropy=MAX_ENTROPY_BITS + 0.1)


class TestScanLinesHappyPath(unittest.TestCase):
    def test_empty_lines_sequence_has_no_findings(self) -> None:
        self.assertEqual(scan_lines([]), [])

    def test_empty_string_line_has_no_findings(self) -> None:
        self.assertEqual(scan_lines([""]), [])

    def test_plain_text_has_no_findings(self) -> None:
        self.assertEqual(scan_lines(["hello world", "def f(x): return x + 1"]), [])

    def test_empty_rules_produce_no_findings(self) -> None:
        self.assertEqual(scan_lines([AWS_KEY], rules=()), [])

    def test_aws_key_is_reported_with_position(self) -> None:
        findings = scan_lines([f"key = {AWS_KEY}"])
        self.assertEqual(
            findings,
            [
                SecretFinding(
                    line_number=1,
                    column=7,
                    rule="aws-access-key-id",
                    token_length=20,
                    redacted_line=f"key = {REDACTED}",
                )
            ],
        )

    def test_github_token_matches_prefix_rule(self) -> None:
        findings = scan_lines([GITHUB_PAT])
        self.assertEqual([f.rule for f in findings], ["github-token"])

    def test_oauth_token_matches_its_own_rule(self) -> None:
        findings = scan_lines(["gh" + "o_" + "Z" * 36])
        self.assertEqual([f.rule for f in findings], ["github-oauth-token"])

    def test_slack_token_matches_prefix_rule(self) -> None:
        findings = scan_lines([SLACK_TOKEN])
        self.assertEqual([f.rule for f in findings], ["slack-token"])

    def test_high_entropy_token_matches_entropy_rule(self) -> None:
        findings = scan_lines([HIGH_ENTROPY])
        self.assertEqual([f.rule for f in findings], ["high-entropy-token"])

    def test_low_entropy_token_of_same_length_is_ignored(self) -> None:
        self.assertEqual(scan_lines([LOW_ENTROPY]), [])

    def test_token_chars_include_dot_slash_equals_and_dash(self) -> None:
        token = "Q9x7Lm2Kd8Ptz4Rw1Vb6Nc3Zs5Hj0Gf/+=.-"
        findings = scan_lines([token])
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].token_length, len(token))

    def test_whitespace_separates_tokens(self) -> None:
        findings = scan_lines([f"{AWS_KEY} {SLACK_TOKEN}"])
        self.assertEqual([f.column for f in findings], [1, len(AWS_KEY) + 2])

    def test_redaction_keeps_surrounding_text(self) -> None:
        findings = scan_lines([f'token="{GITHUB_PAT}";'])
        self.assertEqual(findings[0].redacted_line, f'token="{REDACTED}";')

    def test_each_token_reported_once_by_first_matching_rule(self) -> None:
        rules = (
            TokenRule(name="first", prefix=AWS_PREFIX, min_length=20),
            TokenRule(name="second", min_length=20, min_entropy=3.0),
        )
        findings = scan_lines([AWS_KEY], rules=rules)
        self.assertEqual([f.rule for f in findings], ["first"])

    def test_rule_order_decides_the_reported_name(self) -> None:
        rules = (
            TokenRule(name="entropy", min_length=20, min_entropy=3.0),
            TokenRule(name="prefix", prefix=AWS_PREFIX, min_length=20),
        )
        findings = scan_lines([AWS_KEY], rules=rules)
        self.assertEqual([f.rule for f in findings], ["entropy"])

    def test_multiple_tokens_on_one_line_share_redacted_line(self) -> None:
        findings = scan_lines([f"{AWS_KEY} and {GITHUB_PAT}"])
        self.assertEqual(len(findings), 2)
        self.assertEqual(findings[0].redacted_line, f"{REDACTED} and {REDACTED}")
        self.assertEqual(findings[1].redacted_line, f"{REDACTED} and {REDACTED}")

    def test_raw_secret_never_appears_in_findings(self) -> None:
        findings = scan_lines([f"a {AWS_KEY} b", f"{GITHUB_PAT}"])
        rendered = repr(findings)
        self.assertNotIn(AWS_KEY, rendered)
        self.assertNotIn(GITHUB_PAT, rendered)


class TestScanLinesOrderingAndBoundaries(unittest.TestCase):
    def test_findings_sorted_by_line_then_column(self) -> None:
        lines = [f"{SLACK_TOKEN} {AWS_KEY}", "clean", f"{GITHUB_PAT}"]
        findings = scan_lines(lines)
        self.assertEqual(
            [(f.line_number, f.column) for f in findings],
            [(1, 1), (1, 1 + len(SLACK_TOKEN) + 1), (3, 1)],
        )

    def test_same_input_gives_same_output(self) -> None:
        lines = [f"{AWS_KEY} {GITHUB_PAT}", HIGH_ENTROPY]
        self.assertEqual(scan_lines(lines), scan_lines(list(lines)))

    def test_line_numbers_start_at_one(self) -> None:
        findings = scan_lines(["clean", "clean", AWS_KEY])
        self.assertEqual(findings[0].line_number, 3)

    def test_token_exactly_at_min_length_matches(self) -> None:
        rules = (TokenRule(name="exact", prefix="ab", min_length=5),)
        self.assertEqual([f.rule for f in scan_lines(["ab123"], rules=rules)], ["exact"])

    def test_token_one_below_min_length_is_ignored(self) -> None:
        rules = (TokenRule(name="exact", prefix="ab", min_length=5),)
        self.assertEqual(scan_lines(["ab12"], rules=rules), [])

    def test_entropy_exactly_at_threshold_matches(self) -> None:
        rules = (TokenRule(name="ent", min_length=4, min_entropy=2.0),)
        self.assertEqual(len(scan_lines(["abcd"], rules=rules)), 1)

    def test_entropy_just_above_threshold_is_ignored(self) -> None:
        rules = (TokenRule(name="ent", min_length=4, min_entropy=2.0001),)
        self.assertEqual(scan_lines(["abcd"], rules=rules), [])

    def test_prefix_is_case_sensitive(self) -> None:
        rules = (TokenRule(name="p", prefix=AWS_PREFIX, min_length=20),)
        self.assertEqual(scan_lines([AWS_KEY.lower()], rules=rules), [])

    def test_punctuation_splits_tokens(self) -> None:
        rules = (TokenRule(name="p", prefix=AWS_PREFIX, min_length=20),)
        self.assertEqual(scan_lines([f"({AWS_KEY})"], rules=rules)[0].column, 2)
        self.assertEqual(scan_lines([f"x,{AWS_KEY}"], rules=rules)[0].column, 3)

    def test_empty_token_prefix_rule_with_zero_entropy_matches_any_long_token(self) -> None:
        rules = (TokenRule(name="any", min_length=3),)
        self.assertEqual(len(scan_lines(["abc def"], rules=rules)), 2)

    def test_default_rules_are_a_tuple_of_token_rules(self) -> None:
        self.assertIsInstance(DEFAULT_RULES, tuple)
        self.assertTrue(all(isinstance(r, TokenRule) for r in DEFAULT_RULES))


class TestAllowlist(unittest.TestCase):
    def test_allowlisted_fixture_is_not_reported(self) -> None:
        self.assertEqual(scan_lines([AWS_KEY], allowlist=[AWS_KEY]), [])

    def test_allowlist_matches_whole_token_only(self) -> None:
        findings = scan_lines([AWS_KEY + "X"], allowlist=[AWS_KEY])
        self.assertEqual([f.rule for f in findings], ["aws-access-key-id"])
        findings = scan_lines([f"{AWS_KEY} {GITHUB_PAT}"], allowlist=[AWS_KEY])
        self.assertEqual([f.rule for f in findings], ["github-token"])

    def test_allowlist_accepts_any_iterable_and_empty(self) -> None:
        self.assertEqual(len(scan_lines([AWS_KEY], allowlist=())), 1)
        self.assertEqual(scan_lines([AWS_KEY], allowlist=frozenset({AWS_KEY})), [])
        self.assertEqual(scan_lines([AWS_KEY], allowlist=(x for x in [AWS_KEY])), [])

    def test_allowlist_entry_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=[AWS_KEY, 5])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=[[AWS_KEY]])  # type: ignore[list-item]

    def test_allowlist_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=AWS_KEY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=b"x")  # type: ignore[arg-type]


class TestScanLinesInvalidInput(unittest.TestCase):
    def test_lines_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(AWS_KEY)  # type: ignore[arg-type]

    def test_lines_must_not_be_none_or_bytes(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(b"abc")  # type: ignore[arg-type]

    def test_non_str_record_is_rejected_even_if_others_are_fine(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["clean", ["nested", "list"]])  # type: ignore[list-item]

    def test_non_str_record_after_secret_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY, None])  # type: ignore[list-item]

    def test_bytes_record_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_PREFIX.encode()])  # type: ignore[list-item]

    def test_line_with_newline_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["a\nb"])
        with self.assertRaises(ValueError):
            scan_lines(["clean", "a\rb"])

    def test_rules_must_be_token_rules(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], rules=[AWS_PREFIX])  # type: ignore[list-item]

    def test_rules_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], rules=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], rules=AWS_PREFIX)  # type: ignore[arg-type]

    def test_duplicate_rule_names_are_rejected(self) -> None:
        rules = (TokenRule(name="dup", prefix="A"), TokenRule(name="dup", prefix="B"))
        with self.assertRaises(ValueError):
            scan_lines([AWS_KEY], rules=rules)


class TestScanText(unittest.TestCase):
    def test_empty_text_has_no_findings(self) -> None:
        self.assertEqual(scan_text(""), [])

    def test_splits_on_lf_crlf_and_cr(self) -> None:
        text = f"clean\r\n{AWS_KEY}\r{GITHUB_PAT}\n"
        findings = scan_text(text)
        self.assertEqual([(f.line_number, f.rule) for f in findings], [(2, "aws-access-key-id"), (3, "github-token")])

    def test_trailing_newline_does_not_create_extra_line(self) -> None:
        self.assertEqual(scan_text("a\n"), scan_lines(["a"]))

    def test_text_must_be_str(self) -> None:
        for bad in (None, AWS_PREFIX.encode(), ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                scan_text(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
