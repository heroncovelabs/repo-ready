import unittest

from repo_ready.env_contract_checker_d27o10c_004 import (
    MASK,
    ContractError,
    ContractReport,
    EnvContract,
    check_env,
    is_sensitive_key,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # display name
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://api.example.com:443/v1"  # type: url
export LOG_LEVEL='info'
GREETING="say \\"hi\\" \\\\ now"
DATABASE_PASSWORD=
API_TOKEN=  # type: secret
"""

# Distinctive raw values; none of them may ever show up in diagnostics.
RAW_PASSWORD = "hunter2-raw-pw"
RAW_TOKEN = "tok-XYZ-987654"
RAW_SECRET_TYPED = "typed-secret-abc"
RAW_SENSITIVE_BAD_INT = "not-an-int-secret"


def contract() -> EnvContract:
    return parse_env_example(EXAMPLE)


def valid_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "API_URL": "https://svc.internal/path",
        "LOG_LEVEL": "debug",
        "GREETING": "hello",
        "DATABASE_PASSWORD": RAW_PASSWORD,
        "API_TOKEN": RAW_TOKEN,
    }


def assert_no_raw(testcase: unittest.TestCase, report: ContractReport, *raw: str) -> None:
    rendered = report.render()
    for finding in report.findings:
        rendered += "\n" + str(finding) + "\n" + (finding.shown or "")
    for value in raw:
        testcase.assertNotIn(value, rendered)


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(contract().specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "LOG_LEVEL", "GREETING", "DATABASE_PASSWORD", "API_TOKEN"],
        )

    def test_skips_comments_and_blank_lines(self) -> None:
        parsed = parse_env_example("# only a comment\n\n   \nA=1\n# trailing\n")
        self.assertEqual(list(parsed.specs), ["A"])
        self.assertEqual(parsed.specs["A"].line, 4)

    def test_double_quoted_value_with_escapes(self) -> None:
        self.assertEqual(contract().specs["GREETING"].example, 'say "hi" \\ now')

    def test_single_quoted_and_export_prefix(self) -> None:
        self.assertEqual(contract().specs["LOG_LEVEL"].example, "info")

    def test_quoted_value_keeps_hash_inside_quotes(self) -> None:
        parsed = parse_env_example('COLOR="#fff"\nTAG=a#b\n')
        self.assertEqual(parsed.specs["COLOR"].example, "#fff")
        self.assertEqual(parsed.specs["TAG"].example, "a#b")

    def test_inline_comment_is_stripped_from_unquoted_value(self) -> None:
        self.assertEqual(contract().specs["APP_NAME"].example, "demo")
        self.assertEqual(contract().specs["PORT"].example, "8080")

    def test_parses_int_bool_url_and_secret_annotations(self) -> None:
        specs = contract().specs
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)

    def test_empty_example_value_is_required_and_non_empty_is_optional(self) -> None:
        specs = contract().specs
        self.assertTrue(specs["DATABASE_PASSWORD"].required)
        self.assertTrue(specs["API_TOKEN"].required)
        self.assertFalse(specs["PORT"].required)

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example("X=1  # type: float\n")

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example("A=1\nA=2\n")

    def test_line_without_equals_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example("JUST_A_WORD\n")

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example('A="open\n')

    def test_parse_error_does_not_echo_line_text(self) -> None:
        with self.assertRaises(ContractError) as ctx:
            parse_env_example(f'BAD-NAME={RAW_PASSWORD}\n')
        self.assertNotIn(RAW_PASSWORD, str(ctx.exception))
        with self.assertRaises(ContractError) as ctx:
            parse_env_example(f'PASS="{RAW_PASSWORD}" junk\n')
        self.assertNotIn(RAW_PASSWORD, str(ctx.exception))


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_passes(self) -> None:
        report = check_env(contract(), valid_candidate())
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: ok")

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = valid_candidate()
        del candidate["PORT"], candidate["DEBUG"], candidate["API_URL"], candidate["LOG_LEVEL"], candidate["GREETING"]
        self.assertTrue(check_env(contract(), candidate).ok)

    def test_optional_key_with_empty_value_skips_type_check(self) -> None:
        candidate = valid_candidate()
        candidate["PORT"] = ""
        self.assertTrue(check_env(contract(), candidate).ok)

    def test_ignore_suppresses_extra_keys(self) -> None:
        candidate = valid_candidate()
        candidate["PATH"] = "/usr/bin"
        self.assertFalse(check_env(contract(), candidate).ok)
        self.assertTrue(check_env(contract(), candidate, ignore=["PATH"]).ok)

    def test_int_accepts_signed_digits(self) -> None:
        for value in ("0", "-5", "+42"):
            with self.subTest(value=value):
                candidate = valid_candidate()
                candidate["PORT"] = value
                self.assertTrue(check_env(contract(), candidate).ok)

    def test_bool_accepts_common_spellings_case_insensitively(self) -> None:
        for value in ("true", "FALSE", "1", "0", "Yes", "no", "on", "OFF"):
            with self.subTest(value=value):
                candidate = valid_candidate()
                candidate["DEBUG"] = value
                self.assertTrue(check_env(contract(), candidate).ok)


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        candidate = valid_candidate()
        del candidate["DATABASE_PASSWORD"]
        report = check_env(contract(), candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing", "DATABASE_PASSWORD")])

    def test_empty_required_key_counts_as_missing(self) -> None:
        candidate = valid_candidate()
        candidate["API_TOKEN"] = ""
        report = check_env(contract(), candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing", "API_TOKEN")])

    def test_missing_optional_key_is_not_reported(self) -> None:
        candidate = valid_candidate()
        del candidate["APP_NAME"]
        self.assertTrue(check_env(contract(), candidate).ok)

    def test_every_missing_required_key_is_reported(self) -> None:
        report = check_env(contract(), {})
        self.assertEqual([f.key for f in report.findings if f.kind == "missing"], ["API_TOKEN", "DATABASE_PASSWORD"])

    def test_extra_undocumented_key_is_reported(self) -> None:
        candidate = valid_candidate()
        candidate["UNDOCUMENTED_FLAG"] = "1"
        report = check_env(contract(), candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra", "UNDOCUMENTED_FLAG")])

    def test_extra_key_is_flagged_even_when_key_looks_sensitive(self) -> None:
        candidate = valid_candidate()
        candidate["NEW_SECRET_KEY"] = RAW_SECRET_TYPED
        report = check_env(contract(), candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra", "NEW_SECRET_KEY")])
        assert_no_raw(self, report, RAW_SECRET_TYPED)

    def test_extra_key_is_not_a_type_error(self) -> None:
        candidate = valid_candidate()
        candidate["PORT_ALT"] = "not-a-number"
        kinds = [f.kind for f in check_env(contract(), candidate).findings]
        self.assertEqual(kinds, ["extra"])


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch_is_reported(self) -> None:
        candidate = valid_candidate()
        candidate["PORT"] = "80a"
        report = check_env(contract(), candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "PORT")])
        self.assertIn("expected int", report.findings[0].message)

    def test_int_rejects_non_plain_digits(self) -> None:
        for value in ("1.5", "1_000", " 3"):
            with self.subTest(value=value):
                candidate = valid_candidate()
                candidate["PORT"] = value
                self.assertFalse(check_env(contract(), candidate).ok)

    def test_bool_mismatch_is_reported(self) -> None:
        candidate = valid_candidate()
        candidate["DEBUG"] = "maybe"
        report = check_env(contract(), candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "DEBUG")])
        self.assertIn("expected bool", report.findings[0].message)

    def test_url_without_scheme_is_reported(self) -> None:
        candidate = valid_candidate()
        candidate["API_URL"] = "api.example.com/v1"
        report = check_env(contract(), candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "API_URL")])
        self.assertIn("expected url", report.findings[0].message)

    def test_url_with_whitespace_or_bad_port_is_reported(self) -> None:
        for value in ("https://exa mple.com", "https://example.com:notaport", "https://"):
            with self.subTest(value=value):
                candidate = valid_candidate()
                candidate["API_URL"] = value
                self.assertFalse(check_env(contract(), candidate).ok)

    def test_multiple_type_errors_are_sorted_by_key(self) -> None:
        candidate = valid_candidate()
        candidate["PORT"] = "x"
        candidate["DEBUG"] = "y"
        keys = [f.key for f in check_env(contract(), candidate).findings]
        self.assertEqual(keys, ["DEBUG", "PORT"])

    def test_non_sensitive_type_error_shows_the_value(self) -> None:
        candidate = valid_candidate()
        candidate["PORT"] = "eighty"
        report = check_env(contract(), candidate)
        self.assertIn("'eighty'", report.findings[0].message)

    def test_secret_annotated_key_has_no_type_check(self) -> None:
        candidate = valid_candidate()
        candidate["API_TOKEN"] = "any text at all !!"
        self.assertTrue(check_env(contract(), candidate).ok)

    def test_unannotated_key_accepts_any_string(self) -> None:
        candidate = valid_candidate()
        candidate["APP_NAME"] = "whatever goes here"
        self.assertTrue(check_env(contract(), candidate).ok)

    def test_mixed_problems_are_all_reported_in_deterministic_order(self) -> None:
        candidate = {"PORT": "bad", "EXTRA": "1"}
        report = check_env(contract(), candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                ("missing", "API_TOKEN"),
                ("missing", "DATABASE_PASSWORD"),
                ("extra", "EXTRA"),
                ("type", "PORT"),
            ],
        )
        self.assertFalse(report.ok)
        self.assertTrue(report.render().startswith("env contract: 4 problem(s)"))


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        for key in ("DB_PASSWORD", "api-key", "CLIENT_SECRET", "GITHUB_TOKEN", "aws_access_key", "PRIVATE_KEY"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_key(key))
        for key in ("PORT", "APP_NAME", "LOG_LEVEL"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_key(key))

    def test_mask_value_hides_content_and_length(self) -> None:
        self.assertEqual(mask_value(RAW_PASSWORD), MASK)
        self.assertEqual(mask_value("x"), MASK)
        self.assertEqual(mask_value(""), "")

    def test_sensitive_type_error_never_shows_raw_value(self) -> None:
        # A sensitive key with a type annotation: a bool-annotated secret-named key.
        spec_text = "DB_PASSWORD_ENABLED=false  # type: bool\n"
        report = check_env(parse_env_example(spec_text), {"DB_PASSWORD_ENABLED": RAW_SENSITIVE_BAD_INT})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "DB_PASSWORD_ENABLED")])
        self.assertEqual(report.findings[0].shown, MASK)
        assert_no_raw(self, report, RAW_SENSITIVE_BAD_INT)

    def test_secret_annotation_masks_value_even_without_sensitive_name(self) -> None:
        # LABEL is not sensitive-named, but its "# type: secret" annotation makes it one.
        spec = parse_env_example("LABEL=  # type: secret\n")
        report = check_env(spec, {"LABEL": RAW_SECRET_TYPED, "OTHER": "1"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra", "OTHER")])
        assert_no_raw(self, report, RAW_SECRET_TYPED)

    def test_sensitive_name_type_error_masks_value_in_message_and_render(self) -> None:
        spec = parse_env_example("API_TOKEN_PORT=1  # type: int\n")
        report = check_env(spec, {"API_TOKEN_PORT": RAW_TOKEN})
        self.assertEqual(len(report.findings), 1)
        self.assertIn("value masked", report.findings[0].message)
        assert_no_raw(self, report, RAW_TOKEN)

    def test_missing_sensitive_key_message_has_no_value(self) -> None:
        report = check_env(contract(), {"APP_NAME": "demo", "API_TOKEN": "", "DATABASE_PASSWORD": ""})
        assert_no_raw(self, report, RAW_TOKEN, RAW_PASSWORD)
        self.assertEqual([f.kind for f in report.findings], ["missing", "missing"])

    def test_extra_sensitive_value_never_rendered(self) -> None:
        candidate = valid_candidate()
        candidate["OLD_PASSWORD"] = RAW_PASSWORD
        report = check_env(contract(), candidate)
        self.assertFalse(report.ok)
        assert_no_raw(self, report, RAW_PASSWORD, RAW_TOKEN)

    def test_full_failing_report_leaks_no_secret_values(self) -> None:
        candidate = valid_candidate()
        candidate["DATABASE_PASSWORD"] = RAW_PASSWORD
        candidate["API_TOKEN"] = RAW_TOKEN
        candidate["PORT"] = "nope"
        candidate["DEBUG"] = "perhaps"
        candidate["API_URL"] = "no-scheme"
        candidate["SHADOW_SECRET"] = RAW_SECRET_TYPED
        report = check_env(contract(), candidate)
        self.assertGreaterEqual(len(report.findings), 3)
        assert_no_raw(self, report, RAW_PASSWORD, RAW_TOKEN, RAW_SECRET_TYPED)

    def test_passing_secret_value_is_not_rendered(self) -> None:
        report = check_env(contract(), valid_candidate())
        assert_no_raw(self, report, RAW_PASSWORD, RAW_TOKEN)


class TestDeterminism(unittest.TestCase):
    def test_repeated_checks_produce_identical_output(self) -> None:
        candidate = {"PORT": "x", "EXTRA_B": "1", "EXTRA_A": "2"}
        first = check_env(contract(), candidate).render()
        second = check_env(contract(), dict(reversed(list(candidate.items())))).render()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
