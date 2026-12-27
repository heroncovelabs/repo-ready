import unittest

from repo_ready.env_contract_checker_d27o9b_042 import (
    MASK,
    EnvContractError,
    check_env_contract,
    format_report,
    is_sensitive_key,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL=https://api.example.com  # type: url
DATABASE_URL=
API_SIGNING=  # type: secret
"""


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_ignored(self):
        contract = parse_env_example("# header\n\n   # indented\nA=1\n")
        self.assertEqual(list(contract.specs), ["A"])

    def test_inline_comment_is_not_part_of_value(self):
        contract = parse_env_example("PORT=8080  # the port\n")
        self.assertEqual(contract.specs["PORT"].default, "8080")
        self.assertIsNone(contract.specs["PORT"].type)


class TestParseQuotedValues(unittest.TestCase):
    def test_double_quoted_value_keeps_hash_and_equals(self):
        contract = parse_env_example('GREETING="hi # there = you"\n')
        self.assertEqual(contract.specs["GREETING"].default, "hi # there = you")

    def test_single_quoted_value_is_unwrapped(self):
        contract = parse_env_example("NAME='my app'\n")
        self.assertEqual(contract.specs["NAME"].default, "my app")

    def test_escaped_quote_inside_quotes(self):
        contract = parse_env_example('QUOTE="say \\"hi\\""\n')
        self.assertEqual(contract.specs["QUOTE"].default, 'say "hi"')

    def test_comment_after_closing_quote_is_allowed(self):
        contract = parse_env_example('NAME="x"  # type: secret\n')
        self.assertEqual(contract.specs["NAME"].default, "x")
        self.assertEqual(contract.specs["NAME"].type, "secret")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example('NAME="oops\n')
        self.assertIn("line 1", str(ctx.exception))

    def test_text_after_closing_quote_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('NAME="a"b\n')


class TestParseTypeAnnotations(unittest.TestCase):
    def test_int_annotation(self):
        self.assertEqual(parse_env_example("PORT=1  # type: int\n").specs["PORT"].type, "int")

    def test_bool_annotation(self):
        self.assertEqual(parse_env_example("DEBUG=0 # type: bool\n").specs["DEBUG"].type, "bool")

    def test_url_annotation(self):
        self.assertEqual(parse_env_example("U=http://a.b  # type: url\n").specs["U"].type, "url")

    def test_secret_annotation(self):
        self.assertEqual(parse_env_example("K=  # type: secret\n").specs["K"].type, "secret")

    def test_unknown_annotation_is_rejected(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("X=1  # type: float\n")
        self.assertIn("line 1", str(ctx.exception))

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_invalid_key_name_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("bad-key=1\n")

    def test_line_without_equals_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("JUSTAWORD\n")

    def test_empty_value_marks_key_required(self):
        contract = parse_env_example(EXAMPLE)
        self.assertTrue(contract.specs["DATABASE_URL"].required)
        self.assertFalse(contract.specs["APP_NAME"].required)


class TestValidConfig(unittest.TestCase):
    def test_fully_valid_config_is_ok(self):
        contract = parse_env_example(EXAMPLE)
        candidate = {
            "APP_NAME": "demo",
            "PORT": "9000",
            "DEBUG": "yes",
            "API_URL": "https://svc.example.org/v1",
            "DATABASE_URL": "postgres://db",
            "API_SIGNING": "abc123",
        }
        report = check_env_contract(contract, candidate)
        self.assertTrue(report.ok)
        self.assertEqual(format_report(report), "env contract: OK")

    def test_optional_key_may_be_absent_or_empty(self):
        contract = parse_env_example(EXAMPLE)
        candidate = {"DATABASE_URL": "x", "API_SIGNING": "s", "PORT": "", "DEBUG": ""}
        self.assertTrue(check_env_contract(contract, candidate).ok)

    def test_negative_int_is_valid(self):
        contract = parse_env_example("N=0  # type: int\n")
        self.assertTrue(check_env_contract(contract, {"N": "-5"}).ok)


class TestMissingKeys(unittest.TestCase):
    def test_absent_required_key_is_reported(self):
        contract = parse_env_example("DATABASE_URL=\nAPP=x\n")
        report = check_env_contract(contract, {"APP": "y"})
        self.assertEqual(report.missing_required, ("DATABASE_URL",))
        self.assertFalse(report.ok)

    def test_empty_required_key_counts_as_missing(self):
        contract = parse_env_example("DATABASE_URL=\n")
        report = check_env_contract(contract, {"DATABASE_URL": ""})
        self.assertEqual(report.missing_required, ("DATABASE_URL",))

    def test_missing_optional_key_is_not_reported(self):
        contract = parse_env_example("APP=default\n")
        self.assertTrue(check_env_contract(contract, {}).ok)

    def test_missing_keys_are_sorted(self):
        contract = parse_env_example("Z=\nA=\nM=\n")
        report = check_env_contract(contract, {})
        self.assertEqual(report.missing_required, ("A", "M", "Z"))

    def test_extra_undocumented_key_is_reported(self):
        contract = parse_env_example("A=1\n")
        report = check_env_contract(contract, {"A": "1", "ZED": "2", "BETA": "3"})
        self.assertEqual(report.extra_keys, ("BETA", "ZED"))
        self.assertFalse(report.ok)

    def test_extra_key_output_names_key_only(self):
        contract = parse_env_example("A=1\n")
        text = format_report(check_env_contract(contract, {"A": "1", "UNDOC": "visible-value"}))
        self.assertIn("undocumented extra: UNDOC", text)
        self.assertNotIn("visible-value", text)


class TestTypeErrors(unittest.TestCase):
    def test_bad_int_is_reported(self):
        contract = parse_env_example("PORT=1  # type: int\n")
        report = check_env_contract(contract, {"PORT": "80a"})
        self.assertEqual(len(report.type_errors), 1)
        self.assertEqual(report.type_errors[0].key, "PORT")
        self.assertEqual(report.type_errors[0].expected, "int")

    def test_bad_bool_is_reported(self):
        contract = parse_env_example("DEBUG=false  # type: bool\n")
        report = check_env_contract(contract, {"DEBUG": "maybe"})
        self.assertEqual([issue.key for issue in report.type_errors], ["DEBUG"])

    def test_url_without_scheme_is_reported(self):
        contract = parse_env_example("U=http://x  # type: url\n")
        report = check_env_contract(contract, {"U": "example.com"})
        self.assertEqual([issue.expected for issue in report.type_errors], ["url"])

    def test_valid_values_for_each_type_pass(self):
        contract = parse_env_example(
            "I=0 # type: int\nB=0 # type: bool\nU=http://a # type: url\nS=x # type: secret\n"
        )
        candidate = {"I": "42", "B": "TRUE", "U": "https://a.b/c", "S": "tok"}
        self.assertTrue(check_env_contract(contract, candidate).ok)

    def test_non_sensitive_type_error_shows_value(self):
        contract = parse_env_example("PORT=1  # type: int\n")
        report = check_env_contract(contract, {"PORT": "eighty"})
        self.assertEqual(report.type_errors[0].shown, "eighty")
        self.assertIn("got eighty", format_report(report))

    def test_type_errors_are_sorted_by_key(self):
        contract = parse_env_example("B=1 # type: int\nA=1 # type: int\n")
        report = check_env_contract(contract, {"A": "x", "B": "y"})
        self.assertEqual([i.key for i in report.type_errors], ["A", "B"])


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_key_is_sensitive_in_contract(self):
        contract = parse_env_example("LICENSE=  # type: secret\n")
        self.assertTrue(contract.specs["LICENSE"].sensitive)

    def test_secret_annotated_extra_value_is_not_in_report(self):
        contract = parse_env_example("A=1\n")
        report = check_env_contract(contract, {"A": "1", "LICENSE": "lic-raw-value"})
        self.assertNotIn("lic-raw-value", format_report(report))

    def test_sensitive_named_type_error_is_masked(self):
        contract = parse_env_example("PRIVATE_KEY=  # type: url\n")
        report = check_env_contract(contract, {"PRIVATE_KEY": "hunter2-raw"})
        self.assertNotIn("hunter2-raw", format_report(report))
        self.assertEqual(report.type_errors[0].shown, MASK)

    def test_secret_annotation_marks_only_that_key(self):
        contract = parse_env_example("SHARED=1  # type: secret\nN=1 # type: int\n")
        self.assertTrue(contract.specs["SHARED"].sensitive)
        self.assertFalse(contract.specs["N"].sensitive)

    def test_empty_secret_is_missing_not_leaked(self):
        contract = parse_env_example("TOKEN_X=  # type: secret\n")
        report = check_env_contract(contract, {"TOKEN_X": ""})
        self.assertEqual(report.missing_required, ("TOKEN_X",))

    def test_sensitive_named_key_masked_on_type_error(self):
        contract = parse_env_example("DB_PASSWORD=  # type: url\n")
        report = check_env_contract(contract, {"DB_PASSWORD": "p@ss-SECRET-value"})
        text = format_report(report)
        self.assertNotIn("p@ss-SECRET-value", text)
        self.assertEqual(report.type_errors[0].shown, MASK)

    def test_sensitive_named_extra_key_value_not_shown(self):
        contract = parse_env_example("A=1\n")
        report = check_env_contract(contract, {"A": "1", "STRIPE_API_KEY": "sk-live-123"})
        self.assertNotIn("sk-live-123", format_report(report))

    def test_sensitive_name_detection(self):
        for key in ("DB_PASSWORD", "api_key", "AUTH_TOKEN", "clientSecret", "PRIVATE_KEY", "ACCESS_KEY_ID"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_key(key))
        for key in ("PORT", "APP_NAME", "DATABASE_URL", "DEBUG"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_key(key))

    def test_mask_value_hides_sensitive_and_passes_plain(self):
        self.assertEqual(mask_value("DB_PASSWORD", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "abc"), "abc")
        self.assertEqual(mask_value("PORT", "abc", sensitive=True), MASK)

    def test_mask_value_truncates_long_plain_values(self):
        shown = mask_value("NOTE", "x" * 200)
        self.assertTrue(shown.endswith("..."))
        self.assertLess(len(shown), 100)

    def test_parse_error_does_not_echo_raw_value(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("API_TOKEN=\"abc-raw-secret\n")
        self.assertNotIn("abc-raw-secret", str(ctx.exception))

    def test_sensitive_key_masked_in_format_report_for_int_error(self):
        contract = parse_env_example("API_TOKEN=  # type: int\n")
        report = check_env_contract(contract, {"API_TOKEN": "raw-token-material"})
        self.assertNotIn("raw-token-material", format_report(report))
        self.assertIn(f"got {MASK}", format_report(report))


class TestFormatReport(unittest.TestCase):
    def test_failure_lines_are_deterministic(self):
        contract = parse_env_example("DB=\nPORT=1 # type: int\n")
        report = check_env_contract(contract, {"PORT": "x", "EXTRA": "1"})
        self.assertEqual(
            format_report(report),
            "env contract: FAILED\n"
            "missing required: DB\n"
            "undocumented extra: EXTRA\n"
            "type mismatch: PORT expected int, got x",
        )


if __name__ == "__main__":
    unittest.main()
