import unittest

from repo_ready.env_contract_checker_d25o6b_054 import (
    MASK,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool
BASE_URL="https://example.test/api"  # type: url
DATABASE_URL=
export API_TOKEN=  # type: secret
GREETING='hello # not a comment'
"""

SECRET_VALUE = "hunter2-super-secret"


def candidate(**overrides):
    base = {
        "APP_NAME": "prod",
        "PORT": "443",
        "DEBUG": "yes",
        "BASE_URL": "https://api.example.org",
        "DATABASE_URL": "postgres://db/prod",
        "API_TOKEN": SECRET_VALUE,
        "GREETING": "hi",
    }
    base.update(overrides)
    return base


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        specs = parse_env_example("# only a comment\n\nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_export_prefix_is_accepted(self):
        self.assertEqual(parse_env_example("export A=1")["A"].default, "1")

    def test_double_quoted_value_is_unwrapped(self):
        self.assertEqual(parse_env_example(EXAMPLE)["BASE_URL"].default, "https://example.test/api")

    def test_hash_inside_quotes_is_not_a_comment(self):
        self.assertEqual(parse_env_example(EXAMPLE)["GREETING"].default, "hello # not a comment")

    def test_inline_comment_is_stripped_from_unquoted_value(self):
        self.assertEqual(parse_env_example(EXAMPLE)["PORT"].default, "8080")

    def test_type_annotations_are_read(self):
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["BASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)

    def test_empty_example_value_means_required(self):
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["DATABASE_URL"].required)
        self.assertFalse(specs["APP_NAME"].required)

    def test_secret_annotation_and_sensitive_name_mark_secret(self):
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["API_TOKEN"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1  # type: float")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_line_without_equals_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("NOT_A_PAIR\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops\n')


class ValidConfigTests(unittest.TestCase):
    def test_complete_valid_config_passes(self):
        report = check_env_contract(EXAMPLE, candidate())
        self.assertTrue(report.ok, report.render())
        self.assertEqual(report.render(), "env contract: ok")

    def test_optional_keys_may_be_omitted(self):
        values = candidate()
        del values["APP_NAME"]
        del values["GREETING"]
        self.assertTrue(check_env_contract(EXAMPLE, values).ok)

    def test_empty_optional_value_skips_type_check(self):
        self.assertTrue(check_env_contract(EXAMPLE, candidate(PORT="")).ok)

    def test_valid_bool_spellings_are_accepted(self):
        for word in ("true", "FALSE", "1", "0", "yes", "no", "on", "off"):
            with self.subTest(word=word):
                self.assertTrue(check_env_contract(EXAMPLE, candidate(DEBUG=word)).ok)

    def test_signed_int_is_accepted(self):
        self.assertTrue(check_env_contract(EXAMPLE, candidate(PORT="-5")).ok)


class MissingKeyTests(unittest.TestCase):
    def test_missing_required_key_is_reported(self):
        values = candidate()
        del values["DATABASE_URL"]
        report = check_env_contract(EXAMPLE, values)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing", "DATABASE_URL")])

    def test_empty_required_value_counts_as_missing(self):
        report = check_env_contract(EXAMPLE, candidate(DATABASE_URL=""))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing", "DATABASE_URL")])

    def test_undocumented_extra_key_is_reported(self):
        report = check_env_contract(EXAMPLE, candidate(UNLISTED_FLAG="1"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra", "UNLISTED_FLAG")])

    def test_findings_are_sorted_deterministically(self):
        report = check_env_contract(EXAMPLE, {"ZED": "1", "ALPHA": "2"})
        keys = [f.key for f in report.findings]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(report.render(), check_env_contract(EXAMPLE, {"ZED": "1", "ALPHA": "2"}).render())


class TypeErrorTests(unittest.TestCase):
    def test_non_integer_port_is_reported(self):
        report = check_env_contract(EXAMPLE, candidate(PORT="eighty"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "PORT")])
        self.assertIn("expected int", report.findings[0].message)

    def test_invalid_bool_is_reported(self):
        report = check_env_contract(EXAMPLE, candidate(DEBUG="maybe"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "DEBUG")])

    def test_url_without_scheme_is_reported(self):
        report = check_env_contract(EXAMPLE, candidate(BASE_URL="example.org/api"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "BASE_URL")])

    def test_type_error_on_sensitive_int_key_is_reported_and_masked(self):
        example = "DB_PASSWORD_RETRIES=3  # type: int\n"
        report = check_env_contract(example, {"DB_PASSWORD_RETRIES": SECRET_VALUE})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "DB_PASSWORD_RETRIES")])
        self.assertNotIn(SECRET_VALUE, report.render())
        self.assertIn(MASK, report.render())

    def test_multiple_type_errors_are_all_reported(self):
        report = check_env_contract(EXAMPLE, candidate(PORT="x", DEBUG="y", BASE_URL="z"))
        self.assertEqual([f.key for f in report.findings], ["BASE_URL", "DEBUG", "PORT"])


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_name_detection(self):
        for name in ("API_TOKEN", "db_password", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID", "PRIVATE_KEY", "SERVICE_CREDENTIAL"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "BASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_value_never_appears_in_valid_report(self):
        report = check_env_contract(EXAMPLE, candidate())
        self.assertNotIn(SECRET_VALUE, report.render())

    def test_secret_value_never_appears_in_any_finding(self):
        report = check_env_contract(EXAMPLE, candidate(PORT="x", UNKNOWN="y"))
        rendered = report.render()
        self.assertNotIn(SECRET_VALUE, rendered)
        self.assertNotIn(SECRET_VALUE, repr(report.findings))

    def test_secret_annotated_key_with_value_is_not_echoed_in_type_error(self):
        example = "TOKEN_SCHEME=1  # type: secret\nLIMIT=1 # type: int\n"
        report = check_env_contract(example, {"TOKEN_SCHEME": SECRET_VALUE, "LIMIT": SECRET_VALUE})
        self.assertNotIn(SECRET_VALUE, report.render())

    def test_non_secret_value_is_withheld_from_diagnostics(self):
        report = check_env_contract(EXAMPLE, candidate(PORT="not-a-number-xyz"))
        self.assertNotIn("not-a-number-xyz", report.render())
        self.assertIn("value withheld", report.render())

    def test_secret_type_mismatch_shows_mask(self):
        example = "API_KEY=  # type: int\n"
        report = check_env_contract(example, {"API_KEY": SECRET_VALUE})
        self.assertIn(MASK, report.render())
        self.assertNotIn(SECRET_VALUE, report.render())

    def test_extra_secret_named_key_reports_name_only(self):
        report = check_env_contract(EXAMPLE, candidate(LEAKED_TOKEN=SECRET_VALUE))
        self.assertIn("LEAKED_TOKEN", report.render())
        self.assertNotIn(SECRET_VALUE, report.render())


if __name__ == "__main__":
    unittest.main()
