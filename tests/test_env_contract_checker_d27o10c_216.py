import unittest

from repo_ready.env_contract_checker_d27o10c_216 import (
    EnvContractError,
    EnvContractReport,
    check_env_contract,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # plain optional string
PORT=8080 # type: int
DEBUG="false" # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
export LOG_LEVEL='info'
GREETING="hello # not a comment"
ESCAPED="say \\"hi\\""
SMTP_PASSWORD=
"""

# Credential-shaped literals are assembled from parts so no full token sits in the source.
RAW_TOKEN = "tok" + "_" + "9f8e7d6c5b4a"
RAW_DB_PASSWORD = "hunter" + "2-" + "pw"
RAW_SMTP_PASSWORD = "smtp" + "Pass" + "77"

VALID_ENV = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": RAW_TOKEN,
    "SMTP_PASSWORD": RAW_SMTP_PASSWORD,
}


def report_for(candidate: dict[str, str], example: str = EXAMPLE) -> EnvContractReport:
    return check_env_contract(example, candidate)


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_keys_are_listed_in_file_order(self) -> None:
        self.assertEqual(
            list(self.spec),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "LOG_LEVEL", "GREETING", "ESCAPED", "SMTP_PASSWORD"],
        )

    def test_comments_and_blank_lines_are_skipped(self) -> None:
        self.assertNotIn("Application", self.spec)
        self.assertEqual(self.spec["APP_NAME"].line, 2)

    def test_inline_comment_is_not_part_of_bare_value(self) -> None:
        self.assertFalse(self.spec["APP_NAME"].required)
        self.assertEqual(self.spec["APP_NAME"].value_type, "str")

    def test_type_annotations_are_read(self) -> None:
        self.assertEqual(self.spec["PORT"].value_type, "int")
        self.assertEqual(self.spec["DEBUG"].value_type, "bool")
        self.assertEqual(self.spec["DATABASE_URL"].value_type, "url")
        self.assertEqual(self.spec["API_TOKEN"].value_type, "secret")

    def test_type_annotation_is_case_insensitive(self) -> None:
        spec = parse_env_example("PORT= # Type: INT\n")
        self.assertEqual(spec["PORT"].value_type, "int")

    def test_export_prefix_is_accepted(self) -> None:
        self.assertIn("LOG_LEVEL", self.spec)

    def test_single_quoted_value_is_unwrapped_and_required_only_when_empty(self) -> None:
        self.assertFalse(self.spec["LOG_LEVEL"].required)

    def test_double_quoted_hash_is_literal(self) -> None:
        self.assertFalse(self.spec["GREETING"].required)
        self.assertEqual(self.spec["GREETING"].value_type, "str")

    def test_escaped_quote_inside_double_quotes(self) -> None:
        self.assertFalse(self.spec["ESCAPED"].required)

    def test_empty_value_marks_required(self) -> None:
        self.assertTrue(self.spec["DATABASE_URL"].required)
        self.assertTrue(self.spec["SMTP_PASSWORD"].required)

    def test_secret_annotation_and_sensitive_name_mark_secret(self) -> None:
        self.assertTrue(self.spec["API_TOKEN"].secret)
        self.assertTrue(self.spec["SMTP_PASSWORD"].secret)
        self.assertFalse(self.spec["PORT"].secret)

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("PORT=1 # type: float\n")

    def test_unterminated_quote_is_rejected_without_echoing_value(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example('DB_PASSWORD="' + RAW_DB_PASSWORD + "\n")
        self.assertNotIn(RAW_DB_PASSWORD, str(ctx.exception))

    def test_text_after_closing_quote_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example('A="x" trailing\n')

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_line_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("not a pair\n")


class TestValidConfig(unittest.TestCase):
    def test_complete_valid_config_is_ok(self) -> None:
        candidate = {**VALID_ENV, "PORT": "8080", "DEBUG": "yes", "APP_NAME": "svc"}
        report = report_for(candidate)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics(), [])

    def test_optional_keys_may_be_absent_or_empty(self) -> None:
        candidate = {**VALID_ENV, "PORT": ""}
        self.assertTrue(report_for(candidate).ok)

    def test_unannotated_optional_value_is_not_type_checked(self) -> None:
        self.assertTrue(report_for({**VALID_ENV, "APP_NAME": "anything at all !"}).ok)

    def test_int_accepts_signed_digits(self) -> None:
        self.assertTrue(report_for({**VALID_ENV, "PORT": "-1"}).ok)

    def test_bool_accepts_each_documented_spelling(self) -> None:
        for value in ("true", "FALSE", "1", "0", "yes", "no", "on", "off"):
            with self.subTest(value=value):
                self.assertTrue(report_for({**VALID_ENV, "DEBUG": value}).ok)

    def test_url_accepts_scheme_and_host(self) -> None:
        self.assertTrue(report_for({**VALID_ENV, "DATABASE_URL": "https://example.com/x"}).ok)

    def test_report_result_is_deterministic(self) -> None:
        candidate = {**VALID_ENV, "PORT": "abc", "ZZZ": "1", "AAA": "2"}
        self.assertEqual(report_for(candidate).diagnostics(), report_for(candidate).diagnostics())


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        candidate = {k: v for k, v in VALID_ENV.items() if k != "DATABASE_URL"}
        report = report_for(candidate)
        self.assertFalse(report.ok)
        self.assertEqual(report.missing, ("DATABASE_URL",))

    def test_required_key_with_empty_value_is_missing(self) -> None:
        report = report_for({**VALID_ENV, "API_TOKEN": ""})
        self.assertEqual(report.missing, ("API_TOKEN",))

    def test_missing_keys_are_sorted(self) -> None:
        report = report_for({})
        self.assertEqual(report.missing, ("API_TOKEN", "DATABASE_URL", "SMTP_PASSWORD"))

    def test_missing_optional_key_is_not_reported(self) -> None:
        report = report_for(dict(VALID_ENV))
        self.assertNotIn("PORT", report.missing)
        self.assertTrue(report.ok)

    def test_diagnostic_line_names_missing_key(self) -> None:
        report = report_for({"API_TOKEN": RAW_TOKEN, "SMTP_PASSWORD": RAW_SMTP_PASSWORD})
        self.assertIn("missing required key: DATABASE_URL", report.diagnostics())


class TestExtraKeys(unittest.TestCase):
    def test_extra_undocumented_key_is_reported(self) -> None:
        report = report_for({**VALID_ENV, "UNDOCUMENTED_FLAG": "1"})
        self.assertFalse(report.ok)
        self.assertEqual(report.extra, ("UNDOCUMENTED_FLAG",))

    def test_extra_keys_are_sorted(self) -> None:
        report = report_for({**VALID_ENV, "ZED": "1", "ALPHA": "2"})
        self.assertEqual(report.extra, ("ALPHA", "ZED"))

    def test_diagnostic_line_names_extra_key(self) -> None:
        report = report_for({**VALID_ENV, "ROGUE": "x"})
        self.assertIn("extra undocumented key: ROGUE", report.diagnostics())

    def test_documented_keys_are_never_extra(self) -> None:
        self.assertEqual(report_for(dict(VALID_ENV)).extra, ())


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch_is_reported(self) -> None:
        report = report_for({**VALID_ENV, "PORT": "eighty"})
        self.assertEqual([f.key for f in report.type_errors], ["PORT"])
        self.assertEqual(len(report.diagnostics()), 1)

    def test_bool_mismatch_is_reported(self) -> None:
        report = report_for({**VALID_ENV, "DEBUG": "maybe"})
        self.assertEqual([f.key for f in report.type_errors], ["DEBUG"])

    def test_url_mismatch_is_reported(self) -> None:
        report = report_for({**VALID_ENV, "DATABASE_URL": "not a url"})
        self.assertEqual([f.key for f in report.type_errors], ["DATABASE_URL"])

    def test_url_without_host_is_reported(self) -> None:
        report = report_for({**VALID_ENV, "DATABASE_URL": "postgres:///db"})
        self.assertEqual([f.key for f in report.type_errors], ["DATABASE_URL"])

    def test_type_errors_are_sorted_by_key(self) -> None:
        report = report_for({**VALID_ENV, "PORT": "x", "DEBUG": "y"})
        self.assertEqual([f.key for f in report.type_errors], ["DEBUG", "PORT"])

    def test_type_error_diagnostic_names_expected_type_only(self) -> None:
        report = report_for({**VALID_ENV, "PORT": "eighty"})
        self.assertEqual(report.diagnostics(), ["type mismatch: PORT expected int, value is not a valid int"])
        self.assertNotIn("eighty", report.diagnostics()[0])

    def test_type_error_does_not_mark_key_missing_or_extra(self) -> None:
        report = report_for({**VALID_ENV, "PORT": "x"})
        self.assertEqual(report.missing, ())
        self.assertEqual(report.extra, ())


class TestSecretMasking(unittest.TestCase):
    def assert_no_raw(self, report: EnvContractReport, *raw: str) -> None:
        text = "\n".join(report.diagnostics()) + repr(report) + str(report)
        for value in raw:
            self.assertNotIn(value, text)

    def test_secret_annotated_key_value_never_appears(self) -> None:
        report = report_for({**VALID_ENV, "API_TOKEN": RAW_TOKEN})
        self.assertTrue(report.ok)
        self.assert_no_raw(report, RAW_TOKEN)

    def test_sensitive_named_int_value_never_appears_in_type_error(self) -> None:
        report = check_env_contract("DB_PASSWORD= # type: int\n", {"DB_PASSWORD": RAW_DB_PASSWORD})
        self.assertEqual(report.diagnostics(), ["type mismatch: DB_PASSWORD expected int, value is not a valid int"])
        self.assert_no_raw(report, RAW_DB_PASSWORD)

    def test_raw_secret_values_absent_from_all_diagnostics(self) -> None:
        candidate = {
            "API_TOKEN": RAW_TOKEN,
            "SMTP_PASSWORD": RAW_SMTP_PASSWORD,
            "DATABASE_URL": "not a url " + RAW_DB_PASSWORD,
            "PORT": RAW_TOKEN,
            "EXTRA_SECRET": RAW_DB_PASSWORD,
        }
        report = report_for(candidate)
        self.assertFalse(report.ok)
        self.assert_no_raw(report, RAW_TOKEN, RAW_SMTP_PASSWORD, RAW_DB_PASSWORD)

    def test_url_credentials_never_appear_in_type_error(self) -> None:
        url = "postgres://app:" + RAW_DB_PASSWORD + "@db.internal /app"
        report = report_for({**VALID_ENV, "DATABASE_URL": url})
        self.assertEqual([f.key for f in report.type_errors], ["DATABASE_URL"])
        self.assert_no_raw(report, RAW_DB_PASSWORD)

    def test_sensitive_query_parameter_never_appears_in_type_error(self) -> None:
        url = "https://h.example/x?api_key=" + RAW_TOKEN + "&page=2 spaced"
        report = report_for({**VALID_ENV, "DATABASE_URL": url})
        self.assertEqual([f.key for f in report.type_errors], ["DATABASE_URL"])
        self.assert_no_raw(report, RAW_TOKEN)

    def test_secret_name_detection_handles_separators(self) -> None:
        spec = parse_env_example("API-KEY= # type: int\nclientSecret= # type: int\n")
        self.assertTrue(spec["API-KEY"].secret)
        self.assertTrue(spec["clientSecret"].secret)

    def test_plain_key_secret_flag_is_false(self) -> None:
        self.assertFalse(parse_env_example("APP_NAME=demo\n")["APP_NAME"].secret)

    def test_empty_secret_value_is_reported_missing_not_type_error(self) -> None:
        report = report_for({**VALID_ENV, "API_TOKEN": ""})
        self.assertEqual(report.missing, ("API_TOKEN",))
        self.assertEqual(report.type_errors, ())


class TestValidateEnv(unittest.TestCase):
    def test_validate_accepts_prebuilt_spec(self) -> None:
        spec = parse_env_example("A=\nB= # type: int\n")
        report = validate_env(spec, {"A": "x", "B": "2"})
        self.assertTrue(report.ok)

    def test_validate_reports_all_three_categories(self) -> None:
        spec = parse_env_example("A=\nB= # type: int\n")
        report = validate_env(spec, {"B": "nope", "C": "1"})
        self.assertEqual(report.missing, ("A",))
        self.assertEqual(report.extra, ("C",))
        self.assertEqual([f.key for f in report.type_errors], ["B"])
        self.assertEqual(len(report.diagnostics()), 3)


if __name__ == "__main__":
    unittest.main()
