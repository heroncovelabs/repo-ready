import unittest

from repo_ready.env_contract_checker_d27o10c_116 import (
    MASK,
    ContractReport,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000  # type: int
export DEBUG=false  # type: bool
APP_NAME="Repo Ready"  # display name
GREETING='hello # not a comment'
API_TOKEN=  # type: secret
PAYLOAD_KEY=abc#def
RETRIES=3 # type: integer
"""

SECRET_VALUE = "s3cr3t-value-XYZ"


class TestParseEnvExample(unittest.TestCase):
    def test_parses_all_documented_keys(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            sorted(specs),
            sorted(["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "GREETING", "API_TOKEN", "PAYLOAD_KEY", "RETRIES"]),
        )

    def test_inline_type_annotations_are_recorded(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["RETRIES"].type, "int")
        self.assertEqual(specs["APP_NAME"].type, None)

    def test_secret_type_annotation_marks_secret(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertTrue(specs["API_TOKEN"].secret)

    def test_sensitive_name_marks_secret_without_annotation(self) -> None:
        specs = parse_env_example("DB_PASSWORD=change-me\n")
        self.assertTrue(specs["DB_PASSWORD"].secret)

    def test_comments_and_blank_lines_are_skipped(self) -> None:
        specs = parse_env_example("\n# only a comment\n\nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_double_quoted_value_with_inline_comment(self) -> None:
        specs = parse_env_example('APP_NAME="Repo Ready"  # display name\n')
        self.assertEqual(specs["APP_NAME"].declared_empty, False)
        self.assertFalse(specs["APP_NAME"].required)

    def test_single_quoted_value_keeps_hash(self) -> None:
        specs = parse_env_example("GREETING='hello # not a comment'\n")
        self.assertFalse(specs["GREETING"].declared_empty)

    def test_hash_without_space_is_part_of_unquoted_value(self) -> None:
        specs = parse_env_example("PAYLOAD_KEY=abc#def\n")
        self.assertFalse(specs["PAYLOAD_KEY"].declared_empty)

    def test_export_prefix_is_accepted(self) -> None:
        specs = parse_env_example("export DEBUG=false\n")
        self.assertIn("DEBUG", specs)

    def test_empty_value_is_required(self) -> None:
        specs = parse_env_example("REGION=\nOPTIONAL=x\n")
        self.assertTrue(specs["REGION"].required)
        self.assertFalse(specs["OPTIONAL"].required)

    def test_required_annotation_makes_non_empty_key_required(self) -> None:
        specs = parse_env_example("HOST=localhost  # required\n")
        self.assertTrue(specs["HOST"].required)

    def test_type_alias_integer_is_canonical_int(self) -> None:
        specs = parse_env_example("RETRIES=3 # type: integer\n")
        self.assertEqual(specs["RETRIES"].type, "int")

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("X=1  # type: float\n")

    def test_malformed_line_is_rejected_without_echoing_it(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example(f"NOT_AN_ASSIGNMENT {SECRET_VALUE}\n")
        self.assertNotIn(SECRET_VALUE, str(ctx.exception))

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="open\n')

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nA=2\n")

    def test_invalid_key_name_is_rejected(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("9BAD=1\n")


class TestValidConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_candidate_passes(self) -> None:
        candidate = {
            "DATABASE_URL": "postgres://db.local:5432/app",
            "PORT": "8080",
            "DEBUG": "yes",
            "APP_NAME": "Other",
            "GREETING": "hi",
            "API_TOKEN": SECRET_VALUE,
            "PAYLOAD_KEY": "abc",
            "RETRIES": "-2",
        }
        report = check_env_contract(self.specs, candidate)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(render_report(report), "env contract: ok")

    def test_none_and_empty_optional_values_are_absent(self) -> None:
        specs = parse_env_example("PORT=8000  # type: int\n")
        self.assertTrue(check_env_contract(specs, {"PORT": None}).ok)
        self.assertTrue(check_env_contract(specs, {"PORT": ""}).ok)

    def test_result_is_deterministic(self) -> None:
        candidate = {"ZED": "1", "ALPHA": "2"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)


class TestMissingRequired(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example("API_TOKEN=  # type: secret\nHOST=localhost  # required\nPORT=8000\n")

    def test_missing_required_key_is_reported(self) -> None:
        report = check_env_contract(self.specs, {"API_TOKEN": SECRET_VALUE})
        self.assertEqual(report.missing_required, ("HOST",))

    def test_empty_required_key_is_reported(self) -> None:
        report = check_env_contract(self.specs, {"API_TOKEN": SECRET_VALUE, "HOST": ""})
        self.assertEqual(report.missing_required, ("HOST",))

    def test_missing_required_secret_is_reported_as_masked_name_only(self) -> None:
        report = check_env_contract(self.specs, {"HOST": "h"})
        self.assertEqual(report.missing_required, ("API_TOKEN",))
        self.assertNotIn(SECRET_VALUE, render_report(report))

    def test_missing_optional_key_is_not_reported(self) -> None:
        report = check_env_contract(self.specs, {"API_TOKEN": SECRET_VALUE, "HOST": "h"})
        self.assertEqual(report.missing_required, ())
        self.assertTrue(report.ok)


class TestExtraUndocumented(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example("PORT=8000  # type: int\n")

    def test_extra_key_is_reported(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "1", "NEW_FLAG": "on"})
        self.assertEqual(report.extra_undocumented, ("NEW_FLAG",))
        self.assertFalse(report.ok)

    def test_extra_key_value_is_not_echoed(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "1", "MYSTERY": "visible-text-value"})
        self.assertNotIn("visible-text-value", render_report(report))

    def test_extra_secret_named_key_value_is_masked(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "1", "EXTRA_PASSWORD": SECRET_VALUE})
        self.assertEqual(report.extra_undocumented, ("EXTRA_PASSWORD",))
        self.assertNotIn(SECRET_VALUE, render_report(report))


class TestTypeErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(
            "PORT=8000  # type: int\n"
            "DEBUG=false  # type: bool\n"
            "DATABASE_URL=postgres://localhost/app  # type: url\n"
            "API_TOKEN=  # type: secret\n"
        )

    def test_int_mismatch_is_reported(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "eighty", "DEBUG": "true", "DATABASE_URL": "postgres://x/y", "API_TOKEN": "t"})
        self.assertEqual(report.type_mismatch, ("PORT",))

    def test_bool_mismatch_is_reported(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "1", "DEBUG": "maybe", "DATABASE_URL": "postgres://x/y", "API_TOKEN": "t"})
        self.assertEqual(report.type_mismatch, ("DEBUG",))

    def test_url_without_scheme_or_host_is_reported(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "1", "DEBUG": "0", "DATABASE_URL": "localhost:5432", "API_TOKEN": "t"})
        self.assertEqual(report.type_mismatch, ("DATABASE_URL",))

    def test_int_with_decimal_is_reported(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "80.5", "DEBUG": "0", "DATABASE_URL": "http://a.b", "API_TOKEN": "t"})
        self.assertEqual(report.type_mismatch, ("PORT",))

    def test_type_mismatch_on_non_secret_shows_value_only_in_finding(self) -> None:
        report = check_env_contract(self.specs, {"PORT": "eighty", "DEBUG": "0", "DATABASE_URL": "http://a.b", "API_TOKEN": "t"})
        self.assertEqual(report.findings[0].shown, "eighty")

    def test_type_mismatch_on_secret_masks_value(self) -> None:
        specs = parse_env_example("PORT=8000  # type: int\nAPI_KEY=abc  # type: int\n")
        report = check_env_contract(specs, {"PORT": "1", "API_KEY": SECRET_VALUE})
        self.assertEqual(report.type_mismatch, ("API_KEY",))
        self.assertEqual(report.findings[0].shown, MASK)
        self.assertNotIn(SECRET_VALUE, render_report(report))


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_never_appears_in_output(self) -> None:
        specs = parse_env_example("TOKEN_VALUE=  # type: secret\nPORT=8000  # type: int\n")
        report = check_env_contract(specs, {"TOKEN_VALUE": SECRET_VALUE, "PORT": "x"})
        text = render_report(report)
        self.assertNotIn(SECRET_VALUE, text)
        self.assertNotIn(SECRET_VALUE, repr(report))

    def test_sensitive_named_value_never_appears_in_output(self) -> None:
        specs = parse_env_example("DB_PASSWORD=placeholder\nPORT=8000  # type: int\n")
        report = check_env_contract(specs, {"DB_PASSWORD": SECRET_VALUE, "PORT": "x", "UNKNOWN_SECRET": SECRET_VALUE})
        text = render_report(report)
        self.assertNotIn(SECRET_VALUE, text)
        for finding in report.findings:
            self.assertNotIn(SECRET_VALUE, str(finding.shown))
            self.assertNotIn(SECRET_VALUE, finding.message)

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_TOKEN", "db_password", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID", "PRIVATE_KEY", "APIKEY", "CREDENTIALS"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "KEYBOARD_LAYOUT", "AUTHOR", "DEBUG"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_non_sensitive_value_is_not_masked_in_type_error(self) -> None:
        specs = parse_env_example("PORT=8000  # type: int\n")
        report = check_env_contract(specs, {"PORT": "visible"})
        self.assertEqual(report.findings[0].shown, "visible")

    def test_report_type_is_plain_dataclass(self) -> None:
        self.assertIsInstance(check_env_contract({}, {}), ContractReport)


if __name__ == "__main__":
    unittest.main()
