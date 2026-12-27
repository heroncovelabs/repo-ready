import unittest

from repo_ready.env_contract_checker_d27n2_043 import (
    REDACTED,
    EnvContractError,
    check_env_contract,
    is_sensitive_key,
    mask_value,
    parse_env_example,
    render_report,
)

# Secret-looking literals are assembled from parts so no full token sits in the source.
SECRET_VALUE = "hun" + "ter2-" + "s3cr3t"
TOKEN_VALUE = "tok" + "en-" + "9f8e7d"
URL_WITH_CREDS = "postgres://app:" + "pw9" + "@db.internal:5432/main"

EXAMPLE = """\
# Application settings
APP_NAME=demo            # plain string, optional
PORT=8080 # type: int
DEBUG=false # type: bool
PUBLIC_URL=https://example.com # type: url
API_TOKEN= # type: secret
DATABASE_URL= # type: url
"""


class TestParseComments(unittest.TestCase):
    def test_comment_and_blank_lines_are_ignored(self) -> None:
        specs = parse_env_example("# header\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(specs), ["A"])
        self.assertEqual(specs["A"].line, 4)

    def test_inline_comment_is_not_part_of_default(self) -> None:
        specs = parse_env_example("APP_NAME=demo   # plain string\n")
        self.assertEqual(specs["APP_NAME"].default, "demo")
        self.assertIsNone(specs["APP_NAME"].type)

    def test_hash_without_space_stays_in_value(self) -> None:
        specs = parse_env_example("COLOR=#ff0000\n")
        self.assertEqual(specs["COLOR"].default, "#ff0000")


class TestParseQuotedValues(unittest.TestCase):
    def test_double_quoted_value_keeps_hash_and_spaces(self) -> None:
        specs = parse_env_example('GREETING="hello # world"\n')
        self.assertEqual(specs["GREETING"].default, "hello # world")

    def test_single_quoted_value_is_literal(self) -> None:
        specs = parse_env_example("RAW='a\\nb'\n")
        self.assertEqual(specs["RAW"].default, "a\\nb")

    def test_escaped_quote_inside_double_quotes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\""\n')
        self.assertEqual(specs["MSG"].default, 'say "hi"')

    def test_quoted_value_with_trailing_comment_and_annotation(self) -> None:
        specs = parse_env_example('PORT="8080" # type: int\n')
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["PORT"].type, "int")

    def test_export_prefix_is_accepted(self) -> None:
        specs = parse_env_example("export PORT=1 # type: int\n")
        self.assertEqual(specs["PORT"].type, "int")

    def test_unterminated_quote_is_an_error(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example('BAD="oops\n')

    def test_text_after_closing_quote_is_an_error(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example('BAD="ok" trailing\n')


class TestParseTypeAnnotations(unittest.TestCase):
    def test_each_annotation_is_recorded(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["PUBLIC_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)

    def test_annotation_is_case_insensitive(self) -> None:
        specs = parse_env_example("PORT=1 # TYPE: INT\n")
        self.assertEqual(specs["PORT"].type, "int")

    def test_unknown_annotation_is_an_error(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("PORT=1 # type: float\n")
        self.assertIn("line 1", str(ctx.exception))

    def test_plain_comment_mentioning_type_is_not_an_annotation(self) -> None:
        specs = parse_env_example("NAME=x # the type: of thing\n")
        self.assertIsNone(specs["NAME"].type)

    def test_empty_value_means_required(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["API_TOKEN"].required)
        self.assertFalse(specs["PORT"].required)

    def test_duplicate_key_is_an_error(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_line_error_does_not_echo_content(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("just some text " + SECRET_VALUE + "\n")
        self.assertNotIn(SECRET_VALUE, str(ctx.exception))


VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "yes",
    "PUBLIC_URL": "https://example.com/app",
    "API_TOKEN": TOKEN_VALUE,
    "DATABASE_URL": URL_WITH_CREDS,
}


class TestValidConfigs(unittest.TestCase):
    def test_complete_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(render_report(report), "env contract: OK")

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = {"API_TOKEN": TOKEN_VALUE, "DATABASE_URL": URL_WITH_CREDS}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_empty_optional_typed_value_skips_type_check(self) -> None:
        candidate = {**VALID, "PORT": ""}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_int_accepts_signed_numbers(self) -> None:
        for value in ("0", "-5", "+7"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "PORT": value}).ok)

    def test_bool_accepts_each_word(self) -> None:
        for value in ("true", "FALSE", "1", "0", "yes", "no", "on", "off"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "DEBUG": value}).ok)


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DATABASE_URL"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.missing, ("DATABASE_URL",))
        self.assertFalse(report.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "API_TOKEN": ""})
        self.assertEqual(report.missing, ("API_TOKEN",))

    def test_missing_keys_are_sorted(self) -> None:
        report = check_env_contract(EXAMPLE, {})
        self.assertEqual(report.missing, ("API_TOKEN", "DATABASE_URL"))

    def test_render_names_missing_key(self) -> None:
        text = render_report(check_env_contract(EXAMPLE, {}))
        self.assertIn("missing required key: API_TOKEN", text)


class TestExtraKeys(unittest.TestCase):
    def test_undocumented_key_is_reported(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "NEW_FLAG": "1"})
        self.assertEqual(report.extra, ("NEW_FLAG",))
        self.assertFalse(report.ok)

    def test_extra_key_is_reported_by_name_only(self) -> None:
        extra_secret = "leak" + "ed-" + SECRET_VALUE
        text = render_report(check_env_contract(EXAMPLE, {**VALID, "STRAY_PASSWORD": extra_secret}))
        self.assertIn("undocumented key: STRAY_PASSWORD", text)
        self.assertNotIn(extra_secret, text)

    def test_extra_keys_are_sorted(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "1", "ALPHA": "2"})
        self.assertEqual(report.extra, ("ALPHA", "ZED"))


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch_is_reported(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"})
        self.assertEqual([e.key for e in report.type_errors], ["PORT"])
        self.assertEqual(report.type_errors[0].expected, "int")

    def test_bool_mismatch_is_reported(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "DEBUG": "maybe"})
        self.assertEqual([e.key for e in report.type_errors], ["DEBUG"])

    def test_url_mismatch_is_reported(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PUBLIC_URL": "example.com"})
        self.assertEqual([e.key for e in report.type_errors], ["PUBLIC_URL"])

    def test_non_numeric_int_with_decimal_is_rejected(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "1.5"})
        self.assertEqual(len(report.type_errors), 1)

    def test_type_error_message_shows_plain_value_for_untyped_key(self) -> None:
        text = render_report(check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"}))
        self.assertIn("type mismatch: PORT expected int, got 'eighty'", text)

    def test_type_error_message_for_sensitive_value_is_masked(self) -> None:
        # A secret-annotated key accepts any value, so force a sensitive int mismatch.
        example = "DB_PASSWORD_PORT=1 # type: int\n"
        text = render_report(check_env_contract(example, {"DB_PASSWORD_PORT": SECRET_VALUE}))
        self.assertIn("type mismatch: DB_PASSWORD_PORT expected int, got [REDACTED]", text)
        self.assertNotIn(SECRET_VALUE, text)

    def test_mismatch_and_missing_and_extra_reported_together(self) -> None:
        candidate = {"PORT": "x", "EXTRA": "1"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertTrue(report.missing)
        self.assertEqual(report.extra, ("EXTRA",))
        self.assertEqual(len(report.type_errors), 1)


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotation_accepts_any_non_empty_value(self) -> None:
        # Secret-annotated keys accept any non-empty value, so no type error is produced.
        report = check_env_contract(EXAMPLE, {**VALID, "API_TOKEN": TOKEN_VALUE})
        self.assertTrue(report.ok)

    def test_url_type_error_masks_value_with_credentials(self) -> None:
        bad_url = "not-a-url:" + SECRET_VALUE
        report = check_env_contract(EXAMPLE, {**VALID, "DATABASE_URL": bad_url})
        self.assertEqual(report.type_errors[0].value, REDACTED)
        self.assertNotIn(SECRET_VALUE, render_report(report))

    def test_sensitive_named_key_masks_value_in_type_error(self) -> None:
        example = "AUTH_PORT=1 # type: int\n"
        report = check_env_contract(example, {"AUTH_PORT": SECRET_VALUE})
        text = render_report(report)
        self.assertEqual(report.type_errors[0].value, REDACTED)
        self.assertNotIn(SECRET_VALUE, text)

    def test_secret_value_never_appears_in_any_output(self) -> None:
        example = "API_TOKEN= # type: secret\nPORT=1 # type: int\nDB_PASSWORD=1 # type: int\n"
        candidate = {"API_TOKEN": TOKEN_VALUE, "PORT": "1", "DB_PASSWORD": SECRET_VALUE, "SPARE_SECRET": SECRET_VALUE}
        text = render_report(check_env_contract(example, candidate))
        self.assertNotIn(TOKEN_VALUE, text)
        self.assertNotIn(SECRET_VALUE, text)
        self.assertIn("SPARE_SECRET", text)
        self.assertIn("type mismatch: DB_PASSWORD expected int, got [REDACTED]", text)

    def test_missing_secret_is_named_but_not_echoed(self) -> None:
        text = render_report(check_env_contract(EXAMPLE, {**VALID, "API_TOKEN": ""}))
        self.assertIn("missing required key: API_TOKEN", text)

    def test_sensitive_name_detection(self) -> None:
        for key in ("DB_PASSWORD", "api-token", "clientSecret", "PRIVATE_KEY", "AWS_ACCESS_KEY_ID", "AUTH_HEADER"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_key(key))
        for key in ("PORT", "APP_NAME", "DEBUG"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_key(key))

    def test_mask_value_hides_secret_and_shows_plain(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc"), REDACTED)
        self.assertEqual(mask_value("API_KEY_NAME", "abc", "secret"), REDACTED)
        self.assertEqual(mask_value("PORT", "80", "int"), "'80'")

    def test_url_value_is_masked_even_for_plain_name(self) -> None:
        self.assertEqual(mask_value("DATABASE_URL", URL_WITH_CREDS, "url"), REDACTED)
        self.assertNotIn("pw9", mask_value("DATABASE_URL", URL_WITH_CREDS, "url"))


if __name__ == "__main__":
    unittest.main()
