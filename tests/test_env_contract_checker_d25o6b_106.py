import unittest

from repo_ready.env_contract_checker_d25o6b_106 import (
    MASKED,
    EnvContractError,
    is_sensitive_key,
    parse_env_example,
    render_report,
    validate_env,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000  # type: int
export DEBUG=false  # type: bool
APP_NAME="Repo Ready"  # display name
API_TOKEN=  # type: secret
SMTP_PASSWORD=
RETRY_LIMIT='3'
"""

GOOD = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "9000",
    "DEBUG": "yes",
    "APP_NAME": "Demo",
    "API_TOKEN": "tok-1234567890",
    "SMTP_PASSWORD": "hunter2-very-secret",
    "RETRY_LIMIT": "5",
}


def contract():
    return parse_env_example(EXAMPLE)


class ParseTests(unittest.TestCase):
    def test_parses_keys_in_order(self):
        self.assertEqual(
            [e.key for e in contract().entries],
            ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN", "SMTP_PASSWORD", "RETRY_LIMIT"],
        )

    def test_comments_and_blank_lines_are_skipped(self):
        entry = contract().get("PORT")
        self.assertEqual(entry.line, 3)

    def test_export_prefix_is_accepted(self):
        self.assertEqual(contract().get("DEBUG").default, "false")

    def test_double_quoted_value_strips_quotes_and_inline_comment(self):
        entry = contract().get("APP_NAME")
        self.assertEqual(entry.default, "Repo Ready")
        self.assertIsNone(entry.type)

    def test_single_quoted_value_is_unquoted(self):
        self.assertEqual(contract().get("RETRY_LIMIT").default, "3")

    def test_inline_type_annotations_are_read(self):
        c = contract()
        self.assertEqual(c.get("DATABASE_URL").type, "url")
        self.assertEqual(c.get("PORT").type, "int")
        self.assertEqual(c.get("DEBUG").type, "bool")
        self.assertEqual(c.get("API_TOKEN").type, "secret")

    def test_empty_value_is_required_and_non_empty_is_optional(self):
        c = contract()
        self.assertTrue(c.get("SMTP_PASSWORD").required)
        self.assertFalse(c.get("PORT").required)

    def test_hash_inside_quoted_value_is_not_a_comment(self):
        c = parse_env_example('COLOR="#ff00aa"  # type: secret\n')
        self.assertEqual(c.get("COLOR").default, "#ff00aa")

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("PORT=1  # type: float\n")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_line_without_equals_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("JUSTAKEY\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops\n')


class ValidConfigTests(unittest.TestCase):
    def test_complete_valid_config_passes(self):
        report = validate_env(contract(), GOOD)
        self.assertTrue(report.ok, render_report(report))
        self.assertEqual(render_report(report), "env contract: OK")

    def test_optional_keys_may_be_omitted(self):
        candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "DEBUG", "RETRY_LIMIT", "APP_NAME")}
        self.assertTrue(validate_env(contract(), candidate).ok)

    def test_int_accepts_signed_values(self):
        self.assertTrue(validate_env(contract(), {**GOOD, "PORT": "-1"}).ok)

    def test_url_accepts_scheme_and_host(self):
        self.assertTrue(validate_env(contract(), {**GOOD, "DATABASE_URL": "redis://cache:6379/0"}).ok)


class MissingKeyTests(unittest.TestCase):
    def test_missing_required_key_is_reported(self):
        candidate = {k: v for k, v in GOOD.items() if k != "SMTP_PASSWORD"}
        report = validate_env(contract(), candidate)
        self.assertEqual([f.key for f in report.of_kind("missing")], ["SMTP_PASSWORD"])

    def test_empty_required_key_is_reported_as_missing(self):
        report = validate_env(contract(), {**GOOD, "API_TOKEN": ""})
        self.assertEqual([f.key for f in report.of_kind("missing")], ["API_TOKEN"])

    def test_missing_optional_key_is_not_reported(self):
        report = validate_env(contract(), {k: v for k, v in GOOD.items() if k != "PORT"})
        self.assertEqual(report.findings, ())

    def test_extra_undocumented_key_is_reported(self):
        report = validate_env(contract(), {**GOOD, "NEW_FLAG": "1"})
        self.assertEqual([f.key for f in report.of_kind("extra")], ["NEW_FLAG"])
        self.assertEqual(len(report.findings), 1)

    def test_extra_sensitive_key_is_reported_without_value(self):
        report = validate_env(contract(), {**GOOD, "LEGACY_API_KEY": "zzz-leaked-value"})
        self.assertEqual([f.key for f in report.of_kind("extra")], ["LEGACY_API_KEY"])
        self.assertNotIn("zzz-leaked-value", render_report(report))


class TypeErrorTests(unittest.TestCase):
    def test_bad_int_is_reported(self):
        report = validate_env(contract(), {**GOOD, "PORT": "eighty"})
        self.assertEqual([f.key for f in report.of_kind("type")], ["PORT"])

    def test_bad_bool_is_reported(self):
        report = validate_env(contract(), {**GOOD, "DEBUG": "maybe"})
        self.assertEqual([f.key for f in report.of_kind("type")], ["DEBUG"])

    def test_bad_url_is_reported(self):
        report = validate_env(contract(), {**GOOD, "DATABASE_URL": "not a url"})
        self.assertEqual([f.key for f in report.of_kind("type")], ["DATABASE_URL"])

    def test_url_without_host_is_reported(self):
        report = validate_env(contract(), {**GOOD, "DATABASE_URL": "postgres:"})
        self.assertEqual([f.key for f in report.of_kind("type")], ["DATABASE_URL"])

    def test_type_error_on_plain_value_shows_the_value(self):
        report = validate_env(contract(), {**GOOD, "PORT": "eighty"})
        self.assertIn("'eighty'", render_report(report))

    def test_findings_are_sorted_by_key(self):
        report = validate_env(contract(), {**GOOD, "PORT": "x", "DEBUG": "y", "NOPE": "1"})
        self.assertEqual([f.key for f in report.findings], ["DEBUG", "NOPE", "PORT"])

    def test_untyped_key_accepts_any_value(self):
        self.assertTrue(validate_env(contract(), {**GOOD, "APP_NAME": "!@#$"}).ok)


class SecretMaskingTests(unittest.TestCase):
    def test_bad_value_for_secret_annotated_key_is_masked(self):
        # API_TOKEN is annotated secret; an empty value is missing, so use a
        # value that is non-empty but would still be reported.
        contract_ = parse_env_example("API_TOKEN=  # type: int\n")
        report = validate_env(contract_, {"API_TOKEN": "raw-token-abc"})
        self.assertEqual([f.key for f in report.of_kind("type")], ["API_TOKEN"])
        self.assertTrue(report.findings[0].masked)
        self.assertNotIn("raw-token-abc", render_report(report))
        self.assertIn(MASKED, render_report(report))

    def test_sensitive_named_key_with_type_error_is_masked(self):
        contract_ = parse_env_example("DB_PASSWORD=  # type: int\n")
        report = validate_env(contract_, {"DB_PASSWORD": "p@ss-word-xyz"})
        self.assertNotIn("p@ss-word-xyz", render_report(report))
        self.assertTrue(report.findings[0].masked)

    def test_secret_type_with_no_error_produces_no_output_containing_value(self):
        report = validate_env(contract(), GOOD)
        self.assertNotIn("tok-1234567890", render_report(report))
        self.assertNotIn("hunter2-very-secret", render_report(report))

    def test_secret_value_never_appears_in_any_finding(self):
        contract_ = parse_env_example("API_SECRET=  # type: int\nDB_PASSWORD=  # type: secret\n")
        candidate = {"API_SECRET": "pw-leak-123", "DB_PASSWORD": "", "EXTRA_SECRET": "ext-leak-456"}
        report = validate_env(contract_, candidate)
        text = render_report(report)
        self.assertEqual({f.kind for f in report.findings}, {"type", "missing", "extra"})
        self.assertNotIn("pw-leak-123", text)
        self.assertNotIn("ext-leak-456", text)

    def test_sensitive_name_detection(self):
        for key in ("API_KEY", "db_password", "clientSecret", "AUTH_TOKEN", "PRIVATE_KEY", "ACCESS_KEY_ID"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_key(key))
        for key in ("PORT", "DATABASE_URL", "APP_NAME", "DEBUG"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_key(key))

    def test_sensitive_name_without_secret_annotation_is_masked_in_type_error(self):
        contract_ = parse_env_example("SESSION_TOKEN=  # type: url\n")
        report = validate_env(contract_, {"SESSION_TOKEN": "tokval-not-a-url"})
        self.assertTrue(report.findings[0].masked)
        self.assertNotIn("tokval-not-a-url", render_report(report))

    def test_plain_key_type_error_is_not_masked(self):
        report = validate_env(contract(), {**GOOD, "PORT": "eighty"})
        self.assertFalse(report.findings[0].masked)


class RenderTests(unittest.TestCase):
    def test_render_lists_each_problem(self):
        report = validate_env(contract(), {"PORT": "x", "EXTRA": "1"})
        text = render_report(report)
        self.assertTrue(text.startswith("env contract: 4 problem(s)"))
        self.assertIn("[missing] API_TOKEN", text)
        self.assertIn("[extra] EXTRA", text)
        self.assertIn("[type] PORT", text)


if __name__ == "__main__":
    unittest.main()
