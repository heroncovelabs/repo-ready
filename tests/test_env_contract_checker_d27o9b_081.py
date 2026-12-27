import unittest

from repo_ready.env_contract_checker_d27o9b_081 import (
    MASK,
    EnvContractError,
    is_sensitive_key,
    mask_value,
    parse_env_example,
    render_report,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo  # display name
PORT=8080 # type: int
DEBUG=false  # type: bool
DATABASE_URL=  # type: url
API_TOKEN=  # type: secret
export LOG_LEVEL="info"
GREETING='hello world'
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "tok-live-123",
    "LOG_LEVEL": "info",
    "GREETING": "hello world",
}


def kinds(report):
    return [(f.kind, f.key) for f in report.findings]


class TestParseEnvExample(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_keys_are_parsed_sorted(self):
        self.assertEqual(
            self.contract.keys(),
            ["API_TOKEN", "APP_NAME", "DATABASE_URL", "DEBUG", "GREETING", "LOG_LEVEL", "PORT"],
        )

    def test_comments_and_blank_lines_are_ignored(self):
        self.assertNotIn("Application", self.contract.entries)
        self.assertEqual(len(self.contract.entries), 7)

    def test_inline_comment_is_not_part_of_value(self):
        self.assertEqual(self.contract.entries["APP_NAME"].default, "demo")
        self.assertIsNone(self.contract.entries["APP_NAME"].type)

    def test_type_annotations_are_read(self):
        entries = self.contract.entries
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["API_TOKEN"].type, "secret")

    def test_quoted_values_are_unwrapped(self):
        self.assertEqual(self.contract.entries["LOG_LEVEL"].default, "info")
        self.assertEqual(self.contract.entries["GREETING"].default, "hello world")

    def test_hash_inside_quotes_is_value_not_comment(self):
        c = parse_env_example('COLOR="#ff00aa"  # type: secret\n')
        self.assertEqual(c.entries["COLOR"].default, "#ff00aa")
        self.assertEqual(c.entries["COLOR"].type, "secret")

    def test_escaped_quote_in_double_quoted_value(self):
        c = parse_env_example('MSG="say \\"hi\\""\n')
        self.assertEqual(c.entries["MSG"].default, 'say "hi"')

    def test_required_versus_optional(self):
        self.assertTrue(self.contract.entries["API_TOKEN"].required)
        self.assertFalse(self.contract.entries["APP_NAME"].required)

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1  # type: float\n")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected_without_leaking_value(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example('TOKEN="abc-secret-value\n')
        self.assertNotIn("abc-secret-value", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_line_without_equals_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("NOT A VALID LINE\n")

    def test_invalid_key_name_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("1BAD=x\n")

    def test_parsing_is_deterministic(self):
        self.assertEqual(parse_env_example(EXAMPLE).entries, parse_env_example(EXAMPLE).entries)


class TestValidConfig(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self):
        report = validate_env(self.contract, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(render_report(report), "env contract OK\n")

    def test_optional_key_may_be_omitted_or_empty(self):
        candidate = dict(VALID)
        del candidate["APP_NAME"]
        candidate["LOG_LEVEL"] = ""
        self.assertTrue(validate_env(self.contract, candidate).ok)

    def test_extra_environment_keys_outside_contract_are_reported(self):
        candidate = dict(VALID, HOME="/root")
        report = validate_env(self.contract, candidate)
        self.assertEqual(kinds(report), [("extra", "HOME")])

    def test_empty_contract_accepts_nothing_extra(self):
        report = validate_env(parse_env_example(""), {"A": "1"})
        self.assertEqual(kinds(report), [("extra", "A")])

    def test_empty_contract_and_empty_config_is_ok(self):
        self.assertTrue(validate_env(parse_env_example(""), {}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_missing_required_key_is_reported(self):
        candidate = {k: v for k, v in VALID.items() if k != "API_TOKEN"}
        report = validate_env(self.contract, candidate)
        self.assertEqual(kinds(report), [("missing", "API_TOKEN")])

    def test_required_key_set_to_empty_is_missing(self):
        candidate = dict(VALID, DATABASE_URL="")
        report = validate_env(self.contract, candidate)
        self.assertEqual(kinds(report), [("missing", "DATABASE_URL")])

    def test_all_required_keys_missing_are_listed_sorted(self):
        report = validate_env(self.contract, {})
        self.assertEqual(
            kinds(report),
            [("missing", "API_TOKEN"), ("missing", "DATABASE_URL")],
        )

    def test_missing_and_extra_reported_together(self):
        candidate = {k: v for k, v in VALID.items() if k != "API_TOKEN"}
        candidate["ZZZ"] = "1"
        report = validate_env(self.contract, candidate)
        self.assertEqual(kinds(report), [("missing", "API_TOKEN"), ("extra", "ZZZ")])


class TestTypeErrors(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_int_rejects_non_numeric(self):
        report = validate_env(self.contract, dict(VALID, PORT="eighty"))
        self.assertEqual(kinds(report), [("type", "PORT")])
        self.assertIn("expected an integer", report.findings[0].message)

    def test_int_accepts_signed_values(self):
        self.assertTrue(validate_env(self.contract, dict(VALID, PORT="-1")).ok)
        self.assertTrue(validate_env(self.contract, dict(VALID, PORT="+3")).ok)

    def test_int_rejects_float(self):
        self.assertEqual(kinds(validate_env(self.contract, dict(VALID, PORT="80.5"))), [("type", "PORT")])

    def test_bool_rejects_unknown_word(self):
        report = validate_env(self.contract, dict(VALID, DEBUG="maybe"))
        self.assertEqual(kinds(report), [("type", "DEBUG")])
        self.assertIn("expected a boolean", report.findings[0].message)

    def test_bool_accepts_common_spellings(self):
        for value in ("true", "False", "1", "0", "yes", "NO", "on", "off"):
            with self.subTest(value=value):
                self.assertTrue(validate_env(self.contract, dict(VALID, DEBUG=value)).ok)

    def test_url_requires_scheme_and_location(self):
        report = validate_env(self.contract, dict(VALID, DATABASE_URL="not a url"))
        self.assertEqual(kinds(report), [("type", "DATABASE_URL")])
        self.assertIn("expected a URL", report.findings[0].message)

    def test_url_rejects_scheme_only(self):
        self.assertEqual(kinds(validate_env(self.contract, dict(VALID, DATABASE_URL="https:"))), [("type", "DATABASE_URL")])

    def test_secret_rejects_whitespace_only(self):
        report = validate_env(self.contract, dict(VALID, API_TOKEN="   "))
        self.assertEqual(kinds(report), [("type", "API_TOKEN")])

    def test_untyped_key_accepts_anything(self):
        self.assertTrue(validate_env(self.contract, dict(VALID, APP_NAME="x y z ~!")).ok)

    def test_type_error_for_plain_key_shows_value(self):
        report = validate_env(self.contract, dict(VALID, PORT="eighty"))
        self.assertIn("'eighty'", report.findings[0].message)


class TestSecretMasking(unittest.TestCase):
    SECRET = "tok-live-super-secret-987"

    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def assert_no_leak(self, report, *raw_values):
        text = render_report(report)
        for finding in report.findings:
            text += finding.message
        for raw in raw_values:
            self.assertNotIn(raw, text)

    def test_secret_annotated_value_masked_on_type_error(self):
        # Sensitive-named key with an int annotation: the type error must not echo the value.
        contract = parse_env_example("DB_PASSWORD=  # type: int\n")
        report = validate_env(contract, {"DB_PASSWORD": self.SECRET})
        self.assertEqual(kinds(report), [("type", "DB_PASSWORD")])
        self.assert_no_leak(report, self.SECRET)
        self.assertIn(MASK, report.findings[0].message)

    def test_sensitive_name_masked_on_type_error(self):
        contract = parse_env_example("API_KEY=  # type: bool\n")
        report = validate_env(contract, {"API_KEY": "abc123-not-bool"})
        self.assert_no_leak(report, "abc123-not-bool")

    def test_secret_type_value_never_echoed_when_empty_check_fails(self):
        report = validate_env(self.contract, dict(VALID, API_TOKEN="  "))
        self.assertEqual(kinds(report), [("type", "API_TOKEN")])
        self.assertIn(f"(got {MASK})", report.findings[0].message)

    def test_url_with_embedded_credentials_is_masked(self):
        url = "postgres://admin:Pa55w0rd-xyz@db.internal/app"
        report = validate_env(self.contract, dict(VALID, DATABASE_URL="not a url://" + url))
        self.assertEqual(kinds(report), [("type", "DATABASE_URL")])
        self.assert_no_leak(report, "Pa55w0rd-xyz", url)

    def test_extra_sensitive_key_value_never_rendered(self):
        report = validate_env(self.contract, dict(VALID, LEGACY_PASSWORD=self.SECRET))
        self.assertEqual(kinds(report), [("extra", "LEGACY_PASSWORD")])
        self.assert_no_leak(report, self.SECRET)

    def test_secret_value_not_leaked_by_valid_config_report(self):
        report = validate_env(self.contract, VALID)
        self.assert_no_leak(report, VALID["API_TOKEN"])

    def test_sensitive_key_detection(self):
        for key in ("API_TOKEN", "db_password", "CLIENT_SECRET", "aws_access_key", "PRIVATE_KEY", "apiKey", "CREDENTIALS"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_key(key))
        for key in ("PORT", "APP_NAME", "LOG_LEVEL", "DATABASE_URL"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_key(key))

    def test_mask_value_hides_sensitive_and_shows_plain(self):
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "80"), "'80'")
        self.assertEqual(mask_value("PORT", "abc", sensitive=True), MASK)

    def test_secret_annotation_masks_even_without_sensitive_name(self):
        contract = parse_env_example("GREETING_TEXT=  # type: secret\n")
        self.assertTrue(contract.entries["GREETING_TEXT"].sensitive)
        self.assertEqual(mask_value("GREETING_TEXT", "hi", contract.entries["GREETING_TEXT"].sensitive), MASK)


class TestRenderReport(unittest.TestCase):
    def test_render_lists_each_problem(self):
        contract = parse_env_example(EXAMPLE)
        text = render_report(validate_env(contract, {"PORT": "x", "EXTRA": "1"}))
        self.assertIn("4 problem(s)", text)
        self.assertIn("[missing] required key API_TOKEN", text)
        self.assertIn("[type] PORT", text)
        self.assertIn("[extra] undocumented key EXTRA", text)


if __name__ == "__main__":
    unittest.main()
