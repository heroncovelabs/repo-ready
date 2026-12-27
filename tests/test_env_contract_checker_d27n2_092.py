import unittest

from repo_ready.env_contract_checker_d27n2_092 import (
    MASK,
    EnvExampleError,
    check_contract,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
API_URL="https://api.example.com" # type: url
DB_PASSWORD=changeme # type: secret
TOKEN_TTL=60 # type: int
export LOG_LEVEL='info'
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "false",
    "API_URL": "https://api.example.com",
    "DB_PASSWORD": "s3cr3t-value",
    "TOKEN_TTL": "60",
    "LOG_LEVEL": "info",
}


def kinds(report):
    return [(f.kind, f.variable) for f in report.findings]


class TestParse(unittest.TestCase):
    def setUp(self):
        self.entries = {e.name: e for e in parse_env_example(TEMPLATE)}

    def test_comments_and_blank_lines_are_skipped(self):
        self.assertEqual(
            list(self.entries), ["APP_NAME", "PORT", "DEBUG", "API_URL", "DB_PASSWORD", "TOKEN_TTL", "LOG_LEVEL"]
        )

    def test_line_numbers_are_recorded(self):
        self.assertEqual(self.entries["APP_NAME"].line, 2)
        self.assertEqual(self.entries["LOG_LEVEL"].line, 8)

    def test_unquoted_value_ends_at_inline_comment(self):
        self.assertEqual(self.entries["PORT"].value, "8080")

    def test_double_quoted_value(self):
        self.assertEqual(self.entries["API_URL"].value, "https://api.example.com")

    def test_single_quoted_value_with_export(self):
        self.assertEqual(self.entries["LOG_LEVEL"].value, "info")

    def test_hash_inside_quotes_is_not_a_comment(self):
        entries = parse_env_example('COLOR="#fff"\n')
        self.assertEqual(entries[0].value, "#fff")
        self.assertIsNone(entries[0].type)

    def test_type_annotations_are_read(self):
        self.assertEqual(self.entries["PORT"].type, "int")
        self.assertEqual(self.entries["DEBUG"].type, "bool")
        self.assertEqual(self.entries["API_URL"].type, "url")
        self.assertEqual(self.entries["DB_PASSWORD"].type, "secret")
        self.assertIsNone(self.entries["APP_NAME"].type)

    def test_secret_annotation_marks_sensitive(self):
        self.assertTrue(self.entries["DB_PASSWORD"].sensitive)

    def test_plain_name_is_not_sensitive(self):
        self.assertFalse(self.entries["PORT"].sensitive)

    def test_sensitive_name_with_int_type_keeps_type(self):
        entry = self.entries["TOKEN_TTL"]
        self.assertEqual(entry.type, "int")
        self.assertTrue(entry.sensitive)

    def test_unknown_annotation_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("X=1 # type: float\n")

    def test_malformed_line_is_rejected_without_echoing_it(self):
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("NOT A VALID LINE hunter2\n")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_key_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('X="abc\n')

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("X=1\nX=2\n")


class TestSensitivity(unittest.TestCase):
    def test_sensitive_segments_detected(self):
        for name in ("API_TOKEN", "client_secret", "DB_PASSWORD", "PRIVATE_KEY", "TOKEN_TTL"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_ordinary_names_not_sensitive(self):
        for name in ("PORT", "APP_NAME", "MONKEY", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self):
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("8080", False), "8080")


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_passes(self):
        report = check_contract(parse_env_example(TEMPLATE), GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(format_report(report), "OK: environment matches .env.example")

    def test_untyped_value_accepts_anything(self):
        entries = parse_env_example("NAME=x\n")
        self.assertTrue(check_contract(entries, {"NAME": "anything at all"}).ok)

    def test_empty_template_and_empty_candidate(self):
        self.assertTrue(check_contract([], {}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def test_missing_required_key_reported(self):
        candidate = dict(GOOD)
        del candidate["PORT"]
        report = check_contract(self.entries, candidate)
        self.assertIn(("missing", "PORT"), kinds(report))
        self.assertEqual(len(report.findings), 1)

    def test_missing_sensitive_key_reported_by_name(self):
        candidate = dict(GOOD)
        del candidate["DB_PASSWORD"]
        report = check_contract(self.entries, candidate)
        self.assertEqual(kinds(report), [("missing", "DB_PASSWORD")])

    def test_extra_undocumented_key_reported(self):
        candidate = dict(GOOD, UNDOCUMENTED="x")
        report = check_contract(self.entries, candidate)
        self.assertEqual(kinds(report), [("extra", "UNDOCUMENTED")])

    def test_missing_and_extra_sorted_by_kind_then_name(self):
        candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "APP_NAME")}
        candidate["ZZZ"] = "1"
        candidate["AAA"] = "1"
        report = check_contract(self.entries, candidate)
        self.assertEqual(
            kinds(report),
            [("missing", "APP_NAME"), ("missing", "PORT"), ("extra", "AAA"), ("extra", "ZZZ")],
        )


class TestTypeErrors(unittest.TestCase):
    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def check_one(self, name, value):
        return check_contract(self.entries, dict(GOOD, **{name: value}))

    def test_int_rejects_text(self):
        self.assertEqual(kinds(self.check_one("PORT", "eighty")), [("type_mismatch", "PORT")])

    def test_int_rejects_float(self):
        self.assertEqual(kinds(self.check_one("PORT", "1.5")), [("type_mismatch", "PORT")])

    def test_int_accepts_signed(self):
        self.assertTrue(self.check_one("PORT", "-3").ok)

    def test_bool_rejects_maybe(self):
        self.assertEqual(kinds(self.check_one("DEBUG", "maybe")), [("type_mismatch", "DEBUG")])

    def test_bool_accepts_case_insensitive_true(self):
        self.assertTrue(self.check_one("DEBUG", "TRUE").ok)

    def test_url_rejects_missing_scheme(self):
        self.assertEqual(kinds(self.check_one("API_URL", "api.example.com")), [("type_mismatch", "API_URL")])

    def test_url_rejects_empty(self):
        self.assertEqual(kinds(self.check_one("API_URL", "")), [("type_mismatch", "API_URL")])

    def test_url_accepts_http(self):
        self.assertTrue(self.check_one("API_URL", "http://localhost:8000").ok)

    def test_secret_rejects_empty(self):
        self.assertEqual(kinds(self.check_one("DB_PASSWORD", "")), [("type_mismatch", "DB_PASSWORD")])

    def test_sensitive_name_with_int_type_is_type_checked(self):
        report = self.check_one("TOKEN_TTL", "soon")
        self.assertEqual(kinds(report), [("type_mismatch", "TOKEN_TTL")])

    def test_sensitive_int_valid_passes(self):
        self.assertTrue(self.check_one("TOKEN_TTL", "3600").ok)

    def test_non_string_value_is_type_error(self):
        report = self.check_one("PORT", 8080)
        self.assertEqual(kinds(report), [("type_mismatch", "PORT")])

    def test_type_mismatch_message_names_type(self):
        report = self.check_one("PORT", "eighty")
        self.assertIn("integer", report.findings[0].message)
        self.assertIn("type int", report.findings[0].message)


class TestSecretMasking(unittest.TestCase):
    SECRET_VALUE = "hunter2-very-secret"

    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def assert_no_raw(self, report, *raw_values):
        text = format_report(report) + repr(report.findings)
        for raw in raw_values:
            self.assertNotIn(raw, text)

    def test_secret_value_masked_in_type_error(self):
        candidate = dict(GOOD, DB_PASSWORD="")
        report = check_contract(self.entries, candidate)
        self.assertEqual(report.findings[0].shown, MASK)
        self.assert_no_raw(report, "hunter2")

    def test_sensitive_name_value_masked_in_type_error(self):
        candidate = dict(GOOD, TOKEN_TTL=self.SECRET_VALUE)
        report = check_contract(self.entries, candidate)
        self.assertEqual(kinds(report), [("type_mismatch", "TOKEN_TTL")])
        self.assert_no_raw(report, self.SECRET_VALUE)
        self.assertIn(MASK, report.findings[0].message)

    def test_sensitive_name_value_masked_when_non_string(self):
        entries = parse_env_example("API_KEY=\n")
        report = check_contract(entries, {"API_KEY": 12345})
        self.assert_no_raw(report, "12345")

    def test_template_default_of_sensitive_key_never_echoed(self):
        entries = parse_env_example("DB_PASSWORD=template-default-pw\n")
        report = check_contract(entries, {"DB_PASSWORD": "x", "EXTRA_TOKEN": "y"})
        self.assert_no_raw(report, "template-default-pw")

    def test_sensitive_value_masked_for_secret_annotated_non_sensitive_name(self):
        entries = parse_env_example("CERT=abc # type: secret\n")
        report = check_contract(entries, {"CERT": ""})
        self.assert_no_raw(report, "abc")
        self.assertEqual(report.findings[0].shown, MASK)

    def test_non_sensitive_value_is_shown(self):
        report = check_contract(self.entries, dict(GOOD, PORT="eighty"))
        self.assertEqual(report.findings[0].shown, "eighty")

    def test_secret_key_names_still_reported(self):
        candidate = dict(GOOD, DB_PASSWORD=self.SECRET_VALUE)
        del candidate["TOKEN_TTL"]
        report = check_contract(self.entries, candidate)
        self.assertIn("TOKEN_TTL", format_report(report))
        self.assert_no_raw(report, self.SECRET_VALUE)


class TestFormatReport(unittest.TestCase):
    def test_lists_each_finding_with_kind(self):
        entries = parse_env_example("PORT=1 # type: int\n")
        text = format_report(check_contract(entries, {"PORT": "x", "EXTRA": "1"}))
        self.assertIn("2 problem(s) found:", text)
        self.assertIn("[type_mismatch] PORT", text)
        self.assertIn("[extra] EXTRA", text)


if __name__ == "__main__":
    unittest.main()
