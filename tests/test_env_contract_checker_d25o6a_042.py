import unittest

from repo_ready.env_contract_checker_d25o6a_042 import (
    MASK,
    ContractCheckReport,
    mask_value,
    parse_env_example,
    render_report,
    validate_env_candidate,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
export PORT=8080 # type: int
DEBUG=false # type: bool
API_URL="https://api.example.com/v1" # type: url
DATABASE_URL=postgres://db.example.com/app # type: url
GREETING='hello # not a comment'
FEATURE_FLAG=on # type: bool # optional
SESSION_TOKEN=changeme # type: secret
DB_PASSWORD=hunter2
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "false",
    "API_URL": "https://api.example.com/v1",
    "DATABASE_URL": "postgres://db.example.com/app",
    "GREETING": "hello",
    "SESSION_TOKEN": "s3cr3t-value",
    "DB_PASSWORD": "pw-value-123",
}


def kinds(report):
    return [(f.kind, f.variable) for f in report.findings]


class TestParse(unittest.TestCase):
    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def test_skips_comments_and_blank_lines(self):
        self.assertNotIn("Application", self.entries)
        self.assertEqual(
            set(self.entries),
            {"APP_NAME", "PORT", "DEBUG", "API_URL", "DATABASE_URL", "GREETING",
             "FEATURE_FLAG", "SESSION_TOKEN", "DB_PASSWORD"},
        )

    def test_export_prefix_is_stripped(self):
        self.assertEqual(self.entries["PORT"].example_value, "8080")

    def test_inline_comment_is_removed_from_unquoted_value(self):
        self.assertEqual(self.entries["DEBUG"].example_value, "false")

    def test_hash_inside_quotes_is_kept(self):
        self.assertEqual(self.entries["GREETING"].example_value, "hello # not a comment")

    def test_quoted_value_is_unwrapped(self):
        self.assertEqual(self.entries["API_URL"].example_value, "https://api.example.com/v1")

    def test_type_annotations_are_read(self):
        self.assertEqual(self.entries["PORT"].type, "int")
        self.assertEqual(self.entries["DEBUG"].type, "bool")
        self.assertEqual(self.entries["API_URL"].type, "url")
        self.assertEqual(self.entries["SESSION_TOKEN"].type, "secret")

    def test_unannotated_key_has_no_type(self):
        self.assertIsNone(self.entries["APP_NAME"].type)

    def test_optional_annotation_is_read(self):
        self.assertTrue(self.entries["FEATURE_FLAG"].optional)
        self.assertFalse(self.entries["PORT"].optional)

    def test_line_numbers_are_recorded(self):
        self.assertEqual(self.entries["APP_NAME"].line, 2)
        self.assertEqual(self.entries["DB_PASSWORD"].line, 10)

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("X=1 # type: float\n")

    def test_malformed_line_is_rejected_without_echoing_it(self):
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("OK=1\nnot a pair SECRETVALUE\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("SECRETVALUE", str(ctx.exception))

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('X="abc\n')

    def test_text_after_quoted_value_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('X="abc" trailing\n')

    def test_duplicate_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_crlf_line_endings(self):
        entries = parse_env_example("A=1\r\nB=2 # type: int\r\n")
        self.assertEqual(entries["B"].type, "int")


class TestValidValid(unittest.TestCase):
    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def test_valid_config_passes(self):
        report = validate_env_candidate(self.entries, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.checked, len(VALID))

    def test_optional_key_may_be_absent(self):
        report = validate_env_candidate(self.entries, VALID)
        self.assertNotIn("FEATURE_FLAG", [f.variable for f in report.findings])

    def test_empty_optional_value_is_accepted(self):
        candidate = dict(VALID, FEATURE_FLAG="")
        self.assertTrue(validate_env_candidate(self.entries, candidate).ok)

    def test_bool_words_are_accepted(self):
        for word in ("true", "FALSE", "1", "0", "yes", "off"):
            with self.subTest(word=word):
                candidate = dict(VALID, DEBUG=word)
                self.assertTrue(validate_env_candidate(self.entries, candidate).ok)

    def test_int_with_sign_is_accepted(self):
        self.assertTrue(validate_env_candidate(self.entries, dict(VALID, PORT="+9000")).ok)


class TestMissingKeys(unittest.TestCase):
    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def test_missing_required_key_is_reported(self):
        candidate = {k: v for k, v in VALID.items() if k != "APP_NAME"}
        report = validate_env_candidate(self.entries, candidate)
        self.assertEqual(kinds(report), [("missing", "APP_NAME")])

    def test_empty_required_value_counts_as_missing(self):
        report = validate_env_candidate(self.entries, dict(VALID, APP_NAME=""))
        self.assertEqual(kinds(report), [("missing", "APP_NAME")])

    def test_missing_secret_is_reported_without_value(self):
        candidate = {k: v for k, v in VALID.items() if k != "DB_PASSWORD"}
        report = validate_env_candidate(self.entries, candidate)
        self.assertEqual(kinds(report), [("missing", "DB_PASSWORD")])

    def test_missing_optional_key_is_not_reported(self):
        self.assertTrue(validate_env_candidate(self.entries, VALID).ok)

    def test_extra_undocumented_key_is_reported(self):
        report = validate_env_candidate(self.entries, dict(VALID, ROGUE_SETTING="x"))
        self.assertEqual(kinds(report), [("extra", "ROGUE_SETTING")])

    def test_extra_key_with_sensitive_name_is_masked(self):
        report = validate_env_candidate(self.entries, dict(VALID, NEW_API_KEY="leak-me-42"))
        self.assertEqual(kinds(report), [("extra", "NEW_API_KEY")])
        self.assertNotIn("leak-me-42", render_report(report))

    def test_findings_are_sorted_by_kind_then_name(self):
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        candidate["ZZZ"] = "1"
        candidate["AAA"] = "1"
        report = validate_env_candidate(self.entries, candidate)
        self.assertEqual(
            kinds(report),
            [("missing", "APP_NAME"), ("missing", "PORT"), ("extra", "AAA"), ("extra", "ZZZ")],
        )

    def test_non_string_candidate_value_is_rejected(self):
        with self.assertRaises(TypeError):
            validate_env_candidate(self.entries, dict(VALID, PORT=8080))


class TestTypeErrors(unittest.TestCase):
    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def test_int_mismatch_is_reported(self):
        report = validate_env_candidate(self.entries, dict(VALID, PORT="eighty"))
        self.assertEqual(kinds(report), [("type_mismatch", "PORT")])
        self.assertEqual(report.findings[0].display, "'eighty'")

    def test_float_is_not_int(self):
        report = validate_env_candidate(self.entries, dict(VALID, PORT="80.5"))
        self.assertEqual(kinds(report), [("type_mismatch", "PORT")])

    def test_bool_mismatch_is_reported(self):
        report = validate_env_candidate(self.entries, dict(VALID, DEBUG="maybe"))
        self.assertEqual(kinds(report), [("type_mismatch", "DEBUG")])

    def test_url_without_scheme_is_reported(self):
        report = validate_env_candidate(self.entries, dict(VALID, API_URL="api.example.com"))
        self.assertEqual(kinds(report), [("type_mismatch", "API_URL")])

    def test_url_with_whitespace_is_reported(self):
        report = validate_env_candidate(self.entries, dict(VALID, API_URL="https://a b.com"))
        self.assertEqual(kinds(report), [("type_mismatch", "API_URL")])

    def test_untyped_key_accepts_any_text(self):
        self.assertTrue(validate_env_candidate(self.entries, dict(VALID, APP_NAME="2 words")).ok)

    def test_secret_typed_key_accepts_any_non_empty_value(self):
        self.assertTrue(validate_env_candidate(self.entries, dict(VALID, SESSION_TOKEN="x")).ok)

    def test_url_credentials_are_hidden_in_type_error(self):
        report = validate_env_candidate(
            self.entries, dict(VALID, API_URL="https://user:topsecret@ bad host")
        )
        self.assertEqual(kinds(report), [("type_mismatch", "API_URL")])
        self.assertNotIn("topsecret", render_report(report))

    def test_long_value_is_truncated_in_display(self):
        report = validate_env_candidate(self.entries, dict(VALID, PORT="x" * 200))
        self.assertLessEqual(len(report.findings[0].display), 62)


class TestSecretMasking(unittest.TestCase):
    SECRET_VALUES = {
        "SESSION_TOKEN": "tok-live-AAAA1111",
        "DB_PASSWORD": "pw-live-BBBB2222",
    }

    def setUp(self):
        self.entries = parse_env_example(TEMPLATE)

    def test_secret_annotated_value_is_masked_in_type_error(self):
        # A secret-typed value is never an int, so force a mismatch via a
        # sensitive int-typed key.
        entries = parse_env_example("PORT_TOKEN=1 # type: int\n")
        report = validate_env_candidate(entries, {"PORT_TOKEN": "raw-value-XYZ"})
        self.assertEqual(kinds(report), [("type_mismatch", "PORT_TOKEN")])
        self.assertEqual(report.findings[0].display, MASK)
        self.assertNotIn("raw-value-XYZ", render_report(report))

    def test_sensitive_name_value_is_masked_in_type_error(self):
        entries = parse_env_example("DB_PORT_SECRET=1 # type: int\n")
        report = validate_env_candidate(entries, {"DB_PORT_SECRET": "rawSECRET9"})
        self.assertEqual(report.findings[0].display, MASK)
        self.assertNotIn("rawSECRET9", render_report(report))

    def test_secret_values_never_appear_in_any_output(self):
        candidate = dict(VALID, **self.SECRET_VALUES)
        candidate.pop("DB_PASSWORD")
        candidate["ROGUE_TOKEN"] = "tok-rogue-CCCC3333"
        candidate["SESSION_TOKEN"] = "tok-live-AAAA1111"
        report = validate_env_candidate(self.entries, candidate)
        text = render_report(report) + repr(report)
        for raw in ("tok-live-AAAA1111", "tok-rogue-CCCC3333"):
            self.assertNotIn(raw, text)

    def test_missing_secret_message_does_not_echo_template_value(self):
        report = validate_env_candidate(self.entries, {})
        text = render_report(report)
        self.assertIn("DB_PASSWORD", text)
        self.assertNotIn("hunter2", text)
        self.assertNotIn("changeme", text)

    def test_mask_value_hides_sensitive_names(self):
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PLAIN", "abc", sensitive=True), MASK)

    def test_mask_value_keeps_plain_values(self):
        self.assertEqual(mask_value("PLAIN", "abc"), "'abc'")

    def test_mask_value_hides_url_credentials(self):
        shown = mask_value("ENDPOINT", "https://user:pw@host/x")
        self.assertNotIn("pw", shown)
        self.assertIn("host/x", shown)

    def test_mask_value_empty_is_marked(self):
        self.assertEqual(mask_value("PLAIN", ""), '""')


class TestRender(unittest.TestCase):
    def test_ok_report(self):
        entries = parse_env_example("A=1\n")
        text = render_report(validate_env_candidate(entries, {"A": "x"}))
        self.assertEqual(text, "env contract OK (1 values checked)\n")

    def test_failing_report_lists_each_problem(self):
        entries = parse_env_example("A=1 # type: int\nB=2\n")
        text = render_report(validate_env_candidate(entries, {"A": "zz", "C": "1"}))
        self.assertIn("env contract: 3 problem(s)", text)
        self.assertIn("missing: required variable B", text)
        self.assertIn("type_mismatch: variable A", text)
        self.assertIn("extra: variable C", text)

    def test_empty_report_type(self):
        self.assertTrue(ContractCheckReport().ok)


if __name__ == "__main__":
    unittest.main()
