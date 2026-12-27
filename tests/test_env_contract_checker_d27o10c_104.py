import unittest

from repo_ready.env_contract_checker_d27o10c_104 import (
    MASK,
    ContractEntry,
    check_env_contract,
    is_sensitive,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
# type: secret
API_TOKEN=
export REGION="us-east-1"
GREETING='hello world'
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "false",
    "DATABASE_URL": "postgres://db.internal/app",
    "API_TOKEN": "s3cr3t-value-xyz",
    "REGION": "us-east-1",
    "GREETING": "hello world",
}


def kinds(report):
    return [(f.kind, f.variable) for f in report.findings]


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self):
        entries = parse_env_example("# only a comment\n\n   \nA=1\n")
        self.assertEqual([e.name for e in entries], ["A"])

    def test_line_numbers_are_one_based(self):
        entries = parse_env_example("# c\n\nA=1\n")
        self.assertEqual(entries[0].line, 3)

    def test_export_prefix_is_accepted(self):
        entries = parse_env_example("export REGION=eu\n")
        self.assertEqual((entries[0].name, entries[0].value), ("REGION", "eu"))

    def test_double_quoted_value_keeps_hash_and_spaces(self):
        entries = parse_env_example('MSG="a # not a comment  "\n')
        self.assertEqual(entries[0].value, "a # not a comment  ")

    def test_single_quoted_value(self):
        entries = parse_env_example("MSG='hello world'\n")
        self.assertEqual(entries[0].value, "hello world")

    def test_quoted_value_with_trailing_comment(self):
        entries = parse_env_example('A="x" # type: int\n')
        self.assertEqual((entries[0].value, entries[0].annotation), ("x", "int"))

    def test_unquoted_value_ends_at_inline_comment(self):
        entries = parse_env_example("A=value # note\n")
        self.assertEqual(entries[0].value, "value")

    def test_inline_type_annotation_is_read(self):
        entries = parse_env_example("PORT=8080 # type: int\n")
        self.assertEqual(entries[0].annotation, "int")

    def test_annotation_on_comment_line_above_applies(self):
        entries = parse_env_example("# type: url\nHOME_PAGE=https://x.test\n")
        self.assertEqual(entries[0].annotation, "url")

    def test_annotation_above_does_not_leak_past_blank_line(self):
        entries = parse_env_example("# type: int\n\nNAME=abc\n")
        self.assertIsNone(entries[0].annotation)

    def test_each_annotation_is_accepted(self):
        for word in ("int", "bool", "url", "secret"):
            entries = parse_env_example(f"K=v # type: {word}\n")
            self.assertEqual(entries[0].annotation, word)

    def test_unknown_annotation_is_rejected_with_line(self):
        with self.assertRaisesRegex(ValueError, "line 2.*float"):
            parse_env_example("A=1\nB=2 # type: float\n")

    def test_missing_equals_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("JUSTAWORD\n")

    def test_invalid_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid variable name"):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_duplicate_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_required_follows_empty_template_value(self):
        entries = parse_env_example("NEEDED=\nOPTIONAL=x\n")
        self.assertTrue(entries[0].required)
        self.assertFalse(entries[1].required)


class ValidConfigTests(unittest.TestCase):
    def test_complete_valid_config_is_ok(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: ok")

    def test_optional_key_may_be_omitted(self):
        candidate = dict(GOOD)
        del candidate["APP_NAME"]
        self.assertTrue(check_env_contract(TEMPLATE, candidate).ok)

    def test_empty_optional_value_is_accepted_without_type_check(self):
        candidate = dict(GOOD, PORT="")
        self.assertTrue(check_env_contract(TEMPLATE, candidate).ok)

    def test_accepts_prebuilt_entries(self):
        entries = parse_env_example(TEMPLATE)
        self.assertTrue(check_env_contract(entries, GOOD).ok)

    def test_report_is_deterministic(self):
        bad = {"PORT": "x", "EXTRA_B": "1", "EXTRA_A": "2"}
        self.assertEqual(
            check_env_contract(TEMPLATE, bad).render(),
            check_env_contract(TEMPLATE, bad).render(),
        )


class MissingAndExtraKeyTests(unittest.TestCase):
    def test_missing_required_key_is_error(self):
        candidate = dict(GOOD)
        del candidate["DATABASE_URL"]
        report = check_env_contract(TEMPLATE, candidate)
        self.assertFalse(report.ok)
        self.assertIn(("missing_required", "DATABASE_URL"), kinds(report))

    def test_empty_required_value_counts_as_missing(self):
        candidate = dict(GOOD, DATABASE_URL="")
        self.assertIn(
            ("missing_required", "DATABASE_URL"),
            kinds(check_env_contract(TEMPLATE, candidate)),
        )

    def test_missing_required_severity_is_error(self):
        candidate = dict(GOOD)
        del candidate["DATABASE_URL"]
        finding = check_env_contract(TEMPLATE, candidate).findings[0]
        self.assertEqual(finding.severity, "error")

    def test_extra_undocumented_key_is_warning_only(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, UNDOCUMENTED="1"))
        self.assertEqual(kinds(report), [("extra_key", "UNDOCUMENTED")])
        self.assertEqual(report.findings[0].severity, "warning")
        self.assertTrue(report.ok)

    def test_findings_sorted_by_kind_then_name(self):
        candidate = {"PORT": "x", "ZZZ": "1", "AAA": "2"}
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(
            kinds(report),
            [
                ("missing_required", "API_TOKEN"),
                ("missing_required", "DATABASE_URL"),
                ("extra_key", "AAA"),
                ("extra_key", "ZZZ"),
                ("type_mismatch", "PORT"),
            ],
        )


class TypeMismatchTests(unittest.TestCase):
    def test_int_rejects_non_numeric(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, PORT="eighty"))
        self.assertIn(("type_mismatch", "PORT"), kinds(report))
        self.assertFalse(report.ok)

    def test_int_accepts_signed_digits(self):
        self.assertTrue(check_env_contract(TEMPLATE, dict(GOOD, PORT="-5")).ok)
        self.assertTrue(check_env_contract(TEMPLATE, dict(GOOD, PORT="+5")).ok)

    def test_int_rejects_float(self):
        self.assertIn(
            ("type_mismatch", "PORT"),
            kinds(check_env_contract(TEMPLATE, dict(GOOD, PORT="1.5"))),
        )

    def test_bool_accepts_common_spellings(self):
        for value in ("true", "False", "1", "0", "YES", "off"):
            self.assertTrue(
                check_env_contract(TEMPLATE, dict(GOOD, DEBUG=value)).ok, value
            )

    def test_bool_rejects_other_words(self):
        self.assertIn(
            ("type_mismatch", "DEBUG"),
            kinds(check_env_contract(TEMPLATE, dict(GOOD, DEBUG="maybe"))),
        )

    def test_url_requires_scheme_and_host(self):
        for bad in ("db.internal/app", "postgres:", "://nohost"):
            self.assertIn(
                ("type_mismatch", "DATABASE_URL"),
                kinds(check_env_contract(TEMPLATE, dict(GOOD, DATABASE_URL=bad))),
                bad,
            )

    def test_url_accepts_valid_url(self):
        self.assertTrue(
            check_env_contract(
                TEMPLATE, dict(GOOD, DATABASE_URL="https://example.test/x")
            ).ok
        )

    def test_type_mismatch_message_quotes_non_sensitive_value(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, PORT="eighty"))
        self.assertIn("'eighty'", report.findings[0].message)

    def test_unannotated_key_is_never_type_checked(self):
        self.assertTrue(check_env_contract(TEMPLATE, dict(GOOD, APP_NAME="!!")).ok)

    def test_non_string_candidate_value_raises(self):
        with self.assertRaises(TypeError):
            check_env_contract(TEMPLATE, dict(GOOD, PORT=8080))


class SecretMaskingTests(unittest.TestCase):
    SECRET = "s3cr3t-value-xyz"

    def assertNoLeak(self, report, *values):
        text = report.render() + repr(report.findings)
        for value in values:
            self.assertNotIn(value, text)

    def test_secret_annotated_valid_value_is_not_in_render(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertNoLeak(report, self.SECRET)

    def test_secret_annotated_key_missing_is_reported(self):
        template = "# type: secret\nVENDOR_CODE=\n"
        report = check_env_contract(template, {"OTHER": "x"})
        self.assertEqual(kinds(report), [("missing_required", "VENDOR_CODE"), ("extra_key", "OTHER")])

    def test_sensitive_named_value_never_appears_in_type_mismatch(self):
        # A sensitive name with an int annotation: the bad value must be masked.
        template = "DB_PASSWORD_PORT= # type: int\n"
        bad = "hunter2-not-an-int"
        report = check_env_contract(template, {"DB_PASSWORD_PORT": bad})
        self.assertIn(("type_mismatch", "DB_PASSWORD_PORT"), kinds(report))
        self.assertIn(MASK, report.findings[0].message)
        self.assertNoLeak(report, bad)

    def test_sensitive_named_value_is_masked_even_with_untyped_key(self):
        template = "API_KEY=\n"
        report = check_env_contract(template, {"API_KEY": "abc123"})
        self.assertTrue(report.ok)
        self.assertNoLeak(report, "abc123")

    def test_extra_sensitive_key_value_never_appears(self):
        report = check_env_contract("A=1\n", {"A": "1", "AUTH_TOKEN": "leak-me"})
        self.assertEqual(kinds(report), [("extra_key", "AUTH_TOKEN")])
        self.assertNoLeak(report, "leak-me")

    def test_extra_key_named_secret_is_detected_as_sensitive(self):
        self.assertTrue(is_sensitive("MY_SECRET_THING"))
        self.assertTrue(is_sensitive("db_password"))
        self.assertTrue(is_sensitive("PRIVATE_NOTE"))
        self.assertFalse(is_sensitive("APP_NAME"))

    def test_mask_value_hides_secret_annotated_value(self):
        self.assertEqual(mask_value("PLAIN", "visible", "secret"), MASK)
        self.assertEqual(mask_value("PLAIN", "visible"), "visible")

    def test_mask_value_hides_sensitive_named_value(self):
        self.assertEqual(mask_value("CLIENT_SECRET", "topsecret"), MASK)

    def test_secret_annotation_from_template_drives_masking(self):
        entries = parse_env_example("# type: secret\nPLAIN_NAME=x\n")
        self.assertIsInstance(entries[0], ContractEntry)
        self.assertTrue(entries[0].sensitive)

    def test_secret_annotated_value_never_appears_in_missing_message(self):
        template = "TOKEN_VALUE= # type: secret\n"
        report = check_env_contract(template, {"TOKEN_VALUE": ""})
        self.assertEqual(kinds(report), [("missing_required", "TOKEN_VALUE")])
        self.assertIn("TOKEN_VALUE", report.render())


if __name__ == "__main__":
    unittest.main()
