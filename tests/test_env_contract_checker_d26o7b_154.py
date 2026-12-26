import unittest

from repo_ready.env_contract_checker_d26o7b_154 import (
    KINDS,
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8000  # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
SIGNING_KEY=  # type: secret
PLAIN='single quoted'
"""

GOOD = {
    "APP_NAME": "demo app",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgresql://db.internal:5432/app",
    "API_TOKEN": "tok-live-abc123",
    "SIGNING_KEY": "sig-live-xyz789",
    "PLAIN": "x",
}

RAW_SECRETS = ["tok-live-abc123", "sig-live-xyz789", "hunter2-pass"]


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        entries = parse_env_example("# header\n\n   # indented\nA=1\n")
        self.assertEqual([e.key for e in entries], ["A"])

    def test_export_prefix_is_accepted(self):
        entries = parse_env_example("export FOO=bar\n")
        self.assertEqual((entries[0].key, entries[0].value), ("FOO", "bar"))

    def test_double_quoted_value_keeps_hash_inside(self):
        entries = parse_env_example('A="x # not a comment"\n')
        self.assertEqual(entries[0].value, "x # not a comment")

    def test_single_quoted_value_with_trailing_comment(self):
        entries = parse_env_example("A='v'  # type: int\n")
        self.assertEqual((entries[0].value, entries[0].type), ("v", "int"))

    def test_unquoted_value_ends_at_inline_comment(self):
        entries = parse_env_example("A=value  # note\n")
        self.assertEqual(entries[0].value, "value")
        self.assertEqual(entries[0].type, "string")

    def test_hash_without_leading_space_is_literal(self):
        entries = parse_env_example("URL=http://h/a#frag\n")
        self.assertEqual(entries[0].value, "http://h/a#frag")

    def test_each_inline_type_annotation_is_recognised(self):
        types = {e.key: e.type for e in parse_env_example(TEMPLATE)}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["API_TOKEN"], "secret")
        self.assertEqual(types["APP_NAME"], "string")

    def test_secret_annotation_sets_secret_flag(self):
        entries = {e.key: e for e in parse_env_example(TEMPLATE)}
        self.assertTrue(entries["API_TOKEN"].secret)
        self.assertFalse(entries["PORT"].secret)

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1  # type: float\n")

    def test_malformed_line_is_rejected_without_echoing_it(self):
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("just some text hunter2-pass\n")
        self.assertNotIn("hunter2-pass", str(ctx.exception))

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="open\n')

    def test_empty_value_is_required_and_non_empty_is_optional(self):
        entries = {e.key: e for e in parse_env_example(TEMPLATE)}
        self.assertTrue(entries["DATABASE_URL"].required)
        self.assertFalse(entries["PORT"].required)


class ValidConfigTests(unittest.TestCase):
    def test_complete_valid_config_is_ok(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertTrue(report.ok, report.render())
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: OK")

    def test_optional_keys_may_be_omitted(self):
        candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "DEBUG", "APP_NAME")}
        self.assertTrue(check_env_contract(TEMPLATE, candidate).ok)

    def test_empty_candidate_value_counts_as_unset(self):
        candidate = dict(GOOD, PORT="")
        self.assertTrue(check_env_contract(TEMPLATE, candidate).ok)

    def test_bool_and_none_candidate_values_are_handled(self):
        candidate = dict(GOOD, DEBUG=True, APP_NAME=None)
        self.assertTrue(check_env_contract(TEMPLATE, candidate).ok)

    def test_report_to_dict_matches_ok(self):
        self.assertEqual(check_env_contract(TEMPLATE, GOOD).to_dict(), {"ok": True, "findings": []})


class MissingKeyTests(unittest.TestCase):
    def test_missing_required_key_is_reported(self):
        candidate = {k: v for k, v in GOOD.items() if k != "DATABASE_URL"}
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing_required", "DATABASE_URL")])

    def test_empty_required_value_is_reported_as_missing(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, API_TOKEN=""))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing_required", "API_TOKEN")])

    def test_every_missing_required_key_is_reported(self):
        report = check_env_contract(TEMPLATE, {})
        missing = [f.key for f in report.findings if f.kind == "missing_required"]
        self.assertEqual(missing, ["API_TOKEN", "DATABASE_URL", "SIGNING_KEY"])

    def test_missing_optional_key_is_not_reported(self):
        report = check_env_contract(TEMPLATE, {k: v for k, v in GOOD.items() if k != "PLAIN"})
        self.assertTrue(report.ok)

    def test_extra_undocumented_key_is_reported(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, SECRET_EXTRA="abc"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra_undocumented", "SECRET_EXTRA")])

    def test_extra_key_message_does_not_include_its_value(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, STRAY="visible-value-123"))
        self.assertNotIn("visible-value-123", report.render())


class TypeMismatchTests(unittest.TestCase):
    def test_int_rejects_non_numeric(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, PORT="eighty"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type_mismatch", "PORT")])

    def test_int_accepts_signed_digits(self):
        self.assertTrue(check_env_contract(TEMPLATE, dict(GOOD, PORT="-1")).ok)

    def test_bool_rejects_unknown_word(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, DEBUG="maybe"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type_mismatch", "DEBUG")])

    def test_bool_accepts_all_documented_spellings(self):
        for spelling in ("true", "FALSE", "1", "0", "Yes", "no", "on", "OFF"):
            with self.subTest(spelling=spelling):
                self.assertTrue(check_env_contract(TEMPLATE, dict(GOOD, DEBUG=spelling)).ok)

    def test_url_rejects_missing_scheme_or_host(self):
        for bad in ("db.internal:5432", "postgres://", "ftp-ish"):
            with self.subTest(bad=bad):
                report = check_env_contract(TEMPLATE, dict(GOOD, DATABASE_URL=bad))
                self.assertEqual([f.kind for f in report.findings], ["type_mismatch"])

    def test_type_mismatch_message_names_expected_type(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, PORT="x"))
        self.assertIn("integer", report.findings[0].message)

    def test_findings_are_sorted_by_kind_then_key(self):
        report = check_env_contract(TEMPLATE, {"ZZZ": "1", "PORT": "x", "DEBUG": "maybe"})
        kinds = [f.kind for f in report.findings]
        self.assertEqual(kinds, sorted(kinds, key=KINDS.index))
        self.assertEqual(report.findings[0].kind, "missing_required")
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings][-3:],
            [("extra_undocumented", "ZZZ"), ("type_mismatch", "DEBUG"), ("type_mismatch", "PORT")],
        )
        self.assertEqual(len(report.findings), 6)


class MaskingTests(unittest.TestCase):
    def assert_no_raw_secret(self, report, candidate):
        rendered = report.render() + repr(report.to_dict())
        for secret in RAW_SECRETS + ["hunter2-pass"]:
            self.assertNotIn(secret, rendered)

    def test_secret_annotated_value_is_never_printed_on_type_error(self):
        # A secret annotation masks the value even when its name looks harmless.
        template = "CONN=  # type: secret\nPORT=1  # type: int\n"
        report = check_env_contract(template, {"CONN": "hunter2-pass", "PORT": "x"})
        self.assertEqual([f.key for f in report.findings], ["PORT"])  # CONN is accepted
        self.assertNotIn("hunter2-pass", report.render())

    def test_sensitive_named_value_is_masked_on_type_error(self):
        # Unannotated, so only the sensitive name triggers masking.
        template = "API_TOKEN=  # type: int\n"
        report = check_env_contract(template, {"API_TOKEN": "tok-live-abc123"})
        self.assertEqual([f.kind for f in report.findings], ["type_mismatch"])
        self.assertNotIn("tok-live-abc123", report.render())
        self.assertIn(MASK, report.findings[0].message)

    def test_secret_values_never_appear_in_any_output(self):
        candidate = dict(GOOD, PORT="bad-int", DEBUG="bad-bool", DATABASE_URL="nope")
        candidate["API_TOKEN"] = "tok-live-abc123"
        candidate["SIGNING_KEY"] = "sig-live-xyz789"
        candidate["EXTRA_PASSWORD"] = "hunter2-pass"  # undocumented and sensitive
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(len(report.findings), 4)
        self.assert_no_raw_secret(report, candidate)

    def test_mask_value_hides_sensitive_and_secret_values(self):
        self.assertEqual(mask_value("API_TOKEN", "tok-live-abc123"), MASK)
        self.assertEqual(mask_value("CONN", "hunter2-pass", secret=True), MASK)

    def test_mask_value_shows_plain_values(self):
        self.assertEqual(mask_value("PORT", "8000"), "'8000'")

    def test_mask_value_redacts_url_password(self):
        shown = mask_value("DATABASE_URL", "postgresql://app:hunter2-pass@db/x")
        self.assertNotIn("hunter2-pass", shown)
        self.assertIn("app", shown)

    def test_mask_value_truncates_long_values(self):
        self.assertLessEqual(len(mask_value("NOTE", "a" * 500)), 90)

    def test_sensitive_name_detection(self):
        for name in ("API_KEY", "APIKEY", "DB_PASSWORD", "AUTH_HEADER", "SESSION_SECRET",
                     "ACCESS_KEY_ID", "GITHUB_TOKEN", "PRIVATE_KEY", "SIGNING_KEY", "KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "MONKEY_COUNT", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_key_is_masked_in_type_mismatch(self):
        template = "ACCESS_KEY=  # type: url\n"
        report = check_env_contract(template, {"ACCESS_KEY": "AKIA-hunter2-pass"})
        self.assertEqual([f.kind for f in report.findings], ["type_mismatch"])
        self.assertNotIn("AKIA-hunter2-pass", report.render())
        self.assertIn(MASK, report.findings[0].message)


if __name__ == "__main__":
    unittest.main()
