import unittest

from repo_ready.env_contract_checker_d27o10c_168 import (
    MASK,
    mask_value,
    masked_candidate,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo  # display name
PORT=8080 # type: int
DEBUG="false" # type: bool
DATABASE_URL= # type: url
API_BASE="https://api.example.com/v1" # type: url
GREETING="hello # not a comment"
SESSION_SECRET=   # type: secret
ACCESS_TOKEN=
"""

RAW_SECRET = "s3cr3t-VALUE-xyz"


class TestParse(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_comments_and_blank_lines_are_skipped(self):
        self.assertEqual(
            self.contract.keys(),
            sorted(["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_BASE", "GREETING", "SESSION_SECRET", "ACCESS_TOKEN"]),
        )

    def test_unquoted_value_strips_inline_comment(self):
        self.assertEqual(self.contract.entries["APP_NAME"].default, "demo")
        self.assertEqual(self.contract.entries["PORT"].default, "8080")

    def test_quoted_value_keeps_hash_inside_quotes(self):
        self.assertEqual(self.contract.entries["GREETING"].default, "hello # not a comment")

    def test_quoted_value_with_inline_type_annotation(self):
        entry = self.contract.entries["DEBUG"]
        self.assertEqual(entry.default, "false")
        self.assertEqual(entry.type, "bool")

    def test_inline_type_annotations_are_read(self):
        self.assertEqual(self.contract.entries["PORT"].type, "int")
        self.assertEqual(self.contract.entries["API_BASE"].type, "url")
        self.assertEqual(self.contract.entries["SESSION_SECRET"].type, "secret")

    def test_empty_value_is_required(self):
        self.assertTrue(self.contract.entries["DATABASE_URL"].required)
        self.assertTrue(self.contract.entries["ACCESS_TOKEN"].required)
        self.assertFalse(self.contract.entries["PORT"].required)

    def test_line_numbers_recorded(self):
        self.assertEqual(self.contract.entries["APP_NAME"].line, 2)
        self.assertEqual(self.contract.entries["ACCESS_TOKEN"].line, 9)

    def test_secret_flag_from_annotation_and_sensitive_name(self):
        self.assertTrue(self.contract.entries["SESSION_SECRET"].secret)
        self.assertTrue(self.contract.entries["ACCESS_TOKEN"].secret)
        self.assertFalse(self.contract.entries["APP_NAME"].secret)

    def test_unknown_type_annotation_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown type annotation"):
            parse_env_example("X=1  # type: float\n")

    def test_duplicate_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            parse_env_example("X=1\nX=2\n")

    def test_line_without_equals_rejected(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("NOT_A_PAIR\n")

    def test_invalid_key_name_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid key name"):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote_rejected(self):
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('X="abc\n')


class TestValidateValid(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def valid_candidate(self):
        return {
            "APP_NAME": "svc",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "https://db.example.com",
            "API_BASE": "https://x.example.com",
            "GREETING": "hi",
            "SESSION_SECRET": "abc",
            "ACCESS_TOKEN": "tok",
        }

    def test_valid_config_has_no_findings(self):
        report = validate_env(self.contract, self.valid_candidate())
        self.assertTrue(report.ok, report.render())
        self.assertEqual(report.render(), "env contract OK")

    def test_optional_key_may_be_omitted(self):
        candidate = self.valid_candidate()
        del candidate["PORT"]
        del candidate["GREETING"]
        self.assertTrue(validate_env(self.contract, candidate).ok)

    def test_empty_optional_typed_value_is_not_a_type_error(self):
        candidate = self.valid_candidate()
        candidate["PORT"] = ""
        self.assertTrue(validate_env(self.contract, candidate).ok)

    def test_validation_is_deterministic(self):
        bad = {"PORT": "x", "EXTRA_B": "1", "EXTRA_A": "2"}
        first = validate_env(self.contract, bad).render()
        second = validate_env(self.contract, bad).render()
        self.assertEqual(first, second)


class TestMissingAndExtra(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example("REQUIRED_NAME=\nOPTIONAL=fallback\nSERVICE_TOKEN=\n")

    def test_missing_required_key_reported(self):
        report = validate_env(self.contract, {"OPTIONAL": "x", "SERVICE_TOKEN": "t"})
        self.assertEqual([f.key for f in report.of_kind("missing_required")], ["REQUIRED_NAME"])

    def test_empty_required_value_counts_as_missing(self):
        report = validate_env(self.contract, {"REQUIRED_NAME": "", "SERVICE_TOKEN": "t"})
        self.assertEqual([f.key for f in report.of_kind("missing_required")], ["REQUIRED_NAME"])

    def test_missing_required_secret_reported_without_value(self):
        report = validate_env(self.contract, {"REQUIRED_NAME": "n"})
        self.assertEqual([f.key for f in report.of_kind("missing_required")], ["SERVICE_TOKEN"])

    def test_extra_undocumented_key_reported(self):
        candidate = {"REQUIRED_NAME": "n", "SERVICE_TOKEN": "t", "ROGUE_FLAG": "1"}
        report = validate_env(self.contract, candidate)
        self.assertEqual([f.key for f in report.of_kind("extra_undocumented")], ["ROGUE_FLAG"])
        self.assertEqual(report.of_kind("missing_required"), [])

    def test_extra_key_fails_report(self):
        report = validate_env(self.contract, {"REQUIRED_NAME": "n", "SERVICE_TOKEN": "t", "X_NEW": "1"})
        self.assertFalse(report.ok)


class TestTypeErrors(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(
            "PORT=80 # type: int\nDEBUG=false # type: bool\nHOME_URL=https://a.example # type: url\n"
        )

    def base(self, **overrides):
        candidate = {"PORT": "8080", "DEBUG": "true", "HOME_URL": "https://ok.example"}
        candidate.update(overrides)
        return candidate

    def mismatched(self, **overrides):
        report = validate_env(self.contract, self.base(**overrides))
        return [(f.key, f.kind) for f in report.of_kind("type_mismatch")]

    def test_int_rejects_text(self):
        self.assertEqual(self.mismatched(PORT="eighty"), [("PORT", "type_mismatch")])

    def test_int_rejects_float(self):
        self.assertEqual(self.mismatched(PORT="80.5"), [("PORT", "type_mismatch")])

    def test_int_accepts_signed_digits(self):
        self.assertEqual(self.mismatched(PORT="-1"), [])

    def test_bool_rejects_unknown_word(self):
        self.assertEqual(self.mismatched(DEBUG="maybe"), [("DEBUG", "type_mismatch")])

    def test_bool_accepts_common_spellings(self):
        for value in ("true", "False", "1", "0", "YES", "off"):
            self.assertEqual(self.mismatched(DEBUG=value), [], value)

    def test_url_rejects_missing_scheme(self):
        self.assertEqual(self.mismatched(HOME_URL="example.com"), [("HOME_URL", "type_mismatch")])

    def test_url_rejects_non_http_scheme(self):
        self.assertEqual(self.mismatched(HOME_URL="ftp://example.com"), [("HOME_URL", "type_mismatch")])

    def test_type_mismatch_message_names_type_not_value(self):
        report = validate_env(self.contract, self.base(PORT="eighty"))
        message = report.of_kind("type_mismatch")[0].message
        self.assertIn("int", message)
        self.assertNotIn("eighty", message)

    def test_multiple_type_errors_sorted_by_key(self):
        report = validate_env(self.contract, self.base(PORT="x", DEBUG="y"))
        self.assertEqual([f.key for f in report.of_kind("type_mismatch")], ["DEBUG", "PORT"])


class TestSecretMasking(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(
            "APP_NAME=svc\n"
            "SESSION_SECRET= # type: secret\n"
            "DB_PASSWORD=\n"
            "PORT=80 # type: int\n"
        )

    def test_mask_value_masks_sensitive_name(self):
        self.assertEqual(mask_value("DB_PASSWORD", RAW_SECRET), MASK)

    def test_mask_value_masks_secret_flag(self):
        self.assertEqual(mask_value("OPAQUE", RAW_SECRET, secret=True), MASK)

    def test_mask_value_keeps_plain_value(self):
        self.assertEqual(mask_value("APP_NAME", "svc"), "svc")

    def test_masked_candidate_hides_secret_annotated_value(self):
        out = masked_candidate(self.contract, {"SESSION_SECRET": RAW_SECRET, "APP_NAME": "svc"})
        self.assertEqual(out["SESSION_SECRET"], MASK)
        self.assertEqual(out["APP_NAME"], "svc")

    def test_masked_candidate_hides_sensitive_named_undocumented_value(self):
        out = masked_candidate(self.contract, {"ROGUE_API_KEY": RAW_SECRET})
        self.assertEqual(out["ROGUE_API_KEY"], MASK)

    def test_masked_candidate_hides_sensitive_named_documented_value(self):
        out = masked_candidate(self.contract, {"DB_PASSWORD": RAW_SECRET})
        self.assertEqual(out["DB_PASSWORD"], MASK)

    def test_type_mismatch_on_secret_does_not_leak_value(self):
        contract = parse_env_example("PORT=80 # type: int\nSESSION_TOKEN=\n")
        report = validate_env(contract, {"PORT": RAW_SECRET, "SESSION_TOKEN": RAW_SECRET})
        self.assertFalse(report.ok)
        self.assertNotIn(RAW_SECRET, report.render())
        self.assertNotIn(RAW_SECRET, "\n".join(str(f) for f in report.findings))

    def test_secret_annotated_type_mismatch_is_not_reported_for_nonempty_secret(self):
        contract = parse_env_example("SESSION_SECRET= # type: secret\n")
        report = validate_env(contract, {"SESSION_SECRET": RAW_SECRET})
        self.assertTrue(report.ok)

    def test_extra_sensitive_key_name_reported_without_value(self):
        contract = parse_env_example("APP_NAME=svc\n")
        report = validate_env(contract, {"APP_NAME": "svc", "STRIPE_SECRET": RAW_SECRET})
        self.assertEqual([f.key for f in report.of_kind("extra_undocumented")], ["STRIPE_SECRET"])
        self.assertNotIn(RAW_SECRET, report.render())

    def test_missing_required_secret_message_has_no_value(self):
        report = validate_env(self.contract, {"APP_NAME": "svc", "PORT": "80"})
        rendered = report.render()
        self.assertIn("DB_PASSWORD", rendered)
        self.assertNotIn(RAW_SECRET, rendered)


if __name__ == "__main__":
    unittest.main()
