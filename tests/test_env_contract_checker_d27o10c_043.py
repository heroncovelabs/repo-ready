import unittest

from repo_ready.env_contract_checker_d27o10c_043 import (
    MASK,
    EnvExampleParseError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    validate_candidate,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo        # plain optional value
DEBUG=false          # type: bool
PORT=8080            # type: int
DATABASE_URL=        # type: url
API_TOKEN=           # type: secret
GREETING="hello # world"
export REGION='eu-west-1'
"""

VALID = {
    "DATABASE_URL": "postgres://db.internal/app",
    "API_TOKEN": "tok-live-7f3c9a",
    "PORT": "9000",
    "DEBUG": "yes",
}


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        specs = parse_env_example("# only a comment\n\n   \nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_inline_comment_is_not_part_of_unquoted_value(self):
        specs = parse_env_example("APP_NAME=demo   # plain optional value\n")
        self.assertFalse(specs["APP_NAME"].required)
        self.assertIsNone(specs["APP_NAME"].type)

    def test_quoted_value_keeps_hash_and_export_prefix_is_accepted(self):
        specs = parse_env_example(TEMPLATE)
        self.assertIn("GREETING", specs)
        self.assertIn("REGION", specs)
        self.assertFalse(specs["GREETING"].required)
        self.assertFalse(specs["REGION"].required)

    def test_type_annotations_are_read(self):
        specs = parse_env_example(TEMPLATE)
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")

    def test_empty_value_means_required(self):
        specs = parse_env_example(TEMPLATE)
        self.assertTrue(specs["DATABASE_URL"].required)
        self.assertTrue(specs["API_TOKEN"].required)
        self.assertFalse(specs["PORT"].required)

    def test_secret_annotation_marks_secret(self):
        specs = parse_env_example("NOTE=abc  # type: secret\n")
        self.assertTrue(specs["NOTE"].secret)

    def test_sensitive_name_marks_secret_without_annotation(self):
        specs = parse_env_example("DB_PASSWORD=\n")
        self.assertTrue(specs["DB_PASSWORD"].secret)

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaises(EnvExampleParseError) as ctx:
            parse_env_example("A=1  # type: float\n")
        self.assertEqual(ctx.exception.line, 1)

    def test_malformed_line_is_rejected_with_line_number(self):
        with self.assertRaises(EnvExampleParseError) as ctx:
            parse_env_example("A=1\nnot a pair\n")
        self.assertEqual(ctx.exception.line, 2)

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvExampleParseError):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvExampleParseError):
            parse_env_example("A='oops\n")


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_has_no_findings(self):
        report = check_env_contract(TEMPLATE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: ok")

    def test_optional_keys_may_be_absent(self):
        report = check_env_contract("APP_NAME=demo\nPORT=8080  # type: int\n", {})
        self.assertTrue(report.ok)

    def test_empty_optional_value_is_not_type_checked(self):
        report = check_env_contract("PORT=8080  # type: int\n", {"PORT": ""})
        self.assertTrue(report.ok)


class TestMissingAndExtraKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self):
        candidate = dict(VALID)
        del candidate["DATABASE_URL"]
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual([f.kind for f in report.findings], ["missing"])
        self.assertEqual(report.findings[0].key, "DATABASE_URL")

    def test_empty_required_value_counts_as_missing(self):
        candidate = dict(VALID, API_TOKEN="")
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing", "API_TOKEN")])

    def test_extra_undocumented_key_is_reported(self):
        candidate = dict(VALID, UNDOCUMENTED_FLAG="1")
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra", "UNDOCUMENTED_FLAG")])

    def test_missing_and_extra_are_both_reported_sorted(self):
        candidate = {"ZZ_EXTRA": "x", "AA_EXTRA": "y"}
        report = check_env_contract(TEMPLATE, candidate)
        keys = [(f.kind, f.key) for f in report.findings]
        self.assertEqual(
            keys,
            [
                ("missing", "API_TOKEN"),
                ("missing", "DATABASE_URL"),
                ("extra", "AA_EXTRA"),
                ("extra", "ZZ_EXTRA"),
            ],
        )

    def test_rendered_report_counts_problems(self):
        report = check_env_contract(TEMPLATE, {})
        self.assertTrue(report.render().startswith("env contract: 2 problem(s)"))


class TestTypeErrors(unittest.TestCase):
    def test_int_type_mismatch(self):
        report = check_env_contract(TEMPLATE, dict(VALID, PORT="eighty"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "PORT")])
        self.assertIn("expected an integer", report.findings[0].message)

    def test_bool_type_mismatch(self):
        report = check_env_contract(TEMPLATE, dict(VALID, DEBUG="maybe"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "DEBUG")])

    def test_url_type_mismatch(self):
        report = check_env_contract(TEMPLATE, dict(VALID, DATABASE_URL="not a url"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "DATABASE_URL")])

    def test_valid_bool_and_int_words_are_accepted(self):
        for word in ("true", "False", "1", "0", "ON", "no"):
            self.assertTrue(check_env_contract(TEMPLATE, dict(VALID, DEBUG=word)).ok, word)
        self.assertTrue(check_env_contract(TEMPLATE, dict(VALID, PORT="-5")).ok)

    def test_non_numeric_int_with_secret_name_is_still_masked(self):
        spec_text = "RETRY_TOKEN=3  # type: int\n"
        report = check_env_contract(spec_text, {"RETRY_TOKEN": "abc-super-secret"})
        self.assertEqual([f.kind for f in report.findings], ["type"])
        self.assertNotIn("abc-super-secret", report.render())


class TestSecretMasking(unittest.TestCase):
    SECRET_VALUE = "tok-live-7f3c9a"

    def test_secret_annotated_value_never_appears(self):
        report = check_env_contract(TEMPLATE, dict(VALID, API_TOKEN=self.SECRET_VALUE, PORT="x"))
        rendered = report.render()
        self.assertNotIn(self.SECRET_VALUE, rendered)
        self.assertNotIn(self.SECRET_VALUE, repr(report.findings))

    def test_sensitive_int_mismatch_masks_value(self):
        # Secret-annotated values are never type-checked, but a sensitive-named
        # key with an int annotation must still be masked when it fails.
        report = check_env_contract("DB_PASSWORD=\nTOKEN_TTL=3  # type: int\n", {"DB_PASSWORD": "pw-hunter2", "TOKEN_TTL": "soon-xyz"})
        rendered = report.render()
        self.assertNotIn("soon-xyz", rendered)
        self.assertIn(MASK, rendered)

    def test_sensitive_named_extra_value_is_masked(self):
        report = check_env_contract(TEMPLATE, dict(VALID, LEGACY_API_KEY="zzz-legacy-key-123"))
        rendered = report.render()
        self.assertNotIn("zzz-legacy-key-123", rendered)
        self.assertIn("LEGACY_API_KEY", rendered)
        self.assertIn(MASK, rendered)

    def test_non_sensitive_extra_value_is_shown(self):
        report = check_env_contract(TEMPLATE, dict(VALID, LOG_FORMAT="json"))
        self.assertIn("'json'", report.render())

    def test_secret_values_masked_even_when_mismatched_type_is_reported(self):
        report = check_env_contract("CLIENT_SECRET=\n", {"CLIENT_SECRET": "s3cr3t-value"})
        self.assertTrue(report.ok)
        report = validate_candidate(parse_env_example("CLIENT_SECRET=\n"), {"CLIENT_SECRET": ""})
        self.assertEqual([f.kind for f in report.findings], ["missing"])
        self.assertNotIn("s3cr3t-value", report.render())

    def test_sensitive_name_detection(self):
        self.assertTrue(is_sensitive_name("API_KEY"))
        self.assertTrue(is_sensitive_name("db-password"))
        self.assertTrue(is_sensitive_name("privateKey"))
        self.assertFalse(is_sensitive_name("PORT"))
        self.assertFalse(is_sensitive_name("APP_NAME"))


class TestDeterminism(unittest.TestCase):
    def test_same_input_gives_identical_report(self):
        candidate = {"ZED": "1", "ALPHA": "2", "PORT": "nope"}
        first = check_env_contract(TEMPLATE, candidate)
        second = check_env_contract(TEMPLATE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first.render(), second.render())


if __name__ == "__main__":
    unittest.main()
