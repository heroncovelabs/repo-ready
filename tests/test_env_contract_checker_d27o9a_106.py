import unittest

from repo_ready.env_contract_checker_d27o9a_106 import (
    MASK,
    EnvContractError,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # plain string
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
SERVICE_SECRET=change-me # type: secret
QUOTED="hello world" # type: url
SINGLE='https://example.com/a b'
export LOG_LEVEL=info
REGION=us-east-1 # required
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "false",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "s3cr3t-value-XYZ",
    "SERVICE_SECRET": "another-s3cret",
    "QUOTED": "https://example.com/quoted",
    "SINGLE": "https://example.com/a b",
    "LOG_LEVEL": "info",
    "REGION": "eu-west-1",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_comments_and_blank_lines_are_skipped(self) -> None:
        self.assertNotIn("Application", self.specs)
        self.assertEqual(
            set(self.specs),
            {"APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "SERVICE_SECRET", "QUOTED", "SINGLE", "LOG_LEVEL", "REGION"},
        )

    def test_inline_comment_stripped_from_unquoted_value(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo")
        self.assertEqual(self.specs["PORT"].default, "8080")

    def test_double_quoted_value_keeps_inner_spaces(self) -> None:
        self.assertEqual(self.specs["QUOTED"].default, "hello world")

    def test_single_quoted_value_keeps_inner_spaces(self) -> None:
        self.assertEqual(self.specs["SINGLE"].default, "https://example.com/a b")

    def test_export_prefix_is_accepted(self) -> None:
        self.assertEqual(self.specs["LOG_LEVEL"].default, "info")

    def test_inline_type_annotations_are_read(self) -> None:
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["API_TOKEN"].type, "secret")
        self.assertIsNone(self.specs["APP_NAME"].type)

    def test_secret_type_marks_spec_secret(self) -> None:
        self.assertTrue(self.specs["API_TOKEN"].secret)
        self.assertFalse(self.specs["PORT"].secret)

    def test_empty_default_is_required(self) -> None:
        self.assertTrue(self.specs["DATABASE_URL"].required)
        self.assertTrue(self.specs["API_TOKEN"].required)

    def test_non_empty_default_is_optional(self) -> None:
        self.assertFalse(self.specs["APP_NAME"].required)
        self.assertFalse(self.specs["PORT"].required)

    def test_required_annotation_without_empty_default(self) -> None:
        self.assertTrue(self.specs["REGION"].required)
        self.assertEqual(self.specs["REGION"].default, "us-east-1")

    def test_line_numbers_are_recorded(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["REGION"].line, 11)

    def test_type_annotation_is_case_insensitive(self) -> None:
        specs = parse_env_example("X=1 # Type: INT\n")
        self.assertEqual(specs["X"].type, "int")

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("X=1 # type: float\n")
        self.assertIn("line 1", str(ctx.exception))

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_line_error_hides_line_text(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("API_TOKEN supersecretvalue\n")
        self.assertIn("line 1", str(ctx.exception))
        self.assertNotIn("supersecretvalue", str(ctx.exception))

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_text_after_closing_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unexpected text"):
            parse_env_example('A="x" y\n')

    def test_hash_inside_unquoted_value_without_space_is_kept(self) -> None:
        specs = parse_env_example("COLOR=#ff0000\nHASH=a#b\n")
        self.assertEqual(specs["HASH"].default, "a#b")
        self.assertEqual(specs["COLOR"].default, "")

    def test_hash_inside_quoted_value_is_kept(self) -> None:
        specs = parse_env_example('A="x # y"\n')
        self.assertEqual(specs["A"].default, "x # y")


class TestValidateValid(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = validate_env(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("APP_NAME", "PORT", "DEBUG", "LOG_LEVEL")}
        self.assertTrue(validate_env(self.specs, candidate).ok)

    def test_valid_int_forms(self) -> None:
        for value in ("0", "-5", "+7", "12345"):
            with self.subTest(value=value):
                self.assertTrue(validate_env(self.specs, {**VALID, "PORT": value}).ok)

    def test_valid_bool_forms(self) -> None:
        for value in ("true", "FALSE", "1", "0", "yes", "No", "on", "OFF"):
            with self.subTest(value=value):
                self.assertTrue(validate_env(self.specs, {**VALID, "DEBUG": value}).ok)

    def test_valid_url_forms(self) -> None:
        for value in ("https://a.example", "postgres://u@h:5432/db", "s3://bucket/key"):
            with self.subTest(value=value):
                self.assertTrue(validate_env(self.specs, {**VALID, "DATABASE_URL": value}).ok)


class TestMissingKeys(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_missing_required_key_reported(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DATABASE_URL"}
        report = validate_env(self.specs, candidate)
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("missing", "DATABASE_URL")])

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = validate_env(self.specs, {**VALID, "REGION": ""})
        self.assertEqual([(i.kind, i.key) for i in report.of_kind("missing")], [("missing", "REGION")])

    def test_required_annotated_key_missing_reported(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "REGION"}
        report = validate_env(self.specs, candidate)
        self.assertEqual(report.of_kind("missing")[0].key, "REGION")

    def test_empty_secret_is_missing_not_type_error(self) -> None:
        report = validate_env(self.specs, {**VALID, "API_TOKEN": ""})
        self.assertEqual([i.kind for i in report.issues], ["missing"])

    def test_extra_undocumented_key_reported(self) -> None:
        report = validate_env(self.specs, {**VALID, "NEW_FLAG": "1"})
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("extra", "NEW_FLAG")])

    def test_extra_key_value_is_not_rendered(self) -> None:
        report = validate_env(self.specs, {**VALID, "UNDOCUMENTED_PASSWORD": "hunter2-leak"})
        self.assertFalse(report.ok)
        self.assertNotIn("hunter2-leak", render_report(report))

    def test_issues_are_sorted_deterministically(self) -> None:
        candidate = {"ZED": "1", "ALPHA": "2"}
        first = validate_env(self.specs, candidate)
        second = validate_env(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        keys = [i.key for i in first.issues]
        self.assertEqual(keys, sorted(keys))


class TestTypeErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_int_mismatch(self) -> None:
        for value in ("8080x", "1.5", "abc", " 1"):
            with self.subTest(value=value):
                report = validate_env(self.specs, {**VALID, "PORT": value})
                self.assertEqual([(i.kind, i.key) for i in report.issues], [("type", "PORT")])

    def test_bool_mismatch(self) -> None:
        report = validate_env(self.specs, {**VALID, "DEBUG": "maybe"})
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("type", "DEBUG")])

    def test_url_mismatch_without_scheme(self) -> None:
        report = validate_env(self.specs, {**VALID, "DATABASE_URL": "db.internal:5432"})
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("type", "DATABASE_URL")])

    def test_url_mismatch_without_host(self) -> None:
        report = validate_env(self.specs, {**VALID, "DATABASE_URL": "https://"})
        self.assertEqual(report.of_kind("type")[0].key, "DATABASE_URL")

    def test_type_error_message_withholds_value(self) -> None:
        report = validate_env(self.specs, {**VALID, "PORT": "not-a-number-xyz"})
        self.assertIn("value withheld", report.issues[0].message)
        self.assertNotIn("not-a-number-xyz", render_report(report))

    def test_multiple_type_errors_all_reported(self) -> None:
        report = validate_env(self.specs, {**VALID, "PORT": "x", "DEBUG": "y"})
        self.assertEqual([i.key for i in report.of_kind("type")], ["DEBUG", "PORT"])

    def test_untyped_key_accepts_any_value(self) -> None:
        self.assertTrue(validate_env(self.specs, {**VALID, "APP_NAME": "!!anything!!"}).ok)


class TestMasking(unittest.TestCase):
    RAW_SECRET = "s3cr3t-value-XYZ"
    RAW_OTHER = "another-s3cret"
    RAW_SENSITIVE = "hunter2-leak"

    def test_secret_annotated_value_never_rendered(self) -> None:
        specs = parse_env_example(EXAMPLE)
        candidate = {**VALID, "API_TOKEN": self.RAW_SECRET, "SERVICE_SECRET": self.RAW_OTHER, "PORT": "bad"}
        rendered = render_report(validate_env(specs, candidate))
        self.assertNotIn(self.RAW_SECRET, rendered)
        self.assertNotIn(self.RAW_OTHER, rendered)

    def test_sensitive_named_key_value_never_rendered(self) -> None:
        specs = parse_env_example("DB_PASSWORD=\nPORT=1 # type: int\n")
        candidate = {"DB_PASSWORD": self.RAW_SENSITIVE, "PORT": "nope", "EXTRA_TOKEN": self.RAW_SECRET}
        report = validate_env(specs, candidate)
        rendered = render_report(report)
        self.assertEqual({i.kind for i in report.issues}, {"type", "extra"})
        self.assertNotIn(self.RAW_SENSITIVE, rendered)
        self.assertNotIn(self.RAW_SECRET, rendered)

    def test_secret_value_masked_even_when_valid(self) -> None:
        specs = parse_env_example("API_TOKEN=\n")
        report = validate_env(specs, {"API_TOKEN": self.RAW_SECRET})
        self.assertTrue(report.ok)
        self.assertNotIn(self.RAW_SECRET, render_report(report))

    def test_documented_default_of_secret_never_rendered(self) -> None:
        specs = parse_env_example("API_TOKEN=leaked-default # type: secret\nPORT=1 # type: int\n")
        report = validate_env(specs, {"API_TOKEN": "ok-token", "PORT": "bad"})
        self.assertNotIn("leaked-default", render_report(report))

    def test_mask_value_hides_secret_and_sensitive(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", self.RAW_SECRET), MASK)
        self.assertEqual(mask_value("PLAIN", self.RAW_SECRET, secret=True), MASK)
        self.assertNotIn(self.RAW_SECRET, mask_value("CLIENT_SECRET", self.RAW_SECRET))

    def test_mask_value_passes_ordinary_values(self) -> None:
        self.assertEqual(mask_value("PORT", "8080"), "8080")
        self.assertEqual(mask_value("PORT", None), "")

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_TOKEN", "db_password", "CLIENT-SECRET", "ACCESS_KEY_ID", "PRIVATE_KEY", "apikey", "DB_PASSWD"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


class TestRender(unittest.TestCase):
    def test_ok_report_text(self) -> None:
        specs = parse_env_example("A=1\n")
        self.assertEqual(render_report(validate_env(specs, {"A": "1"})), "env contract: ok\n")

    def test_issue_lines_are_listed_in_order(self) -> None:
        specs = parse_env_example("A=\nB=1 # type: int\n")
        text = render_report(validate_env(specs, {"B": "x", "C": "y"}))
        self.assertEqual(
            text.splitlines(),
            [
                "env contract: 3 issue(s)",
                "  missing: A: required key is missing or empty",
                "  type: B: expected an integer (value withheld)",
                "  extra: C: key is not documented in the env example",
            ],
        )


if __name__ == "__main__":
    unittest.main()
