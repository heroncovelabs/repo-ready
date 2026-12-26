import unittest

from repo_ready.env_contract_checker_d26o7a_181 import (
    MASK,
    EnvContractError,
    check_env,
    format_report,
    is_sensitive_key,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # display name
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://localhost:5432/app" # type: url
API_TOKEN= # type: secret
export GREETING='hello world'
REGION=
"""


def _entries():
    return {e.key: e for e in parse_env_example(EXAMPLE)}


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        keys = [e.key for e in parse_env_example(EXAMPLE)]
        self.assertEqual(keys, ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "GREETING", "REGION"])

    def test_inline_comment_is_not_part_of_bare_value(self):
        self.assertEqual(_entries()["APP_NAME"].default, "demo")

    def test_double_quoted_value_keeps_hash_and_spaces(self):
        self.assertEqual(_entries()["DATABASE_URL"].default, "postgres://localhost:5432/app")

    def test_single_quoted_value_and_export_prefix(self):
        self.assertEqual(_entries()["GREETING"].default, "hello world")

    def test_type_annotations_are_parsed(self):
        e = _entries()
        self.assertEqual(e["PORT"].type, "int")
        self.assertEqual(e["DEBUG"].type, "bool")
        self.assertEqual(e["DATABASE_URL"].type, "url")
        self.assertEqual(e["API_TOKEN"].type, "secret")
        self.assertEqual(e["APP_NAME"].type, "str")

    def test_empty_value_is_required_and_default_is_optional(self):
        e = _entries()
        self.assertTrue(e["REGION"].required)
        self.assertTrue(e["API_TOKEN"].required)
        self.assertFalse(e["PORT"].required)

    def test_line_numbers_recorded(self):
        self.assertEqual(_entries()["PORT"].line, 3)

    def test_hash_inside_bare_value_without_space_is_kept(self):
        self.assertEqual(parse_env_example("URL=http://x/#frag\n")[0].default, "http://x/#frag")

    def test_hash_right_after_equals_starts_comment(self):
        self.assertEqual(parse_env_example("COLOR=#ff0000\n")[0].default, "")

    def test_unknown_type_annotation_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1 # type: float\n")

    def test_duplicate_key_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_line_rejected_without_echoing_content(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("just some secret-looking text\n")
        self.assertNotIn("secret-looking", str(ctx.exception))

    def test_unterminated_quote_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops\n')

    def test_invalid_variable_name_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("1BAD=x\n")


class ValidConfigTests(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_fully_valid_config_passes(self):
        candidate = {
            "APP_NAME": "svc",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "https://db.example.com/x",
            "API_TOKEN": "s3cr3t-value",
            "GREETING": "hi",
            "REGION": "eu-west-1",
        }
        report = check_env(self.contract, candidate)
        self.assertTrue(report.ok)
        self.assertEqual(format_report(report), "env contract: OK")

    def test_optional_keys_may_be_omitted(self):
        candidate = {"API_TOKEN": "x1", "REGION": "eu"}
        self.assertTrue(check_env(self.contract, candidate).ok)

    def test_empty_optional_value_skips_type_check(self):
        candidate = {"API_TOKEN": "x1", "REGION": "eu", "PORT": ""}
        self.assertTrue(check_env(self.contract, candidate).ok)

    def test_int_accepts_signed_digits(self):
        for value in ("0", "-5", "+7", "12345"):
            with self.subTest(value=value):
                self.assertTrue(check_env(self.contract, {"API_TOKEN": "t", "REGION": "r", "PORT": value}).ok)

    def test_bool_accepts_all_documented_spellings(self):
        for value in ("true", "FALSE", "1", "0", "Yes", "no", "on", "OFF"):
            with self.subTest(value=value):
                self.assertTrue(check_env(self.contract, {"API_TOKEN": "t", "REGION": "r", "DEBUG": value}).ok)


class MissingExtraTests(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_missing_required_key_reported(self):
        report = check_env(self.contract, {"API_TOKEN": "t"})
        self.assertEqual(report.missing, ("REGION",))
        self.assertFalse(report.ok)

    def test_missing_required_secret_reported(self):
        report = check_env(self.contract, {"REGION": "eu"})
        self.assertIn("API_TOKEN", report.missing)

    def test_empty_required_value_counts_as_missing(self):
        report = check_env(self.contract, {"API_TOKEN": "t", "REGION": ""})
        self.assertEqual(report.missing, ("REGION",))

    def test_extra_undocumented_key_reported(self):
        report = check_env(self.contract, {"API_TOKEN": "t", "REGION": "eu", "NEW_FLAG": "1"})
        self.assertEqual(report.extra, ("NEW_FLAG",))
        self.assertFalse(report.ok)

    def test_extra_key_is_listed_by_name_in_output(self):
        report = check_env(self.contract, {"API_TOKEN": "t", "REGION": "eu", "NEW_FLAG": "1"})
        self.assertIn("extra undocumented: NEW_FLAG", format_report(report))

    def test_missing_and_extra_reported_together_in_sorted_order(self):
        report = check_env(self.contract, {"ZZZ": "1", "AAA": "2"})
        self.assertEqual(report.extra, ("AAA", "ZZZ"))
        self.assertEqual(report.missing, ("API_TOKEN", "REGION"))


class TypeErrorTests(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)
        self.base = {"API_TOKEN": "t", "REGION": "eu"}

    def _issue_keys(self, **overrides):
        report = check_env(self.contract, {**self.base, **overrides})
        return {issue.key: issue for issue in report.type_errors}

    def test_int_mismatch_reported(self):
        issues = self._issue_keys(PORT="80a")
        self.assertEqual(issues["PORT"].expected, "int")

    def test_bool_mismatch_reported(self):
        issues = self._issue_keys(DEBUG="maybe")
        self.assertEqual(issues["DEBUG"].expected, "bool")

    def test_url_without_scheme_reported(self):
        issues = self._issue_keys(DATABASE_URL="localhost:5432")
        self.assertEqual(issues["DATABASE_URL"].expected, "url")

    def test_url_without_host_reported(self):
        issues = self._issue_keys(DATABASE_URL="https://")
        self.assertIn("DATABASE_URL", issues)

    def test_whitespace_only_secret_reported(self):
        issues = self._issue_keys(API_TOKEN="   ")
        self.assertEqual(issues["API_TOKEN"].expected, "secret")

    def test_untyped_key_accepts_anything(self):
        self.assertTrue(check_env(self.contract, {**self.base, "APP_NAME": "!!! anything"}).ok)

    def test_type_error_line_in_report(self):
        report = check_env(self.contract, {**self.base, "PORT": "abc"})
        self.assertIn("type error: PORT expected int", format_report(report))

    def test_type_errors_are_sorted_by_key(self):
        report = check_env(self.contract, {**self.base, "PORT": "x", "DEBUG": "y"})
        self.assertEqual([i.key for i in report.type_errors], ["DEBUG", "PORT"])


class SecretMaskingTests(unittest.TestCase):
    def test_secret_annotated_key_is_sensitive(self):
        self.assertTrue(_entries()["API_TOKEN"].secret)

    def test_sensitive_named_keys_detected(self):
        for key in ("DB_PASSWORD", "stripe_api_key", "CLIENT_SECRET", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "PRIVATE_KEY"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_key(key))

    def test_ordinary_names_not_sensitive(self):
        for key in ("PORT", "APP_NAME", "REGION", "DEBUG"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_key(key))

    def test_mask_value_hides_secret_and_passes_plain(self):
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PLAIN", "abc", "secret"), MASK)
        self.assertEqual(mask_value("PORT", "8080", "int"), "8080")

    def test_secret_value_never_in_report_text_on_type_error(self):
        contract = parse_env_example("DB_PASSWORD= # type: int\nAPI_TOKEN= # type: secret\n")
        candidate = {"DB_PASSWORD": "hunter2-raw", "API_TOKEN": "   "}
        text = format_report(check_env(contract, candidate))
        self.assertNotIn("hunter2-raw", text)
        self.assertIn(MASK, text)

    def test_secret_value_masked_in_type_issue_preview(self):
        contract = parse_env_example("DB_PASSWORD= # type: int\n")
        report = check_env(contract, {"DB_PASSWORD": "hunter2-raw"})
        self.assertEqual(report.type_errors[0].shown, MASK)
        self.assertEqual(report.masked_keys, ("DB_PASSWORD",))

    def test_secret_value_never_in_report_for_valid_config(self):
        contract = parse_env_example("API_TOKEN= # type: secret\n")
        report = check_env(contract, {"API_TOKEN": "supersecretvalue"})
        self.assertTrue(report.ok)
        self.assertNotIn("supersecretvalue", format_report(report))
        self.assertEqual(report.masked_keys, ("API_TOKEN",))

    def test_secret_default_never_in_report(self):
        contract = parse_env_example("API_KEY=default-key-material\nPORT=8080 # type: int\n")
        report = check_env(contract, {"PORT": "bad", "API_KEY": "default-key-material"})
        self.assertEqual(report.masked_keys, ("API_KEY",))
        self.assertNotIn("default-key-material", format_report(report))

    def test_extra_secret_key_only_reported_by_name(self):
        contract = parse_env_example("PORT=8080\n")
        report = check_env(contract, {"PORT": "8080", "LEAKED_TOKEN": "raw-extra-value"})
        text = format_report(report)
        self.assertIn("LEAKED_TOKEN", text)
        self.assertNotIn("raw-extra-value", text)

    def test_ordinary_type_error_shows_plain_value(self):
        contract = parse_env_example("PORT=8080 # type: int\n")
        report = check_env(contract, {"PORT": "abc"})
        self.assertEqual(report.type_errors[0].shown, "abc")


if __name__ == "__main__":
    unittest.main()
