import unittest

from repo_ready.env_contract_checker_d27o9a_006 import (
    REDACTED,
    EnvContractError,
    check_env_contract,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080 # type: int
DEBUG="false" # type: bool
DATABASE_URL= # type: url
API_KEY= # type: secret
PAYMENT_TOKEN=
LOG_LEVEL='info'
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "API_KEY": "sk-live-abc123",
    "PAYMENT_TOKEN": "tok_987654",
    "LOG_LEVEL": "debug",
}


class TestParse(unittest.TestCase):
    def test_parses_names_defaults_and_types(self):
        v = parse_env_example(EXAMPLE)
        self.assertEqual(v["APP_NAME"].default, "demo")
        self.assertIsNone(v["APP_NAME"].type)
        self.assertEqual(v["PORT"].default, "8080")
        self.assertEqual(v["PORT"].type, "int")
        self.assertEqual(v["DEBUG"].default, "false")
        self.assertEqual(v["DEBUG"].type, "bool")
        self.assertEqual(v["DATABASE_URL"].type, "url")
        self.assertEqual(v["API_KEY"].type, "secret")
        self.assertEqual(v["LOG_LEVEL"].default, "info")
        self.assertEqual(v["PORT"].line, 3)

    def test_comments_and_blank_lines_are_ignored(self):
        v = parse_env_example("# only a comment\n\n   \n# FOO=bar\n")
        self.assertEqual(v, {})

    def test_quoted_value_keeps_hash_inside_quotes(self):
        v = parse_env_example('GREETING="hello # not a comment"\n')
        self.assertEqual(v["GREETING"].default, "hello # not a comment")
        self.assertIsNone(v["GREETING"].type)

    def test_inline_comment_after_unquoted_value_is_stripped(self):
        v = parse_env_example("HOST=localhost # the host\n")
        self.assertEqual(v["HOST"].default, "localhost")

    def test_type_annotation_is_case_insensitive(self):
        v = parse_env_example("N=1 # Type: INT\n")
        self.assertEqual(v["N"].type, "int")

    def test_required_depends_on_empty_default(self):
        v = parse_env_example("A=\nB=x\n")
        self.assertTrue(v["A"].required)
        self.assertFalse(v["B"].required)

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1 # type: float\n")

    def test_malformed_line_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("NOT A PAIR\n")

    def test_invalid_name_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops\n')


class TestValidConfig(unittest.TestCase):
    def test_good_config_is_ok(self):
        report = check_env_contract(EXAMPLE, GOOD)
        self.assertTrue(report.ok, format_report(report))
        self.assertEqual(format_report(report), "env contract: OK")

    def test_optional_blank_values_are_unset_and_skip_type_check(self):
        candidate = dict(GOOD, PORT="", DEBUG="")
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_optional_keys_may_be_omitted(self):
        candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "DEBUG", "LOG_LEVEL")}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self):
        candidate = {k: v for k, v in GOOD.items() if k != "PAYMENT_TOKEN"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual([f.name for f in report.by_kind("missing")], ["PAYMENT_TOKEN"])

    def test_blank_required_key_counts_as_missing(self):
        report = check_env_contract(EXAMPLE, dict(GOOD, DATABASE_URL="   "))
        self.assertEqual([f.name for f in report.by_kind("missing")], ["DATABASE_URL"])

    def test_missing_optional_key_is_not_reported(self):
        candidate = {k: v for k, v in GOOD.items() if k != "APP_NAME"}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_extra_undocumented_key_is_reported(self):
        report = check_env_contract(EXAMPLE, dict(GOOD, SECRET_EXTRA="x", ZETA="1"))
        self.assertEqual([f.name for f in report.by_kind("extra")], ["SECRET_EXTRA", "ZETA"])
        self.assertEqual(report.by_kind("missing"), [])

    def test_extra_sensitive_key_value_is_not_shown(self):
        report = check_env_contract(EXAMPLE, dict(GOOD, DB_PASSWORD="hunter2-raw"))
        self.assertEqual([f.kind for f in report.findings], ["extra"])
        self.assertNotIn("hunter2-raw", format_report(report))

    def test_report_is_deterministic(self):
        candidate = {"ZZ": "1", "AA": "2"}
        first = format_report(check_env_contract(EXAMPLE, candidate))
        second = format_report(check_env_contract(EXAMPLE, dict(reversed(list(candidate.items())))))
        self.assertEqual(first, second)


class TestTypeErrors(unittest.TestCase):
    def test_int_rejects_non_integer(self):
        report = check_env_contract(EXAMPLE, dict(GOOD, PORT="80x"))
        self.assertEqual([f.name for f in report.by_kind("type")], ["PORT"])
        self.assertIn("expected an integer", report.by_kind("type")[0].message)

    def test_int_accepts_signed_integers(self):
        self.assertTrue(check_env_contract(EXAMPLE, dict(GOOD, PORT="-1")).ok)
        self.assertTrue(check_env_contract(EXAMPLE, dict(GOOD, PORT="+7")).ok)

    def test_bool_rejects_unknown_word(self):
        report = check_env_contract(EXAMPLE, dict(GOOD, DEBUG="maybe"))
        self.assertEqual([f.name for f in report.by_kind("type")], ["DEBUG"])

    def test_bool_accepts_all_listed_words_case_insensitively(self):
        for word in ("TRUE", "False", "1", "0", "Yes", "no", "ON", "off"):
            self.assertTrue(check_env_contract(EXAMPLE, dict(GOOD, DEBUG=word)).ok, word)

    def test_url_requires_scheme_and_host(self):
        for bad in ("db.example.com", "https://", "not a url", "://nohost"):
            report = check_env_contract(EXAMPLE, dict(GOOD, DATABASE_URL=bad))
            self.assertEqual([f.name for f in report.by_kind("type")], ["DATABASE_URL"], bad)

    def test_type_error_message_shows_non_secret_value(self):
        report = check_env_contract(EXAMPLE, dict(GOOD, PORT="abc"))
        self.assertIn("'abc'", report.by_kind("type")[0].message)

    def test_multiple_type_errors_are_all_reported_in_order(self):
        report = check_env_contract(EXAMPLE, dict(GOOD, PORT="x", DEBUG="y"))
        self.assertEqual([f.name for f in report.by_kind("type")], ["DEBUG", "PORT"])

    def test_secret_annotation_accepts_any_non_blank_value(self):
        self.assertTrue(check_env_contract(EXAMPLE, dict(GOOD, API_KEY="anything at all")).ok)


class TestSecretMasking(unittest.TestCase):
    RAW = "s3cr3t-raw-value-XYZ"

    def test_secret_annotated_value_never_appears_in_output(self):
        example = "DB_PORT= # type: int\nAPI_KEY= # type: secret\n"
        report = check_env_contract(example, {"DB_PORT": "5432", "API_KEY": self.RAW})
        self.assertTrue(report.ok, format_report(report))
        report = check_env_contract(example, {"DB_PORT": "5432", "API_KEY": self.RAW, "EXTRA_KEY_NAME": self.RAW})
        self.assertNotIn(self.RAW, format_report(report))
        self.assertEqual([f.kind for f in report.findings], ["extra"])

    def test_sensitive_named_typed_value_is_masked(self):
        example = "AUTH_TOKEN= # type: int\n"
        report = check_env_contract(example, {"AUTH_TOKEN": self.RAW})
        self.assertFalse(report.ok)
        self.assertNotIn(self.RAW, format_report(report))
        self.assertNotIn(self.RAW, " ".join(f.message for f in report.findings))

    def test_sensitive_named_extra_value_is_not_in_output(self):
        report = check_env_contract("A=1\n", {"A": "1", "CLIENT_SECRET": self.RAW})
        self.assertNotIn(self.RAW, format_report(report))

    def test_secret_values_masked_in_every_finding_kind(self):
        example = "PWD_HASH=\nSESSION_KEY= # type: secret\nAUTH_TOKEN= # type: int\n"
        candidate = {"AUTH_TOKEN": self.RAW, "SESSION_KEY": self.RAW, "STRAY_PASSWORD": self.RAW}
        report = check_env_contract(example, candidate)
        kinds = {f.kind for f in report.findings}
        self.assertEqual(kinds, {"missing", "type", "extra"})
        self.assertNotIn(self.RAW, format_report(report))

    def test_mask_value_hides_sensitive_and_annotated(self):
        self.assertEqual(mask_value("DB_PASSWORD", self.RAW), REDACTED)
        self.assertEqual(mask_value("ANYTHING", self.RAW, secret=True), REDACTED)
        self.assertEqual(mask_value("PORT", "8080"), "8080")

    def test_sensitive_name_detection(self):
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "clientSecret", "PRIVATE_KEY", "SSH_KEY", "DB_PASS"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "APP_NAME", "MONKEY", "KEYBOARD_LAYOUT", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)


class TestFormat(unittest.TestCase):
    def test_format_lists_each_issue(self):
        report = check_env_contract(EXAMPLE, {"PORT": "x", "EXTRA": "1"})
        text = format_report(report)
        self.assertTrue(text.startswith("env contract: 5 issue(s)"), text)
        self.assertIn("[missing] DATABASE_URL", text)
        self.assertIn("[type] PORT", text)
        self.assertIn("[extra] EXTRA", text)


if __name__ == "__main__":
    unittest.main()
