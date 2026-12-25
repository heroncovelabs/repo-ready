import unittest

from repo_ready.env_contract_checker_d25o6a_106 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    parse_env_example,
    render_report,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
BASE_URL="https://example.com" # type: url
export DB_PASSWORD="changeme" # type: secret
API_TOKEN=placeholder
LOG_HINT=verbose # optional
"""

GOOD = {
    "APP_NAME": "shop",
    "PORT": "9000",
    "DEBUG": "yes",
    "BASE_URL": "http://localhost:9000",
    "DB_PASSWORD": "hunter2-real",
    "API_TOKEN": "tok_live_abc123",
}


def kinds(report):
    return [(f.kind, f.variable) for f in report.findings]


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        ex = parse_env_example("# header\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(ex.entries), ["A"])

    def test_export_prefix_is_accepted(self):
        ex = parse_env_example("export HOST=localhost\n")
        self.assertEqual(ex.entries["HOST"].value, "localhost")

    def test_double_and_single_quoted_values(self):
        ex = parse_env_example("A=\"hello world\"\nB='x # not comment'\n")
        self.assertEqual(ex.entries["A"].value, "hello world")
        self.assertEqual(ex.entries["B"].value, "x # not comment")

    def test_hash_inside_unquoted_value_without_space_is_kept(self):
        ex = parse_env_example("COLOR=ab#fff\n")
        self.assertEqual(ex.entries["COLOR"].value, "ab#fff")

    def test_type_annotation_is_parsed(self):
        ex = parse_env_example(TEMPLATE)
        self.assertEqual(ex.entries["PORT"].type, "int")
        self.assertEqual(ex.entries["DEBUG"].type, "bool")
        self.assertEqual(ex.entries["BASE_URL"].type, "url")
        self.assertEqual(ex.entries["DB_PASSWORD"].type, "secret")
        self.assertEqual(ex.entries["APP_NAME"].type, "string")

    def test_optional_annotation_marks_key_not_required(self):
        ex = parse_env_example(TEMPLATE)
        self.assertFalse(ex.entries["LOG_HINT"].required)
        self.assertTrue(ex.entries["PORT"].required)

    def test_sensitive_names_are_flagged_secret_without_annotation(self):
        ex = parse_env_example("API_TOKEN=x\nPLAIN=y\n")
        self.assertTrue(ex.entries["API_TOKEN"].secret)
        self.assertFalse(ex.entries["PLAIN"].secret)

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaisesRegex(EnvExampleError, "line 1.*unknown type"):
            parse_env_example("A=1 # type: float\n")

    def test_malformed_line_is_rejected(self):
        with self.assertRaisesRegex(EnvExampleError, "line 2"):
            parse_env_example("A=1\nnot a pair\n")

    def test_invalid_name_is_rejected(self):
        with self.assertRaisesRegex(EnvExampleError, "invalid variable name"):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaisesRegex(EnvExampleError, "duplicate"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="oops\n')


class ValidConfigTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_optional_key_may_be_absent(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertNotIn("LOG_HINT", [f.variable for f in report.findings])

    def test_accepts_parsed_example(self):
        report = check_env_contract(parse_env_example(TEMPLATE), GOOD)
        self.assertTrue(report.ok)

    def test_bool_accepts_each_word(self):
        for word in ("true", "FALSE", "1", "0", "Yes", "no", "on", "OFF"):
            with self.subTest(word=word):
                report = check_env_contract("F=x # type: bool\n", {"F": word})
                self.assertTrue(report.ok)

    def test_int_accepts_signed_digits(self):
        for value in ("0", "-5", "+7", "42"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract("N=1 # type: int\n", {"N": value}).ok)


class MissingKeyTests(unittest.TestCase):
    def test_missing_required_key_is_error(self):
        candidate = dict(GOOD)
        del candidate["PORT"]
        report = check_env_contract(TEMPLATE, candidate)
        self.assertFalse(report.ok)
        self.assertIn(("missing", "PORT"), kinds(report))
        self.assertEqual(report.findings[0].severity, "error")

    def test_missing_optional_key_is_not_reported(self):
        report = check_env_contract("A=1\nB=2 # optional\n", {"A": "x"})
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_multiple_missing_keys_are_sorted(self):
        report = check_env_contract("ZED=1\nALPHA=2\n", {})
        self.assertEqual(kinds(report), [("missing", "ALPHA"), ("missing", "ZED")])

    def test_extra_undocumented_key_is_warning_and_keeps_ok(self):
        candidate = dict(GOOD, UNDOCUMENTED="1")
        report = check_env_contract(TEMPLATE, candidate)
        self.assertTrue(report.ok)
        self.assertEqual(kinds(report), [("extra", "UNDOCUMENTED")])
        self.assertEqual(report.findings[0].severity, "warning")

    def test_findings_are_ordered_by_kind(self):
        report = check_env_contract("A=1 # type: int\nB=2\n", {"A": "x", "C": "y"})
        self.assertEqual(kinds(report), [("missing", "B"), ("extra", "C"), ("type", "A")])


class TypeErrorTests(unittest.TestCase):
    def assertTypeError(self, declared, value):
        report = check_env_contract(f"K=1 # type: {declared}\n", {"K": value})
        self.assertFalse(report.ok, f"{declared} should reject {value!r}")
        self.assertEqual(kinds(report), [("type", "K")])

    def test_int_rejects_non_digits(self):
        self.assertTypeError("int", "12ab")
        self.assertTypeError("int", "1.5")
        self.assertTypeError("int", "")

    def test_bool_rejects_unknown_word(self):
        self.assertTypeError("bool", "maybe")
        self.assertTypeError("bool", "2")

    def test_url_rejects_missing_scheme_or_host(self):
        self.assertTypeError("url", "example.com")
        self.assertTypeError("url", "https://")
        self.assertTypeError("url", "http://bad host")

    def test_url_accepts_scheme_and_host(self):
        self.assertTrue(check_env_contract("U=x # type: url\n", {"U": "postgres://db:5432/app"}).ok)

    def test_empty_value_fails_typed_key(self):
        self.assertTypeError("url", "")

    def test_string_type_is_unchecked(self):
        self.assertTrue(check_env_contract("S=x\n", {"S": ""}).ok)

    def test_type_error_message_names_expected_type(self):
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("not a valid int", report.findings[0].message)

    def test_type_error_message_shows_non_sensitive_value(self):
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", report.findings[0].message)


class SecretMaskingTests(unittest.TestCase):
    SECRET = "hunter2-real-SECRET-value"

    def test_secret_annotated_key_passes_any_non_empty_value(self):
        report = check_env_contract("K=x # type: secret\n", {"K": self.SECRET})
        self.assertTrue(report.ok)

    def test_secret_annotated_type_error_is_masked(self):
        # Only an empty value fails the secret type; the message must show the mask, not the value.
        report = check_env_contract("K=x # type: secret\n", {"K": ""})
        self.assertEqual(report.findings[0].message, f"variable K is not a valid secret: {MASK}")
        report = check_env_contract("N=1 # type: int\nK=x # type: secret\n", {"N": "x", "K": ""})
        self.assertNotIn("''", render_report(report))

    def test_sensitive_named_type_error_is_masked(self):
        report = check_env_contract("DB_PASSWORD=x # type: url\n", {"DB_PASSWORD": "pw-" + self.SECRET})
        self.assertNotIn(self.SECRET, render_report(report))
        self.assertIn(MASK, report.findings[0].message)

    def test_api_key_and_token_names_are_sensitive(self):
        for name in ("API_KEY", "GITHUB_TOKEN", "clientSecret", "PRIVATE_KEY", "AUTHORIZATION"):
            with self.subTest(name=name):
                self.assertTrue(check_env_contract(f"{name}=x # type: int\n", {name: "zz" + self.SECRET}).findings)
                rendered = render_report(check_env_contract(f"{name}=x # type: int\n", {name: "zz" + self.SECRET}))
                self.assertNotIn(self.SECRET, rendered)

    def test_secret_masked_in_extra_findings_by_name_only(self):
        report = check_env_contract("A=1\n", {"A": "1", "MY_TOKEN": self.SECRET})
        self.assertEqual(kinds(report), [("extra", "MY_TOKEN")])
        self.assertNotIn(self.SECRET, render_report(report))

    def test_secret_template_value_never_echoed(self):
        report = check_env_contract("DB_PASSWORD=template-secret-xyz\nP=1 # type: int\n", {"P": "bad"})
        self.assertNotIn("template-secret-xyz", render_report(report))
        self.assertEqual(kinds(report), [("missing", "DB_PASSWORD"), ("type", "P")])

    def test_secret_type_rejects_empty_value_with_masked_output(self):
        report = check_env_contract("K=x # type: secret\n", {"K": ""})
        self.assertEqual(kinds(report), [("type", "K")])

    def test_plain_value_is_shown_for_non_sensitive_key(self):
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("abc", render_report(report))


class RenderTests(unittest.TestCase):
    def test_render_clean_report(self):
        self.assertEqual(render_report(check_env_contract("A=1\n", {"A": "2"})), "ok: 0 error(s), 0 warning(s)\n")

    def test_render_counts_errors_and_warnings(self):
        text = render_report(check_env_contract("A=1\n", {"B": "2"}))
        self.assertIn("[error] missing: required variable A is not set", text)
        self.assertIn("[warning] extra:", text)
        self.assertTrue(text.endswith("failed: 1 error(s), 1 warning(s)\n"))


if __name__ == "__main__":
    unittest.main()
