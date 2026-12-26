"""Unit tests for repo_ready.env_contract_checker_d25o6b_081."""
import unittest

from repo_ready.env_contract_checker_d25o6b_081 import (
    MASK,
    check_env_contract,
    format_result,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
export PORT=8080 # type: int
DEBUG="true" # type: bool
DATABASE_URL='https://db.example.com/app' # type: url
API_TOKEN=changeme # type: secret
SECRET_KEY="abc\\"def"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "off",
    "DATABASE_URL": "postgres://user@host/db",
    "API_TOKEN": "s3cr3t-value-XYZ",
    "SECRET_KEY": "hunter2-very-secret",
}


class TestParse(unittest.TestCase):
    def test_comments_quotes_export_and_types(self) -> None:
        entries = parse_env_example(TEMPLATE)
        self.assertEqual(list(entries), ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "SECRET_KEY"])
        self.assertEqual(entries["APP_NAME"].value, "demo")
        self.assertEqual(entries["APP_NAME"].type, "string")
        self.assertEqual(entries["PORT"].value, "8080")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].value, "true")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].value, "https://db.example.com/app")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertEqual(entries["SECRET_KEY"].value, 'abc"def')
        self.assertEqual(entries["SECRET_KEY"].line, 7)

    def test_type_annotation_is_case_insensitive(self) -> None:
        entries = parse_env_example("N=1 # TYPE: INT\n")
        self.assertEqual(entries["N"].type, "int")

    def test_empty_value_and_blank_lines(self) -> None:
        entries = parse_env_example("\n\nEMPTY=\n")
        self.assertEqual(entries["EMPTY"].value, "")
        self.assertEqual(entries["EMPTY"].line, 3)

    def test_hash_inside_unquoted_value_kept(self) -> None:
        entries = parse_env_example("COLOR=#fff\n")
        self.assertEqual(entries["COLOR"].value, "")

    def test_quoted_value_hash_is_literal(self) -> None:
        entries = parse_env_example('PW="a # b"\n')
        self.assertEqual(entries["PW"].value, "a # b")

    def test_first_definition_wins(self) -> None:
        entries = parse_env_example("A=1\nA=2\n")
        self.assertEqual(entries["A"].value, "1")

    def test_malformed_line_error_hides_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("OK=1\nthis is secret-ish\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("secret-ish", str(ctx.exception))

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "after quoted"):
            parse_env_example('A="x" y\n')


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        result = check_env_contract(TEMPLATE, VALID)
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, [])
        self.assertEqual(format_result(result), "OK")

    def test_bool_accepts_all_spellings(self) -> None:
        for value in ("true", "FALSE", "1", "0", "Yes", "no", "on", "OFF"):
            with self.subTest(value=value):
                result = check_env_contract("DEBUG=x # type: bool\n", {"DEBUG": value})
                self.assertTrue(result.ok)

    def test_int_accepts_signed(self) -> None:
        for value in ("0", "-5", "+7", "42"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract("N=1 # type: int\n", {"N": value}).ok)

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertTrue(check_env_contract("U=x # type: url\n", {"U": "http://a.b"}).ok)

    def test_string_and_secret_accept_any_string(self) -> None:
        result = check_env_contract("S=x\nT=y # type: secret\n", {"S": "", "T": "anything"})
        self.assertTrue(result.ok)

    def test_empty_template_and_empty_candidate(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_keys(self) -> None:
        result = check_env_contract(TEMPLATE, {"APP_NAME": "demo"})
        missing = [f.variable for f in result.of_kind("missing")]
        self.assertEqual(missing, ["API_TOKEN", "DATABASE_URL", "DEBUG", "PORT", "SECRET_KEY"])
        self.assertFalse(result.ok)
        self.assertIn("[missing] PORT: required variable is not set", format_result(result))

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ROGUE="1")
        result = check_env_contract(TEMPLATE, candidate)
        self.assertEqual([f.variable for f in result.of_kind("extra")], ["ROGUE"])
        self.assertEqual(result.of_kind("missing"), [])
        self.assertEqual(result.of_kind("type"), [])

    def test_findings_sorted_by_kind_then_name(self) -> None:
        result = check_env_contract("B=1\nA=1\n", {"Z": "1", "Y": "1"})
        self.assertEqual([(f.kind, f.variable) for f in result.findings],
                         [("missing", "A"), ("missing", "B"), ("extra", "Y"), ("extra", "Z")])

    def test_empty_candidate_reports_everything_missing(self) -> None:
        result = check_env_contract("A=1\n", {})
        self.assertEqual(len(result.findings), 1)
        self.assertEqual(result.findings[0].kind, "missing")

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        result = check_env_contract("PORT=1 # type: int\n", {"PORT": "eighty"})
        self.assertEqual([f.kind for f in result.findings], ["type"])
        self.assertIn("expected an integer", result.findings[0].message)
        self.assertIn("'eighty'", result.findings[0].message)

    def test_int_rejects_float_and_empty(self) -> None:
        for value in ("1.5", "", " 3", "1e3"):
            with self.subTest(value=value):
                result = check_env_contract("N=1 # type: int\n", {"N": value})
                self.assertEqual(len(result.of_kind("type")), 1)

    def test_bool_mismatch(self) -> None:
        result = check_env_contract("D=1 # type: bool\n", {"D": "maybe"})
        self.assertIn("expected a boolean", result.findings[0].message)

    def test_url_mismatch(self) -> None:
        for value in ("not a url", "localhost:8080", "http://bad host", ""):
            with self.subTest(value=value):
                result = check_env_contract("U=x # type: url\n", {"U": value})
                self.assertEqual(len(result.of_kind("type")), 1)

    def test_findings_follow_kind_order(self) -> None:
        template = "N=1 # type: int\nM=1\n"
        result = check_env_contract(template, {"N": "x", "Q": "1"})
        self.assertEqual([f.kind for f in result.findings], ["missing", "extra", "type"])


class TestSecretMasking(unittest.TestCase):
    def test_is_sensitive_name(self) -> None:
        for name in ("API_TOKEN", "db_password", "SECRET_KEY", "PRIVATE_KEY", "AWS_SECRET", "AUTH", "KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY", "APP_NAME", "KEYBOARD", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PLAIN", "abc", "secret"), MASK)
        self.assertEqual(mask_value("PLAIN", "abc", "int"), "abc")
        self.assertEqual(mask_value("PLAIN", "abc"), "abc")

    def test_secret_type_mismatch_never_echoes_value(self) -> None:
        # A sensitive name with an int annotation must not echo the raw value.
        result = check_env_contract("API_KEY=1 # type: int\n", {"API_KEY": "raw-secret-value"})
        text = format_result(result)
        self.assertNotIn("raw-secret-value", text)
        self.assertIn(MASK, text)

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        candidate = {
            "APP_NAME": "demo",
            "PORT": "not-a-number-XYZ",
            "DEBUG": "maybe",
            "DATABASE_URL": "nope",
            "API_TOKEN": "tok-LEAK-1",
            "SECRET_KEY": "key-LEAK-2",
            "ROGUE_PASSWORD": "pw-LEAK-3",
        }
        template = TEMPLATE.replace("API_TOKEN=changeme", "API_TOKEN=tpl-LEAK-4")
        result = check_env_contract(template, candidate)
        text = format_result(result)
        for leaked in ("tok-LEAK-1", "key-LEAK-2", "pw-LEAK-3", "tpl-LEAK-4", "changeme"):
            self.assertNotIn(leaked, text)
        self.assertIn("ROGUE_PASSWORD", text)

    def test_sensitive_name_type_error_masked(self) -> None:
        result = check_env_contract("DB_PASSWORD=x # type: url\n", {"DB_PASSWORD": "plain-pw"})
        self.assertEqual(len(result.of_kind("type")), 1)
        self.assertNotIn("plain-pw", format_result(result))

    def test_secret_value_in_template_not_in_findings(self) -> None:
        result = check_env_contract("API_TOKEN=tplval # type: secret\n", {})
        self.assertNotIn("tplval", format_result(result))


if __name__ == "__main__":
    unittest.main()
