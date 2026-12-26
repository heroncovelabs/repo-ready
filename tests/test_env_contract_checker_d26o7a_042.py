import unittest

from repo_ready.env_contract_checker_d26o7a_042 import (
    MASK,
    ContractResult,
    EnvVar,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

TEMPLATE = """\
# application settings
APP_NAME=demo
PORT=8000 # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://db.local/app' # type: url
export API_SECRET="" # type: secret
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://example.com/db",
    "API_SECRET": "s3cr3t-value",
}


class ParseTests(unittest.TestCase):
    def test_parses_names_values_types_and_lines(self):
        entries = parse_env_example(TEMPLATE)
        self.assertEqual([e.name for e in entries], [
            "APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_SECRET",
        ])
        self.assertEqual(entries[0], EnvVar("APP_NAME", "demo", None, 2))
        self.assertEqual(entries[1].type, "int")
        self.assertEqual(entries[1].default, "8000")
        self.assertEqual(entries[2].default, "false")
        self.assertEqual(entries[2].type, "bool")
        self.assertEqual(entries[3].default, "postgres://db.local/app")
        self.assertEqual(entries[3].type, "url")
        self.assertEqual(entries[4].type, "secret")
        self.assertEqual(entries[4].line, 6)

    def test_blank_and_comment_lines_are_skipped(self):
        self.assertEqual(parse_env_example("\n# only a comment\n\n"), ())

    def test_inline_comment_without_annotation_is_ignored(self):
        (entry,) = parse_env_example("HOST=localhost  # the host\n")
        self.assertEqual(entry.default, "localhost")
        self.assertIsNone(entry.type)

    def test_hash_inside_unquoted_value_is_kept(self):
        (entry,) = parse_env_example("COLOR=#fff\n")
        self.assertEqual(entry.default, "#fff")

    def test_hash_inside_quoted_value_is_kept(self):
        (entry,) = parse_env_example('TAG="a # b" # type: int\n')
        self.assertEqual(entry.default, "a # b")
        self.assertEqual(entry.type, "int")

    def test_empty_value_is_allowed(self):
        (entry,) = parse_env_example("EMPTY=\n")
        self.assertEqual(entry.default, "")

    def test_malformed_line_raises_without_echoing_value(self):
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("GOOD=1\nnot a pair sk-LEAKED\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("LEAKED", str(ctx.exception))

    def test_unterminated_quote_raises(self):
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('KEY="abc\n')

    def test_text_after_closing_quote_raises(self):
        with self.assertRaisesRegex(ValueError, "after quoted value"):
            parse_env_example('KEY="abc" trailing\n')

    def test_duplicate_key_raises(self):
        with self.assertRaisesRegex(ValueError, "duplicate variable A"):
            parse_env_example("A=1\nA=2\n")

    def test_invalid_name_raises(self):
        with self.assertRaises(ValueError):
            parse_env_example("1BAD=x\n")


class ValidConfigTests(unittest.TestCase):
    def test_valid_config_is_ok(self):
        result = check_env_contract(TEMPLATE, GOOD)
        self.assertIsInstance(result, ContractResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.missing, ())
        self.assertEqual(result.extra, ())
        self.assertEqual(result.type_errors, ())
        self.assertEqual(result.format_report(), "env contract: ok")

    def test_extra_optional_values_are_checked_only_when_present(self):
        candidate = dict(GOOD, PORT="0")
        self.assertTrue(check_env_contract(TEMPLATE, candidate).ok)

    def test_empty_template_accepts_empty_mapping(self):
        self.assertTrue(check_env_contract("", {}).ok)


class MissingExtraTests(unittest.TestCase):
    def test_missing_required_keys_are_reported_in_file_order(self):
        candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "APP_NAME")}
        result = check_env_contract(TEMPLATE, candidate)
        self.assertFalse(result.ok)
        self.assertEqual(result.missing, ("APP_NAME", "PORT"))
        self.assertIn("missing: APP_NAME", result.format_report())

    def test_none_value_counts_as_missing(self):
        result = check_env_contract(TEMPLATE, dict(GOOD, PORT=None))
        self.assertEqual(result.missing, ("PORT",))

    def test_extra_undocumented_keys_are_sorted(self):
        candidate = dict(GOOD, ZED="1", ALPHA="2")
        result = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(result.extra, ("ALPHA", "ZED"))
        self.assertFalse(result.ok)
        self.assertIn("extra: ZED", result.format_report())

    def test_empty_candidate_reports_all_missing(self):
        result = check_env_contract(TEMPLATE, {})
        self.assertEqual(len(result.missing), 5)


class TypeErrorTests(unittest.TestCase):
    def assertTypeError(self, template, name, value, expected):
        result = check_env_contract(template, {name: value})
        self.assertEqual(len(result.type_errors), 1, result.type_errors)
        err = result.type_errors[0]
        self.assertEqual(err.name, name)
        self.assertEqual(err.expected, expected)
        return err

    def test_int_accepts_signed_digits_only(self):
        self.assertTrue(check_env_contract("N=1 # type: int\n", {"N": "-42"}).ok)
        self.assertTrue(check_env_contract("N=1 # type: int\n", {"N": "+7"}).ok)
        err = self.assertTypeError("N=1 # type: int\n", "N", "12abc", "int")
        self.assertEqual(err.shown, "12abc")

    def test_int_rejects_float_and_empty(self):
        self.assertTypeError("N=1 # type: int\n", "N", "1.5", "int")
        self.assertTypeError("N=1 # type: int\n", "N", "", "int")

    def test_bool_accepts_common_spellings_case_insensitively(self):
        for value in ("true", "FALSE", "1", "0", "Yes", "no", "on", "OFF"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract("B=x # type: bool\n", {"B": value}).ok)

    def test_bool_rejects_other_values(self):
        self.assertTypeError("B=x # type: bool\n", "B", "maybe", "bool")

    def test_url_requires_scheme_and_host(self):
        self.assertTrue(check_env_contract("U=x # type: url\n", {"U": "redis://cache:6379/0"}).ok)
        self.assertTypeError("U=x # type: url\n", "U", "example.com", "url")
        self.assertTypeError("U=x # type: url\n", "U", "http://", "url")
        self.assertTypeError("U=x # type: url\n", "U", " https://a.b ", "url")

    def test_secret_must_be_non_empty(self):
        self.assertTypeError("S=x # type: secret\n", "S", "", "secret")
        self.assertTrue(check_env_contract("S=x # type: secret\n", {"S": "abc"}).ok)

    def test_unannotated_values_are_not_type_checked(self):
        self.assertTrue(check_env_contract("PLAIN=x\n", {"PLAIN": "anything"}).ok)

    def test_non_string_candidate_value_raises(self):
        with self.assertRaises(TypeError):
            check_env_contract("N=1 # type: int\n", {"N": 3})

    def test_non_mapping_candidate_raises(self):
        with self.assertRaises(TypeError):
            check_env_contract("N=1\n", ["N"])  # type: ignore[arg-type]

    def test_multiple_errors_are_all_reported(self):
        result = check_env_contract(TEMPLATE, dict(GOOD, PORT="x", DEBUG="nah"))
        self.assertEqual([e.name for e in result.type_errors], ["PORT", "DEBUG"])


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_name_detection(self):
        for name in ("API_KEY", "APIKEY", "DB_PASSWORD", "AUTH_TOKEN", "SECRET_KEY",
                     "client_secret", "PRIVATE_KEY", "CREDENTIALS", "PWD"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD", "AUTHOR", "TOKENIZER_MODE", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked_in_type_error(self):
        template = "API_HOST=x # type: url\nCLIENT_SECRET=x # type: int\n"
        result = check_env_contract(template, {"API_HOST": "ok://h", "CLIENT_SECRET": "raw-pass-123"})
        self.assertEqual(len(result.type_errors), 1)
        err = result.type_errors[0]
        self.assertEqual(err.shown, MASK)
        self.assertNotIn("raw-pass-123", err.message)
        self.assertNotIn("raw-pass-123", result.format_report())

    def test_sensitive_name_value_is_masked(self):
        template = "DB_PASSWORD=x # type: int\n"
        result = check_env_contract(template, {"DB_PASSWORD": "hunter2"})
        self.assertEqual(result.type_errors[0].message, f"DB_PASSWORD: expected int, got {MASK}")
        self.assertNotIn("hunter2", result.format_report())

    def test_secret_annotation_masks_non_sensitive_name(self):
        template = "PAYLOAD=x # type: secret\nNUM=1 # type: int\n"
        result = check_env_contract(template, {"PAYLOAD": "", "NUM": "zz-visible"})
        messages = [e.message for e in result.type_errors]
        self.assertEqual(messages[0], f"PAYLOAD: expected secret, got {MASK}")
        self.assertEqual(messages[1], "NUM: expected int, got zz-visible")

    def test_raw_secret_never_appears_in_report_or_messages(self):
        template = "API_KEY=x # type: int\nTOKEN=y # type: url\n"
        candidate = {"API_KEY": "RAW-ONE", "TOKEN": "RAW-TWO", "EXTRA_SECRET_VALUE": "x"}
        result = check_env_contract(template, candidate)
        report = result.format_report()
        for raw in ("RAW-ONE", "RAW-TWO"):
            self.assertNotIn(raw, report)
            for err in result.type_errors:
                self.assertNotIn(raw, err.message)
                self.assertNotIn(raw, err.shown)


if __name__ == "__main__":
    unittest.main()
