import unittest

from repo_ready.env_contract_checker_d24e1_236 import (
    MASK,
    EnvExampleError,
    EnvVar,
    is_sensitive_name,
    parse_env_example,
    validate_env_contract,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://db.internal/app' # type: url
export API_TOKEN="" # type: secret
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal/app",
    "API_TOKEN": "abc123",
}


class TestParse(unittest.TestCase):
    def test_parses_names_values_lines_and_types(self) -> None:
        entries = parse_env_example(TEMPLATE)
        self.assertEqual(list(entries), ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN"])
        self.assertEqual(entries["APP_NAME"], EnvVar("APP_NAME", "demo", 2, "string"))
        self.assertEqual(entries["PORT"].kind, "int")
        self.assertEqual(entries["PORT"].value, "8080")
        self.assertEqual(entries["DEBUG"].value, "false")
        self.assertEqual(entries["DEBUG"].kind, "bool")
        self.assertEqual(entries["DATABASE_URL"].value, "postgres://db.internal/app")
        self.assertEqual(entries["DATABASE_URL"].kind, "url")
        self.assertEqual(entries["API_TOKEN"].kind, "secret")
        self.assertEqual(entries["API_TOKEN"].line, 6)

    def test_comments_and_blank_lines_skipped(self) -> None:
        entries = parse_env_example("\n# only a comment\n   \n# type: int\nA=1\n")
        self.assertEqual(list(entries), ["A"])
        self.assertEqual(entries["A"].line, 5)

    def test_hash_inside_unquoted_value_without_space_is_kept(self) -> None:
        entries = parse_env_example("COLOR=#ff0000\nURL=http://x/a#frag\n")
        self.assertEqual(entries["COLOR"].value, "")
        self.assertEqual(entries["URL"].value, "http://x/a#frag")

    def test_quoted_value_keeps_hash_and_spaces(self) -> None:
        entries = parse_env_example('GREETING="hi # there"  # type: secret\n')
        self.assertEqual(entries["GREETING"].value, "hi # there")
        self.assertEqual(entries["GREETING"].kind, "secret")

    def test_single_quotes_and_empty_value(self) -> None:
        entries = parse_env_example("A=''\nB=\nC=\"\"\n")
        self.assertEqual([entries[k].value for k in "ABC"], ["", "", ""])

    def test_export_prefix_and_spaces_around_equals(self) -> None:
        entries = parse_env_example("export KEY = value\n")
        self.assertEqual(entries["KEY"].value, "value")

    def test_first_definition_wins(self) -> None:
        entries = parse_env_example("A=1\nA=2 # type: int\n")
        self.assertEqual(entries["A"].value, "1")
        self.assertEqual(entries["A"].kind, "string")

    def test_unknown_annotation_is_ignored(self) -> None:
        entries = parse_env_example("A=1 # type: float\n")
        self.assertEqual(entries["A"].kind, "string")

    def test_malformed_line_raises_without_echoing_value(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nthis is not valid super-secret\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("super-secret", str(ctx.exception))

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1: unterminated"):
            parse_env_example('A="abc\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1: unexpected text"):
            parse_env_example('A="abc"def\n')

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(None)  # type: ignore[arg-type]

    def test_empty_template(self) -> None:
        self.assertEqual(parse_env_example(""), {})


class TestSensitiveNames(unittest.TestCase):
    def test_detects_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_key", "APIKEY", "GITHUB_TOKEN", "PRIVATE_KEY", "CLIENT_SECRET", "AUTH_HEADER"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_ordinary_names_not_sensitive(self) -> None:
        for name in ["PORT", "APP_NAME", "DATABASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


class TestValidConfigs(unittest.TestCase):
    def test_good_config_is_ok(self) -> None:
        result = validate_env_contract(TEMPLATE, GOOD)
        self.assertTrue(result.ok)
        self.assertEqual(result.missing, ())
        self.assertEqual(result.extra, ())
        self.assertEqual(result.type_errors, ())
        self.assertEqual(result.messages, ())

    def test_accepts_parsed_mapping(self) -> None:
        result = validate_env_contract(parse_env_example(TEMPLATE), GOOD)
        self.assertTrue(result.ok)

    def test_empty_template_and_empty_candidate_is_ok(self) -> None:
        self.assertTrue(validate_env_contract("", {}).ok)

    def test_empty_plain_string_value_is_ok(self) -> None:
        self.assertTrue(validate_env_contract("A=\n", {"A": ""}).ok)

    def test_int_accepts_signs(self) -> None:
        for value in ["0", "-5", "+7"]:
            with self.subTest(value=value):
                self.assertTrue(validate_env_contract("P=1 # type: int\n", {"P": value}).ok)

    def test_bool_accepts_common_spellings_case_insensitively(self) -> None:
        for value in ["true", "FALSE", "1", "0", "yes", "No", "on", "OFF"]:
            with self.subTest(value=value):
                self.assertTrue(validate_env_contract("B=1 # type: bool\n", {"B": value}).ok)

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertTrue(validate_env_contract("U=x # type: url\n", {"U": "https://a.b/c"}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_keys_reported_in_template_order(self) -> None:
        result = validate_env_contract(TEMPLATE, {"PORT": "1"})
        self.assertFalse(result.ok)
        self.assertEqual(result.missing, ("APP_NAME", "DEBUG", "DATABASE_URL", "API_TOKEN"))
        self.assertEqual(result.extra, ())
        self.assertIn("missing required variable APP_NAME", result.messages)

    def test_extra_keys_reported_sorted(self) -> None:
        candidate = dict(GOOD, ZED="1", ALPHA="2")
        result = validate_env_contract(TEMPLATE, candidate)
        self.assertFalse(result.ok)
        self.assertEqual(result.extra, ("ALPHA", "ZED"))
        self.assertEqual(result.missing, ())
        self.assertIn("extra undocumented variable ALPHA", result.messages)

    def test_missing_and_extra_together(self) -> None:
        result = validate_env_contract("A=1\n", {"B": "2"})
        self.assertEqual(result.missing, ("A",))
        self.assertEqual(result.extra, ("B",))

    def test_empty_candidate_reports_all_missing(self) -> None:
        result = validate_env_contract("A=1\nB=2\n", {})
        self.assertEqual(result.missing, ("A", "B"))


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        result = validate_env_contract(TEMPLATE, dict(GOOD, PORT="eighty"))
        self.assertFalse(result.ok)
        self.assertEqual(result.type_errors, ("PORT",))
        self.assertIn("PORT: expected int, got 'eighty'", result.messages)

    def test_int_rejects_floats_and_empty(self) -> None:
        for value in ["1.5", "", "1e3", " 4"]:
            with self.subTest(value=value):
                result = validate_env_contract("P=1 # type: int\n", {"P": value})
                self.assertEqual(result.type_errors, ("P",))

    def test_bool_mismatch(self) -> None:
        result = validate_env_contract(TEMPLATE, dict(GOOD, DEBUG="maybe"))
        self.assertEqual(result.type_errors, ("DEBUG",))
        self.assertIn("DEBUG: expected bool, got 'maybe'", result.messages)

    def test_url_mismatch(self) -> None:
        for value in ["not a url", "db.internal/app", "://nohost", "postgres:/path"]:
            with self.subTest(value=value):
                result = validate_env_contract("U=x # type: url\n", {"U": value})
                self.assertEqual(result.type_errors, ("U",))

    def test_empty_secret_is_type_error(self) -> None:
        result = validate_env_contract("S= # type: secret\n", {"S": ""})
        self.assertEqual(result.type_errors, ("S",))
        self.assertIn(f"S: expected secret, got {MASK}", result.messages)

    def test_unannotated_key_is_never_type_checked(self) -> None:
        self.assertTrue(validate_env_contract("A=1\n", {"A": "anything"}).ok)

    def test_multiple_errors_collected(self) -> None:
        result = validate_env_contract(TEMPLATE, {"PORT": "x", "DEBUG": "y", "DATABASE_URL": "z", "API_TOKEN": "", "APP_NAME": "a"})
        self.assertEqual(result.type_errors, ("PORT", "DEBUG", "DATABASE_URL", "API_TOKEN"))


class TestSecretMasking(unittest.TestCase):
    RAW = "hunter2-very-secret"

    def assertNoRaw(self, result, raw: str) -> None:
        self.assertNotIn(raw, "\n".join(result.messages))
        self.assertNotIn(raw, repr(result))

    def test_secret_annotated_value_masked_on_type_error(self) -> None:
        raw = "not-a-url-" + self.RAW
        template = "S=x # type: secret\nSESSION_TOKEN=1 # type: int\n"
        result = validate_env_contract(template, {"S": "", "SESSION_TOKEN": raw})
        self.assertEqual(result.type_errors, ("S", "SESSION_TOKEN"))
        self.assertNoRaw(result, raw)
        self.assertIn(f"SESSION_TOKEN: expected int, got {MASK}", result.messages)

    def test_sensitive_name_masked_even_without_annotation(self) -> None:
        template = "DB_PASSWORD=x\nPORT=1 # type: int\n"
        result = validate_env_contract(template, {"DB_PASSWORD": self.RAW, "PORT": "x"})
        self.assertEqual(result.type_errors, ("PORT",))
        self.assertEqual(result.messages, ("PORT: expected int, got 'x'",))
        self.assertNoRaw(result, self.RAW)

    def test_sensitive_name_value_masked_when_mistyped_as_string_key(self) -> None:
        result = validate_env_contract("DB_PASSWORD=x\n", {"DB_PASSWORD": self.RAW})
        self.assertTrue(result.ok)
        self.assertNoRaw(result, self.RAW)

    def test_sensitive_name_with_int_annotation_masked(self) -> None:
        raw = "12-secret-" + self.RAW
        result = validate_env_contract("API_KEY=1 # type: int\n", {"API_KEY": raw})
        self.assertEqual(result.type_errors, ("API_KEY",))
        self.assertIn(f"API_KEY: expected int, got {MASK}", result.messages)
        self.assertNoRaw(result, raw)

    def test_secret_value_not_echoed_in_extra_or_missing_diagnostics(self) -> None:
        result = validate_env_contract("A=1\n", {"SESSION_TOKEN": self.RAW})
        self.assertEqual(result.extra, ("SESSION_TOKEN",))
        self.assertNoRaw(result, self.RAW)

    def test_secret_template_default_never_echoed(self) -> None:
        template = "API_TOKEN=\"leaked-default\" # type: secret\nPORT=abc # type: int\n"
        result = validate_env_contract(template, {"API_TOKEN": "", "PORT": "x"})
        self.assertNoRaw(result, "leaked-default")
        self.assertNotIn("leaked-default", "\n".join(result.messages))

    def test_non_sensitive_value_still_shown(self) -> None:
        result = validate_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("PORT: expected int, got 'abc'", result.messages)

    def test_var_secret_property(self) -> None:
        self.assertTrue(EnvVar("X", "", 1, "secret").secret)
        self.assertTrue(EnvVar("DB_PASSWORD", "", 1, "string").secret)
        self.assertFalse(EnvVar("PORT", "", 1, "int").secret)


class TestErrors(unittest.TestCase):
    def test_bad_template_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            validate_env_contract(["A"], {})  # type: ignore[arg-type]

    def test_bad_candidate_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            validate_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_non_string_candidate_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            validate_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_non_string_candidate_key_raises(self) -> None:
        with self.assertRaises(TypeError):
            validate_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]

    def test_malformed_template_propagates(self) -> None:
        with self.assertRaises(EnvExampleError):
            validate_env_contract("oops\n", {})


if __name__ == "__main__":
    unittest.main()
