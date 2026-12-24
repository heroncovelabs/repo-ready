import unittest

from repo_ready.env_contract_checker_d24a6_124 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false"  # type: bool
API_URL='https://api.example.com/v1#frag'  # type: url
SESSION_SIGNING=  # type: secret
DB_PASSWORD=changeme
SENTRY_DSN=  # type: url, optional

GREETING="say \\"hi\\" # not a comment"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.com",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hello",
}


class ParseEnvExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "API_URL",
                "SESSION_SIGNING",
                "DB_PASSWORD",
                "SENTRY_DSN",
                "GREETING",
            ],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["API_URL"], "url")
        self.assertEqual(types["SESSION_SIGNING"], "secret")
        self.assertEqual(types["SENTRY_DSN"], "url")

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(
            self.specs["API_URL"].example, "https://api.example.com/v1#frag"
        )
        self.assertEqual(self.specs["GREETING"].example, 'say "hi" # not a comment')
        self.assertEqual(self.specs["SESSION_SIGNING"].example, "")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["SENTRY_DSN"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_spec_fields(self) -> None:
        self.assertEqual(
            self.specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo", 2)
        )

    def test_hash_in_unquoted_value_needs_leading_space_to_start_comment(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # trailing\n")
        self.assertEqual(specs["COLOR"].example, "")
        self.assertEqual(specs["TAG"].example, "a#b")

    def test_malformed_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_invalid_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_env_example("A=1\nA=2\n")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("A=1  # type: float\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A='x' junk\n")


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])
        self.assertEqual(format_report([]), "OK")

    def test_optional_key_may_be_present(self) -> None:
        candidate = dict(VALID, SENTRY_DSN="https://sentry.example.com/1")
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            [Diagnostic("missing", "PORT", "required key is not set")],
        )

    def test_extra_undocumented_key(self) -> None:
        candidate = dict(VALID, UNDOCUMENTED="x")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("extra", "UNDOCUMENTED")])

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", API_URL="not a url"
        )
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [str(d) for d in diagnostics],
            [
                "type_mismatch: API_URL: expected url, got 'not a url'",
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for number, flag in (("-3", "YES"), ("+0", "off"), ("42", "True")):
            self.assertEqual(check_env_contract(specs, {"N": number, "B": flag}), [])

    def test_empty_secret_is_type_mismatch(self) -> None:
        candidate = dict(VALID, SESSION_SIGNING="")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            diagnostics,
            [Diagnostic("type_mismatch", "SESSION_SIGNING", "expected secret, got '****'")],
        )

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID, PORT=8080))

    def test_output_is_sorted_and_deterministic(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2", PORT="x")
        del candidate["DEBUG"]
        first = check_env_contract(self.specs, candidate)
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            [(d.code, d.key) for d in first],
            [
                ("extra", "ALPHA"),
                ("missing", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("extra", "ZETA"),
            ],
        )


class MaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "aws_secret", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "KEYBOARD_LAYOUT", "APP_NAME"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_is_masked(self) -> None:
        # WORKERS is not a sensitive name; only the annotation triggers masking.
        specs = parse_env_example("WORKERS=  # type: secret\n")
        self.assertTrue(specs["WORKERS"].sensitive)
        self.assertEqual(check_env_contract(specs, {"WORKERS": "hunter2"}), [])
        self.assertEqual(
            format_report(check_env_contract(specs, {"WORKERS": ""})),
            "type_mismatch: WORKERS: expected secret, got '****'",
        )

    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD=  # type: int\nAPI_TOKEN=  # type: url\n")
        diagnostics = check_env_contract(
            specs, {"DB_PASSWORD": raw, "API_TOKEN": raw}
        )
        report = format_report(diagnostics)
        self.assertNotIn(raw, report)
        self.assertEqual(report.count(repr(MASK)), 2)
        self.assertEqual(
            report,
            "type_mismatch: API_TOKEN: expected url, got '****'\n"
            "type_mismatch: DB_PASSWORD: expected int, got '****'",
        )

    def test_extra_and_missing_never_include_values(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD=hunter2\n")
        diagnostics = check_env_contract(specs, {"STRIPE_SECRET": raw, "PLAIN": raw})
        report = format_report(diagnostics)
        self.assertNotIn(raw, report)
        self.assertIn("missing: DB_PASSWORD", report)
        self.assertIn("extra: STRIPE_SECRET", report)

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("WORKERS=  # type: int\n")
        report = format_report(check_env_contract(specs, {"WORKERS": "many"}))
        self.assertEqual(report, "type_mismatch: WORKERS: expected int, got 'many'")


if __name__ == "__main__":
    unittest.main()
