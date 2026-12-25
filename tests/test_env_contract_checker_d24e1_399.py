import unittest

from repo_ready.env_contract_checker_d24e1_399 import (
    MASK,
    EnvExampleParseError,
    EnvSpec,
    check_env_contract,
    parse_env_example,
    value_matches_type,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # app"   # the display name
PORT=8080  # type: int
DEBUG=false  # type: bool
API_URL='https://api.example.test'  # type: url
SIGNING_MATERIAL=  # type: secret
DB_PASSWORD=changeme
SENTRY_ENDPOINT=  # type: url, optional

# trailing comment
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.test/v1",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_MATERIAL", "DB_PASSWORD", "SENTRY_ENDPOINT"],
        )
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", "str", True, "demo # app", 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["API_URL"].example, "https://api.example.test")
        self.assertEqual(specs["SIGNING_MATERIAL"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].type, "str")
        self.assertTrue(specs["DB_PASSWORD"].sensitive)
        self.assertFalse(specs["SENTRY_ENDPOINT"].required)
        self.assertTrue(specs["PORT"].required)

    def test_double_quote_escapes_and_hash_without_space(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\n"\nCOLOR=#fff\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi"\n')
        self.assertEqual(specs["COLOR"].example, "#fff")

    def test_malformed_lines_raise_without_echoing_content(self) -> None:
        cases = {
            "not an entry hunter2": "line 1: expected KEY=value",
            'TOKEN="hunter2': "line 1: unterminated double-quoted value",
            "TOKEN='hunter2": "line 1: unterminated single-quoted value",
            'TOKEN="a" hunter2': "line 1: unexpected text after quoted value",
            "A=1  # type: float": "line 1: unknown type 'float' for A",
            "A=1\nA=2": "line 2: duplicate key A",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleParseError) as ctx:
                    parse_env_example(text)
                self.assertEqual(str(ctx.exception), message)
                self.assertNotIn("hunter2", str(ctx.exception))


class TypeValidationTests(unittest.TestCase):
    def test_value_matches_type(self) -> None:
        cases = [
            ("42", "int", True),
            ("-7", "int", True),
            ("4.2", "int", False),
            ("abc", "int", False),
            ("Yes", "bool", True),
            ("0", "bool", True),
            ("maybe", "bool", False),
            ("postgres://db.internal:5432/app", "url", True),
            ("example.test", "url", False),
            ("http://", "url", False),
            ("hunter2", "secret", True),
            ("", "secret", False),
            ("anything", "str", True),
        ]
        for value, value_type, expected in cases:
            with self.subTest(value=value, value_type=value_type):
                self.assertIs(value_matches_type(value, value_type), expected)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_key_may_be_empty_or_present(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "SENTRY_ENDPOINT": ""}).ok)
        self.assertTrue(
            check_env_contract(EXAMPLE, {**VALID, "SENTRY_ENDPOINT": "https://sentry.example.test"}).ok
        )
        report = check_env_contract(EXAMPLE, {**VALID, "SENTRY_ENDPOINT": "nope"})
        self.assertEqual([d.kind for d in report.diagnostics], ["type_mismatch"])

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "DEBUG")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [("missing", "DEBUG"), ("missing", "PORT")],
        )
        self.assertEqual(
            report.format(),
            "missing: DEBUG: required key is not set (expected bool)\n"
            "missing: PORT: required key is not set (expected int)",
        )

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "1", "ALPHA": "hunter2"})
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [("extra", "ALPHA"), ("extra", "ZED")],
        )
        self.assertNotIn("hunter2", report.format())
        self.assertIsNone(report.diagnostics[0].value)

    def test_type_mismatches(self) -> None:
        report = check_env_contract(
            EXAMPLE, {**VALID, "PORT": "eighty", "DEBUG": "sometimes", "API_URL": "localhost"}
        )
        self.assertEqual(
            [str(d) for d in report.diagnostics],
            [
                "type_mismatch: API_URL: expected url, got 'localhost'",
                "type_mismatch: DEBUG: expected bool, got 'sometimes'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_diagnostics_are_deterministically_ordered(self) -> None:
        candidate = {"EXTRA_B": "x", "PORT": "x", "EXTRA_A": "y", "APP_NAME": "demo"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [d.kind for d in first.diagnostics],
            ["missing"] * 4 + ["extra"] * 2 + ["type_mismatch"],
        )


class SecretMaskingTests(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        contract = "SIGNING_MATERIAL=  # type: secret\nRETRIES=3  # type: int\n"
        report = check_env_contract(contract, {"SIGNING_MATERIAL": "", "RETRIES": "3"})
        (diagnostic,) = report.diagnostics
        self.assertEqual(diagnostic.value, MASK)

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "sk_" + "live" + "_" + "Ab12" * 6
        contract = "STRIPE_API_KEY=  # type: int\nDB_PASSWORD=  # type: bool\nPORT=1  # type: int\n"
        report = check_env_contract(
            contract, {"STRIPE_API_KEY": raw, "DB_PASSWORD": "hunter2", "PORT": "eighty"}
        )
        output = report.format() + repr(report)
        self.assertNotIn(raw, output)
        self.assertNotIn("hunter2", output)
        self.assertIn("eighty", output)
        values = {d.key: d.value for d in report.diagnostics}
        self.assertEqual(values, {"STRIPE_API_KEY": MASK, "DB_PASSWORD": MASK, "PORT": "eighty"})

    def test_example_defaults_never_appear_in_diagnostics(self) -> None:
        contract = "AUTH_TOKEN=hunter2  # type: secret\nPORT=hunter3  # type: int\n"
        report = check_env_contract(contract, {})
        self.assertNotIn("hunter2", report.format() + repr(report))
        self.assertNotIn("hunter3", report.format() + repr(report))


if __name__ == "__main__":
    unittest.main()
