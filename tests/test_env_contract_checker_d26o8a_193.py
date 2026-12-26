import unittest

from repo_ready.env_contract_checker_d26o8a_193 import (
    MASK,
    EnvDiagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL='https://api.example.com/v1' # type: url
SIGNING_MATERIAL=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info  # optional

"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_URL": "http://localhost:8000",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_MATERIAL", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["API_URL"].default, "https://api.example.com/v1")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["SIGNING_MATERIAL"].default, "")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "API_URL": "url",
                "SIGNING_MATERIAL": "secret",
                "DB_PASSWORD": "str",
                "LOG_LEVEL": "str",
            },
        )

    def test_required_and_optional(self) -> None:
        self.assertTrue(self.specs["PORT"].required)
        self.assertFalse(self.specs["LOG_LEVEL"].required)

    def test_spec_details(self) -> None:
        self.assertEqual(
            self.specs["PORT"], EnvVarSpec(name="PORT", type="int", required=True, default="8080", line=3)
        )

    def test_hash_inside_values(self) -> None:
        specs = parse_env_example('A="x # y"  # type: str\nB=abc#def\nC="say \\"hi\\""\n')
        self.assertEqual(specs["A"].default, "x # y")
        self.assertEqual(specs["B"].default, "abc#def")
        self.assertEqual(specs["C"].default, 'say "hi"')

    def test_single_quotes_are_literal(self) -> None:
        self.assertEqual(parse_env_example("A='a\\nb'")["A"].default, "a\\nb")

    def test_errors(self) -> None:
        cases = {
            "not a pair": "line 1: expected KEY=value",
            "1BAD=x": "line 1: invalid key",
            "A=1\nA=2": "line 2: duplicate key",
            'A="open': "line 1: unterminated",
            'A="x" junk': "line 1: unexpected text",
            "A=1 # type: float": "line 1: unsupported type",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_diagnostics([]), "env contract OK")

    def test_optional_key_may_be_set(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "DEBUG")}
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                EnvDiagnostic("missing", "DEBUG", "DEBUG: required (bool) but not set"),
                EnvDiagnostic("missing", "PORT", "PORT: required (int) but not set"),
            ],
        )

    def test_extra_keys(self) -> None:
        env = dict(VALID_ENV, ZED="1", EXTRA="2")
        self.assertEqual(
            [(d.kind, d.key) for d in check_env_contract(self.specs, env)],
            [("extra", "EXTRA"), ("extra", "ZED")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", API_URL="not a url", SIGNING_MATERIAL="")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                EnvDiagnostic("type_mismatch", "API_URL", "API_URL: expected url, got 'not a url'"),
                EnvDiagnostic("type_mismatch", "DEBUG", "DEBUG: expected bool, got 'maybe'"),
                EnvDiagnostic("type_mismatch", "PORT", "PORT: expected int, got 'eighty'"),
                EnvDiagnostic(
                    "type_mismatch", "SIGNING_MATERIAL", f"SIGNING_MATERIAL: expected secret, got {MASK}"
                ),
            ],
        )

    def test_type_acceptance(self) -> None:
        specs = parse_env_example("N=  # type: int\nB=  # type: bool\nU=  # type: url\n")
        for env in (
            {"N": "-12", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+0", "B": "off", "U": "https://example.com"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])
        bad = check_env_contract(specs, {"N": "1.5", "B": "2", "U": "example.com"})
        self.assertEqual([d.key for d in bad], ["B", "N", "U"])

    def test_non_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID_ENV, PORT=8080))

    def test_deterministic_ordering(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA="1")
        del env["DEBUG"]
        first = check_env_contract(self.specs, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual([d.key for d in first], ["DEBUG", "EXTRA", "PORT"])


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "TOKENIZER_MODE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_in_output(self) -> None:
        raw_secret = "hunter2"
        specs = parse_env_example(
            "AUTH_TOKEN=  # type: int\nSIGNING_MATERIAL=  # type: secret\nPORT=1 # type: int\n"
        )
        env = {
            "AUTH_TOKEN": raw_secret,
            "SIGNING_MATERIAL": raw_secret,
            "PORT": "eighty",
            "STRAY_PASSWORD": raw_secret,
        }
        diagnostics = check_env_contract(specs, env)
        rendered = format_diagnostics(diagnostics)
        self.assertNotIn(raw_secret, rendered)
        for diagnostic in diagnostics:
            self.assertNotIn(raw_secret, repr(diagnostic))
        self.assertIn(f"AUTH_TOKEN: expected int, got {MASK}", rendered)
        self.assertIn("[extra] STRAY_PASSWORD: not documented in .env.example", rendered)
        # Non-sensitive keys still show their value to aid debugging.
        self.assertIn("PORT: expected int, got 'eighty'", rendered)

    def test_mask_does_not_leak_length(self) -> None:
        specs = parse_env_example("DB_PASSWORD=  # type: int\n")
        short = check_env_contract(specs, {"DB_PASSWORD": "a"})
        long = check_env_contract(specs, {"DB_PASSWORD": "a" * 40})
        self.assertEqual(short, long)

    def test_example_defaults_not_in_output(self) -> None:
        specs = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", format_diagnostics(check_env_contract(specs, {})))


if __name__ == "__main__":
    unittest.main()
