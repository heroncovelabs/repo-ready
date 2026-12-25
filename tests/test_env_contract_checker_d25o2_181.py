import unittest

from repo_ready.env_contract_checker_d25o2_181 import (
    MASK,
    Diagnostic,
    EnvExampleError,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG='false' # type: bool, optional
DATABASE_URL=postgres://localhost/db # type: url
SIGNING_KEY=  # type: secret
GITHUB_TOKEN=
"""

SECRET_VALUE = "hunter2"


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "DATABASE_URL": "https://db.example.com:5432/app",
        "SIGNING_KEY": SECRET_VALUE,
        "GITHUB_TOKEN": SECRET_VALUE,
    }


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "GITHUB_TOKEN"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["SIGNING_KEY"].default, "")

    def test_type_annotations(self) -> None:
        types = {key: spec.type for key, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "GITHUB_TOKEN": "str",
            },
        )

    def test_optional_annotation(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_spec_records_line_number(self) -> None:
        self.assertEqual(self.specs["PORT"], EnvVarSpec("PORT", "8080", "int", True, 3))

    def test_hash_inside_values(self) -> None:
        specs = parse_env_example('A=abc#def\nB="x # y"  # type: secret\nC=#only comment\n')
        self.assertEqual(specs["A"].default, "abc#def")
        self.assertEqual(specs["B"].default, "x # y")
        self.assertEqual(specs["B"].type, "secret")
        self.assertEqual(specs["C"].default, "")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=\'raw\\n\'\n')
        self.assertEqual(specs["A"].default, 'say "hi"\n')
        self.assertEqual(specs["B"].default, "raw\\n")

    def test_malformed_lines_raise(self) -> None:
        cases = {
            "NO_EQUALS": "expected KEY=value",
            "1BAD=x": "invalid key name",
            "A=1\nA=2": "duplicate key A",
            'A="open': "unterminated quoted value",
            'A="x" junk': "unexpected text after quoted value",
            "A=1 # type: float": "unsupported type 'float'",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError) as ctx:
                    parse_env_example(text)
                self.assertEqual(ctx.exception.reason, reason)

    def test_error_message_does_not_leak_default(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example(f'# header\nAPI_KEY="{SECRET_VALUE}')
        self.assertEqual(ctx.exception.line, 2)
        self.assertNotIn(SECRET_VALUE, str(ctx.exception))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, valid_env()), [])
        self.assertEqual(format_diagnostics([]), "")

    def test_optional_key_may_be_missing(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["SIGNING_KEY"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("missing_required", "PORT", "required key is not set"),
                Diagnostic("missing_required", "SIGNING_KEY", "required key is not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["EXTRA_FLAG"] = "1"
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic(
                    "undocumented_key",
                    "EXTRA_FLAG",
                    "not documented in .env.example (value '1')",
                )
            ],
        )

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update({"PORT": "eighty", "DEBUG": "maybe", "DATABASE_URL": "localhost"})
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("type_mismatch", "DATABASE_URL", "expected url, got 'localhost'"),
                Diagnostic("type_mismatch", "DEBUG", "expected bool, got 'maybe'"),
                Diagnostic("type_mismatch", "PORT", "expected int, got 'eighty'"),
            ],
        )

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=1 # type: bool\nU= # type: url\n")
        for env in (
            {"N": "-42", "B": "YES", "U": "redis://cache:6379"},
            {"N": "+7", "B": "off", "U": "http://example.com"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_empty_secret_is_type_mismatch(self) -> None:
        env = valid_env()
        env["SIGNING_KEY"] = ""
        self.assertEqual(
            check_env_contract(self.specs, env),
            [Diagnostic("type_mismatch", "SIGNING_KEY", f"expected secret, got {MASK}")],
        )

    def test_output_is_deterministic_and_sorted(self) -> None:
        env = {"ZETA": "z", "ALPHA": "a", "PORT": "x"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([(d.key, d.code) for d in first], sorted((d.key, d.code) for d in first))

    def test_non_string_value_raises(self) -> None:
        env: dict = valid_env()
        env["PORT"] = 8080
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, env)

    def test_format_diagnostics(self) -> None:
        env = valid_env()
        del env["PORT"]
        env["EXTRA"] = "v"
        self.assertEqual(
            format_diagnostics(check_env_contract(self.specs, env)),
            "undocumented_key: EXTRA: not documented in .env.example (value 'v')\n"
            "missing_required: PORT: required key is not set",
        )


class TestSecretMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(
            "SIGNING_KEY= # type: secret\n"
            "DB_PASSWORD= # type: int\n"
            "SESSION= # type: secret, optional\n"
        )

    def assert_masked(self, diagnostics: list[Diagnostic], raw: str) -> None:
        self.assertTrue(diagnostics)
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw, rendered)
        self.assertIn(MASK, rendered)

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        specs = parse_env_example("PLAIN_NAME= # type: secret\n")
        diagnostics = check_env_contract(specs, {"PLAIN_NAME": ""})
        self.assertEqual(diagnostics[0].message, f"expected secret, got {MASK}")

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        raw = SECRET_VALUE + "-not-an-int"
        diagnostics = check_env_contract(
            self.specs, {"SIGNING_KEY": "x", "DB_PASSWORD": raw}
        )
        self.assert_masked(diagnostics, raw)

    def test_undocumented_sensitive_keys_are_masked(self) -> None:
        names = ["AWS_SECRET_ACCESS_KEY", "STRIPE_API_KEY", "AUTH_TOKEN", "SMTP_PASSWD"]
        raw = "AKIA" + "ABCD" * 4
        env = {"SIGNING_KEY": "x", "DB_PASSWORD": "1"}
        env.update({name: raw for name in names})
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(sorted(d.key for d in diagnostics), sorted(names))
        self.assert_masked(diagnostics, raw)

    def test_non_sensitive_values_are_shown(self) -> None:
        diagnostics = check_env_contract(
            self.specs, {"SIGNING_KEY": "x", "DB_PASSWORD": "1", "LOG_LEVEL": "debug"}
        )
        self.assertIn("'debug'", format_diagnostics(diagnostics))

    def test_valid_secrets_never_reported(self) -> None:
        diagnostics = check_env_contract(
            self.specs, {"SIGNING_KEY": SECRET_VALUE, "DB_PASSWORD": "12", "EXTRA": "e"}
        )
        self.assertNotIn(SECRET_VALUE, format_diagnostics(diagnostics))


if __name__ == "__main__":
    unittest.main()
