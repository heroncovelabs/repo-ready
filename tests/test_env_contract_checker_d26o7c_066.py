import unittest

from repo_ready.env_contract_checker_d26o7c_066 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false"  # type: bool
DATABASE_URL='postgres://localhost/app'  # type: url
SESSION_SIGNER=  # type: secret
SENTRY_DSN=  # type: url, optional
GREETING="hello # not a comment"
"""


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "SESSION_SIGNER": "hunter2",
        "GREETING": "hi",
    }


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_order_with_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_SIGNER",
                "SENTRY_DSN",
                "GREETING",
            ],
        )
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_values_and_inline_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(specs["SESSION_SIGNER"].default, "")

    def test_double_quoted_escapes_and_single_quotes_literal(self) -> None:
        specs = parse_env_example('A="say \\"hi\\""\nB=\'raw \\n\'\nC=x#y\n')
        self.assertEqual(specs["A"].default, 'say "hi"')
        self.assertEqual(specs["B"].default, "raw \\n")
        self.assertEqual(specs["C"].default, "x#y")

    def test_optional_annotation(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["SENTRY_DSN"].required)
        self.assertTrue(specs["APP_NAME"].required)

    def test_default_is_hidden_from_repr(self) -> None:
        spec = parse_env_example("DB_PASSWORD=hunter2\n")["DB_PASSWORD"]
        self.assertNotIn("hunter2", repr(spec))

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOEQUALS\n": "line 1: expected KEY=value",
            "1BAD=x\n": "line 1: invalid key name",
            "A=1\nA=2\n": "line 2: duplicate key A",
            'A="open\n': "line 1: unterminated quoted value",
            'A="x" trailing\n': "line 1: unexpected text after quoted value",
            "A=1  # type: float\n": "line 1: unknown type 'float' for A",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertEqual(str(ctx.exception), message)

    def test_error_does_not_echo_line_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("hunter2\n")
        self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, valid_env()), [])
        self.assertEqual(format_diagnostics([]), "OK")

    def test_optional_key_may_be_present(self) -> None:
        env = dict(valid_env(), SENTRY_DSN="https://sentry.example/1")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("missing", "APP_NAME", "APP_NAME is required but not set"),
                Diagnostic("missing", "PORT", "PORT is required but not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(valid_env(), LOG_LEVEL="info")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic(
                    "extra",
                    "LOG_LEVEL",
                    "LOG_LEVEL is not documented in .env.example (value 'info')",
                )
            ],
        )

    def test_type_mismatches(self) -> None:
        env = dict(
            valid_env(),
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            SESSION_SIGNER="",
        )
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_SIGNER"),
            ],
        )
        self.assertEqual(diagnostics[2].message, "PORT expected int, got 'eighty'")
        self.assertEqual(diagnostics[1].message, "DEBUG expected bool, got 'maybe'")

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=  # type: int\nB=  # type: bool\n")
        for number in ("0", "-5", "+12"):
            for flag in ("TRUE", "no", "On", "1"):
                with self.subTest(number=number, flag=flag):
                    self.assertEqual(
                        check_env_contract(specs, {"N": number, "B": flag}), []
                    )

    def test_output_is_deterministic_and_sorted(self) -> None:
        env = {"ZETA": "1", "ALPHA": "2", "PORT": "x"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [(d.key, d.code) for d in first]
        self.assertEqual(keys, sorted(keys))

    def test_accepts_plain_specs_mapping(self) -> None:
        specs = {"PORT": EnvVarSpec("PORT", type="int")}
        self.assertEqual(check_env_contract(specs, {"PORT": "80"}), [])


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        spec = parse_env_example("SESSION_SIGNER=  # type: secret\n")["SESSION_SIGNER"]
        self.assertEqual(mask_value("SESSION_SIGNER", "hunter2", spec), MASK)
        self.assertEqual(mask_value("SESSION_SIGNER", "hunter2"), "'hunter2'")

    def test_sensitive_named_value_is_masked_in_type_error(self) -> None:
        raw = "hunter2-" + "x" * 8
        specs = parse_env_example("AUTH_TOKEN_TTL=60  # type: int\n")
        output = format_diagnostics(check_env_contract(specs, {"AUTH_TOKEN_TTL": raw}))
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)

    def test_extra_sensitive_key_is_masked(self) -> None:
        raw = "hunter2-" + "abcd" * 4
        output = format_diagnostics(check_env_contract({}, {"STRIPE_API_KEY": raw}))
        self.assertNotIn(raw, output)
        self.assertEqual(
            output,
            f"extra: STRIPE_API_KEY is not documented in .env.example (value {MASK})",
        )

    def test_url_userinfo_is_redacted(self) -> None:
        specs = parse_env_example("CACHE_URL=  # type: int\n")
        raw = "redis://admin:hunter2@cache:6379"
        output = format_diagnostics(check_env_contract(specs, {"CACHE_URL": raw}))
        self.assertNotIn("hunter2", output)
        self.assertIn(f"redis://{MASK}@cache:6379", output)

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(EXAMPLE)
        env = {
            "PORT": raw,
            "DB_PASSWORD": raw,
            "GITHUB_TOKEN": raw,
            "SESSION_SIGNER": raw,
        }
        diagnostics = check_env_contract(specs, env)
        self.assertTrue(diagnostics)
        sensitive = {"DB_PASSWORD", "GITHUB_TOKEN", "SESSION_SIGNER"}
        for diagnostic in diagnostics:
            if diagnostic.key in sensitive:
                self.assertNotIn(raw, diagnostic.message)
                self.assertNotIn(raw, repr(diagnostic))


if __name__ == "__main__":
    unittest.main()
