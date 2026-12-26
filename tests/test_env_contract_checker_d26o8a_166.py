import unittest

from repo_ready.env_contract_checker_d26o8a_166 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    Diagnostic,
    EnvVarSpec,
    check_env,
    check_env_example,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
SITE_URL='https://example.test/#home' # type: url
SESSION_SIGNER= # type: secret
DB_PASSWORD=changeme
GREETING="say \\"hi\\" # not a comment"
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SITE_URL": "http://localhost:3000",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hello",
}


def kinds_and_keys(diagnostics: list[Diagnostic]) -> list[tuple[str, str]]:
    return [(diagnostic.kind, diagnostic.key) for diagnostic in diagnostics]


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SIGNER", "DB_PASSWORD", "GREETING"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["SITE_URL"].default, "https://example.test/#home")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].default, "")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].type, "str")
        self.assertEqual(specs["GREETING"].default, 'say "hi" # not a comment')

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        (spec,) = parse_env_example("COLOR=fff#bold # type: secret\n")
        self.assertEqual(spec.default, "fff#bold")
        self.assertEqual(spec.type, "secret")

    def test_empty_text_has_no_specs(self) -> None:
        self.assertEqual(parse_env_example("\n# only comments\n   \n"), [])

    def test_rejects_malformed_lines_without_echoing_content(self) -> None:
        cases = {
            "not an entry hunter2\n": "line 1: expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key A",
            "TOKEN='hunter2\n": "line 1: unterminated quoted value",
            'TOKEN="hunter2" trailing\n': "line 1: unexpected text after quoted value",
            "PORT=1 # type: float\n": "line 1: unknown type 'float' for PORT",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as raised:
                    parse_env_example(text)
                self.assertEqual(str(raised.exception), message)
                self.assertNotIn("hunter2", str(raised.exception))


class CheckEnvTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        diagnostics = check_env_example(EXAMPLE, VALID_ENV)
        self.assertEqual(diagnostics, [])
        self.assertEqual(format_diagnostics(diagnostics), "ok")

    def test_optional_key_may_be_missing(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_example(EXAMPLE, env), [])

    def test_reports_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_example(EXAMPLE, env),
            [
                Diagnostic(MISSING, "APP_NAME", "required key is not set"),
                Diagnostic(MISSING, "PORT", "required key is not set"),
            ],
        )

    def test_reports_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="info")
        self.assertEqual(
            check_env_example(EXAMPLE, env),
            [Diagnostic(EXTRA, "LOG_LEVEL", "undocumented key with value 'info'")],
        )

    def test_reports_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", SITE_URL="localhost", SESSION_SIGNER="")
        diagnostics = check_env_example(EXAMPLE, env)
        self.assertEqual(
            kinds_and_keys(diagnostics),
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        messages = {diagnostic.key: diagnostic.message for diagnostic in diagnostics}
        self.assertEqual(messages["PORT"], "value '80a' is not a valid int: expected an integer")
        self.assertIn("'maybe' is not a valid bool", messages["DEBUG"])
        self.assertIn("'localhost' is not a valid url", messages["SITE_URL"])
        self.assertEqual(
            messages["SESSION_SIGNER"],
            f"value {MASK} is not a valid secret: secret must not be empty",
        )

    def test_accepts_valid_typed_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-42", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+7", "B": "off", "U": "https://example.test"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env(specs, env), [])

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        env = {"ZED": "1", "ALPHA": "2", "PORT": "x"}
        diagnostics = check_env_example("PORT=1 # type: int\nNAME=\n", env)
        self.assertEqual(
            kinds_and_keys(diagnostics),
            [(MISSING, "NAME"), (EXTRA, "ALPHA"), (EXTRA, "ZED"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertEqual(diagnostics, check_env_example("PORT=1 # type: int\nNAME=\n", dict(reversed(env.items()))))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "SESSION_ID", "KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "SITE_URL", "MONKEY_COUNT", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_and_sensitive_values_never_appear(self) -> None:
        raw_secret = "hunter2-raw-value"
        example = "SIGNER= # type: secret\nAPI_KEY=  # type: int\nPORT=1 # type: int\n"
        env = {
            "SIGNER": raw_secret,
            "API_KEY": raw_secret,
            "STRIPE_SECRET": raw_secret,
            "PORT": "8080",
        }
        diagnostics = check_env_example(example, env)
        self.assertEqual(kinds_and_keys(diagnostics), [(EXTRA, "STRIPE_SECRET"), (TYPE_MISMATCH, "API_KEY")])
        report = format_diagnostics(diagnostics)
        self.assertNotIn(raw_secret, report)
        self.assertNotIn(raw_secret, repr(diagnostics))
        self.assertEqual(report.count(MASK), 2)
        self.assertIn(f"value {MASK} is not a valid int", report)

    def test_secret_typed_value_is_masked_even_with_plain_name(self) -> None:
        diagnostics = check_env_example("FLAVOR= # type: secret\n", {"FLAVOR": ""})
        self.assertEqual(
            format_diagnostics(diagnostics),
            f"type_mismatch: FLAVOR: value {MASK} is not a valid secret: secret must not be empty",
        )


if __name__ == "__main__":
    unittest.main()
