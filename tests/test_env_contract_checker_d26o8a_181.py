import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d26o8a_181 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name
PORT=8080  # type: int
DEBUG=false  # type: bool, optional
SITE_URL='https://example.com/#home'  # type: url
SESSION_SIGNER=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info#not-a-comment
"""

SECRET_VALUE = "hunter2-" + "s3cr3t" * 3


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "SITE_URL": "http://localhost:8000/health",
        "SESSION_SIGNER": SECRET_VALUE,
        "DB_PASSWORD": SECRET_VALUE,
        "LOG_LEVEL": "debug",
    }


class ParseTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SITE_URL",
                "SESSION_SIGNER",
                "DB_PASSWORD",
                "LOG_LEVEL",
            ],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo app", None, True, 2))
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].example, "")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["LOG_LEVEL"].example, "info#not-a-comment")
        self.assertIsNone(specs["LOG_LEVEL"].type)

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=\'raw \\n # kept\'\n')
        self.assertEqual(specs[0].example, 'say "hi"\n')
        self.assertEqual(specs[1].example, "raw \\n # kept")

    def test_comment_only_value_and_duplicate_keys(self) -> None:
        specs = parse_env_example("A=1\nB=# type: int\nA=2 # type: int\n")
        self.assertEqual([s.name for s in specs], ["A", "B"])
        self.assertEqual(specs[0], EnvVarSpec("A", "2", "int", True, 3))
        self.assertEqual(specs[1].example, "")
        self.assertEqual(specs[1].type, "int")

    def test_malformed_input_raises(self) -> None:
        for text, fragment in [
            ("NOT A LINE\n", "line 1"),
            ("1BAD=x\n", "line 1"),
            ("\nA='open\n", "unterminated"),
            ('A="x" trailing\n', "unexpected text"),
            ("A=1 # type: float\n", "unknown type"),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_parse_error_does_not_echo_value(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example(f"1DB_PASSWORD={SECRET_VALUE}\n")
        self.assertNotIn(SECRET_VALUE, str(caught.exception))

    def test_parse_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))


class CheckTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        result = check_env_contract(EXAMPLE, valid_env())
        self.assertTrue(result.ok)
        self.assertEqual(result.format(), "")

    def test_optional_key_may_be_absent(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_accepts_parsed_specs(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(check_env_contract(specs, valid_env()).ok)

    def test_missing_and_extra_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        env["UNDOCUMENTED"] = "value"
        result = check_env_contract(EXAMPLE, env)
        self.assertFalse(result.ok)
        self.assertEqual(
            result.diagnostics,
            (
                Diagnostic("missing_key", "APP_NAME", "APP_NAME: required key is missing"),
                Diagnostic("missing_key", "PORT", "PORT: required key is missing"),
                Diagnostic(
                    "extra_key",
                    "UNDOCUMENTED",
                    "UNDOCUMENTED: key is not documented in .env.example",
                ),
            ),
        )

    def test_report_extra_can_be_disabled(self) -> None:
        env = valid_env()
        env["PATH"] = "/usr/bin"
        self.assertTrue(check_env_contract(EXAMPLE, env, report_extra=False).ok)

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="80a", DEBUG="maybe", SITE_URL="not a url")
        result = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            result.format().splitlines(),
            [
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got '80a'",
                "type_mismatch: SITE_URL: expected url, got 'not a url'",
            ],
        )

    def test_type_rules(self) -> None:
        cases = [
            ("int", "-12", True),
            ("int", "+7", True),
            ("int", "1.5", False),
            ("int", "", False),
            ("bool", "TRUE", True),
            ("bool", "off", True),
            ("bool", "2", False),
            ("url", "postgres://db:5432/app", True),
            ("url", "example.com", False),
            ("url", "http://", False),
            ("url", "", False),
            ("secret", "", True),
        ]
        for type_name, value, ok in cases:
            with self.subTest(type=type_name, value=value):
                result = check_env_contract(f"X=  # type: {type_name}\n", {"X": value})
                self.assertEqual(result.ok, ok)

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("PORT=1 # type: int\n", {"PORT": 1})

    def test_diagnostics_are_deterministic(self) -> None:
        env = {"Z_EXTRA": "1", "A_EXTRA": "2", "PORT": "x"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [d.key for d in first.diagnostics]
        self.assertEqual(keys, sorted(keys))


class MaskingTests(unittest.TestCase):
    def test_secret_annotation_marks_spec_secret(self) -> None:
        contract = "SIGNER=x  # type: secret\nSIGNER_URL=x  # type: url\n"
        specs = parse_env_example(contract)
        self.assertTrue(specs[0].secret)
        self.assertFalse(specs[1].secret)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        contract = "API_TOKEN=  # type: int\nPORT= # type: int\n"
        result = check_env_contract(contract, {"API_TOKEN": SECRET_VALUE, "PORT": "abc"})
        output = result.format()
        self.assertIn(f"API_TOKEN: expected int, got {MASK}", output)
        self.assertIn("PORT: expected int, got 'abc'", output)
        self.assertNotIn(SECRET_VALUE, output)

    def test_secret_values_never_appear_in_any_output(self) -> None:
        contract = (
            "SIGNER=  # type: secret\n"
            "DB_PASSWORD=  # type: url\n"
            "GITHUB_TOKEN=  # type: bool\n"
        )
        env = {
            "SIGNER": SECRET_VALUE,
            "DB_PASSWORD": SECRET_VALUE,
            "GITHUB_TOKEN": SECRET_VALUE,
            "EXTRA_API_KEY": SECRET_VALUE,
        }
        result = check_env_contract(contract, env)
        self.assertEqual(
            [(d.code, d.key) for d in result.diagnostics],
            [
                ("type_mismatch", "DB_PASSWORD"),
                ("extra_key", "EXTRA_API_KEY"),
                ("type_mismatch", "GITHUB_TOKEN"),
            ],
        )
        for text in (result.format(), repr(result), str(result.diagnostics)):
            self.assertNotIn(SECRET_VALUE, text)

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_key", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN",
                     "MYAPIKEY", "AUTH", "JWT_SECRET"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DEBUG", "SITE_URL", "LOG_LEVEL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
