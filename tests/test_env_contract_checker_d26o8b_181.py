import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d26o8b_181 import (
    MASK,
    EnvDiagnostic,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # listening port; type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://localhost/db" # type: url
SESSION_KEY='changeme' # type: secret
GREETING="hello # not a comment" # type: str
LOG_LEVEL=info # type: str?
API_TOKEN=
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "SESSION_KEY": "hunter2",
    "GREETING": "hi",
    "API_TOKEN": "hunter3",
}


class TestParse(unittest.TestCase):
    def test_parses_keys_in_order_with_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_KEY",
                "GREETING",
                "LOG_LEVEL",
                "API_TOKEN",
            ],
        )
        types = {name: spec.type for name, spec in specs.items()}
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SESSION_KEY"], "secret")
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].default, "demo")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["SESSION_KEY"].default, "changeme")
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(specs["API_TOKEN"].default, "")

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="x\\"y\\nz"\nB=\'x\\ny\'\nC=a#b\n')
        self.assertEqual(specs["A"].default, 'x"y\nz')
        self.assertEqual(specs["B"].default, "x\\ny")
        self.assertEqual(specs["C"].default, "a#b")

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_default_not_in_repr(self) -> None:
        spec = parse_env_example("SESSION_KEY=hunter2 # type: secret")["SESSION_KEY"]
        self.assertNotIn("hunter2", repr(spec))

    def test_malformed_lines_raise(self) -> None:
        bad_inputs = [
            "NOT_AN_ENTRY",
            "1BAD=x",
            "A=1\nA=2",
            'A="unterminated',
            'A="x" trailing',
            "A=1 # type: float",
        ]
        for text in bad_inputs:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_parse_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        diagnostics = check_env_contract(self.contract, VALID_ENV)
        self.assertEqual(diagnostics, [])
        self.assertTrue(format_report(diagnostics).startswith("OK"))

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("missing", "PORT")])

    def test_missing_optional_key_is_allowed(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertEqual(check_env_contract(self.contract, VALID_ENV), [])

    def test_extra_key(self) -> None:
        env = dict(VALID_ENV, UNDOCUMENTED="value")
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual(
            diagnostics,
            [EnvDiagnostic("extra", "UNDOCUMENTED", "undocumented key (value 'value')")],
        )

    def test_type_errors(self) -> None:
        env = dict(
            VALID_ENV,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            SESSION_KEY="",
        )
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_KEY"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", str(diagnostics[2]))

    def test_type_validators_accept_valid_forms(self) -> None:
        contract = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for n, b in [("-3", "TRUE"), ("+12", "off"), ("0", "1")]:
            with self.subTest(n=n, b=b):
                env = {"N": n, "B": b, "U": "http://host"}
                self.assertEqual(check_env_contract(contract, env), [])
        diagnostics = check_env_contract(contract, {"N": "1.5", "B": "", "U": "/path"})
        self.assertEqual([d.key for d in diagnostics], ["B", "N", "U"])

    def test_diagnostics_are_deterministically_ordered(self) -> None:
        env = {"ZED": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(self.contract, env)
        second = check_env_contract(self.contract, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        codes = [d.code for d in first]
        self.assertEqual(codes, sorted(codes, key=["missing", "extra", "type_mismatch"].index))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DEBUG", "DATABASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        contract = parse_env_example("SIGNATURE=x # type: secret\n")
        self.assertFalse(is_sensitive_name("SIGNATURE"))
        self.assertTrue(contract["SIGNATURE"].sensitive)
        diagnostics = check_env_contract(contract, {"SIGNATURE": ""})
        self.assertEqual(
            diagnostics,
            [EnvDiagnostic("type_mismatch", "SIGNATURE", f"expected secret, got {MASK}")],
        )

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2-not-a-number"
        contract = parse_env_example("DB_PASSWORD=0 # type: int\n")
        diagnostics = check_env_contract(contract, {"DB_PASSWORD": raw})
        self.assertEqual(len(diagnostics), 1)
        self.assertIn(MASK, diagnostics[0].message)
        self.assertNotIn(raw, str(diagnostics[0]))
        self.assertNotIn(raw, repr(diagnostics))
        self.assertNotIn(raw, format_report(diagnostics))

    def test_extra_sensitive_key_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract({}, {"AWS_ACCESS_KEY_ID": raw, "PLAIN": "visible"})
        report = format_report(diagnostics)
        self.assertNotIn(raw, report)
        self.assertIn(f"AWS_ACCESS_KEY_ID: undocumented key (value {MASK})", report)
        self.assertIn("'visible'", report)

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        contract = parse_env_example(EXAMPLE)
        env = dict(
            VALID_ENV,
            STRIPE_SECRET="hunter3",
            MY_PWD="hunter4",
            PORT="hunter5",
            SESSION_KEY="",
        )
        diagnostics = check_env_contract(contract, env)
        output = format_report(diagnostics) + repr(diagnostics)
        for value in ("hunter2", "hunter3", "hunter4"):
            self.assertNotIn(value, output)
        # Non-sensitive values stay visible for debugging.
        self.assertIn("hunter5", output)


if __name__ == "__main__":
    unittest.main()
