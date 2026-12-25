import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d25o4_106 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    ContractReport,
    EnvKeySpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080 # type: int
DEBUG="false"  # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_KEY=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # optional
"""

SECRET_VALUE = "hunter2"


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "prod",
        "PORT": "443",
        "DEBUG": "True",
        "DATABASE_URL": "https://db.example.com:5432/app",
        "SIGNING_KEY": SECRET_VALUE,
        "DB_PASSWORD": SECRET_VALUE,
    }


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skip_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_types_and_defaults(self) -> None:
        self.assertEqual(self.specs["PORT"], EnvKeySpec("PORT", "8080", "int", True, 3))
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["SIGNING_KEY"].type, "secret")
        self.assertEqual(self.specs["APP_NAME"].type, "str")
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["APP_NAME"].required)

    def test_hash_inside_quotes_is_value(self) -> None:
        specs = parse_env_example("A=\"x # y\" # type: secret\nB='p#q'\nC=r#s\n")
        self.assertEqual(specs["A"].default, "x # y")
        self.assertEqual(specs["A"].type, "secret")
        self.assertEqual(specs["B"].default, "p#q")
        self.assertEqual(specs["C"].default, "r#s")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\n')
        self.assertEqual(specs["A"].default, 'say "hi"\n')

    def test_spec_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            self.specs["PORT"].type = "bool"  # type: ignore[misc]

    def test_errors(self) -> None:
        cases = {
            "NOT A LINE\n": "line 1",
            "A=1\nA=2\n": "duplicate key A",
            'A="open\n': "unterminated double quote",
            "A='open\n": "unterminated single quote",
            "A=1 # type: float\n": "unknown type 'float'",
            'A="x" trailing\n': "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_parse_error_does_not_leak_value(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example(f'API_TOKEN="{SECRET_VALUE}" stray\n')
        self.assertNotIn(SECRET_VALUE, str(caught.exception))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env())
        self.assertIsInstance(report, ContractReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "ok")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), valid_env()).ok)

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([d.key for d in report.by_kind(MISSING)], ["APP_NAME", "PORT"])
        self.assertIn("line 3", report.by_kind(MISSING)[1].message)

    def test_optional_key_may_be_absent_or_present(self) -> None:
        env = valid_env()
        self.assertNotIn("LOG_LEVEL", env)
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)
        env["LOG_LEVEL"] = "debug"
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_extra_keys(self) -> None:
        env = valid_env()
        env["UNDOCUMENTED"] = "value"
        report = check_env_contract(EXAMPLE, env)
        (extra,) = report.by_kind(EXTRA)
        self.assertEqual(extra.key, "UNDOCUMENTED")
        self.assertEqual(extra.value, "'value'")
        self.assertTrue(check_env_contract(EXAMPLE, env, allow_extra=True).ok)

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", SIGNING_KEY="")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [d.key for d in report.by_kind(TYPE_MISMATCH)],
            ["DATABASE_URL", "DEBUG", "PORT", "SIGNING_KEY"],
        )
        port = next(d for d in report.diagnostics if d.key == "PORT")
        self.assertEqual(port.value, "'eighty'")
        self.assertIn("expects type int", port.message)

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for number in ("0", "-5", "+12", " 7 "):
            for flag in ("yes", "OFF", "0", "On"):
                with self.subTest(number=number, flag=flag):
                    self.assertTrue(check_env_contract(specs, {"N": number, "B": flag}).ok)

    def test_diagnostics_sorted_and_deterministic(self) -> None:
        env = {"ZZZ": "1", "AAA": "2", "PORT": "x", "DEBUG": "nope"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.kind, d.key) for d in first.diagnostics],
            [
                (MISSING, "APP_NAME"),
                (MISSING, "DATABASE_URL"),
                (MISSING, "DB_PASSWORD"),
                (MISSING, "SIGNING_KEY"),
                (EXTRA, "AAA"),
                (EXTRA, "ZZZ"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )

    def test_non_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 8080})  # type: ignore[dict-item]


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_type_mismatch_masked(self) -> None:
        specs = parse_env_example("SIGNING=x # type: secret\n")
        self.assertTrue(specs["SIGNING"].sensitive)
        report = check_env_contract(specs, {"SIGNING": ""})
        (diag,) = report.diagnostics
        self.assertEqual(diag.value, MASK)

    def test_sensitive_named_type_mismatch_masked(self) -> None:
        specs = parse_env_example("API_TOKEN_TTL=60 # type: int\n")
        report = check_env_contract(specs, {"API_TOKEN_TTL": SECRET_VALUE})
        (diag,) = report.diagnostics
        self.assertEqual(diag.kind, TYPE_MISMATCH)
        self.assertEqual(diag.value, MASK)
        self.assertNotIn(SECRET_VALUE, diag.message)
        self.assertNotIn(SECRET_VALUE, report.format())

    def test_sensitive_extra_key_masked(self) -> None:
        leaked = "not-a-real-" + SECRET_VALUE
        report = check_env_contract(EXAMPLE, {**valid_env(), "STRIPE_API_KEY": leaked})
        (diag,) = report.by_kind(EXTRA)
        self.assertEqual(diag.value, MASK)
        self.assertIn(MASK, diag.message)
        self.assertNotIn(leaked, report.format())

    def test_no_raw_secret_anywhere_in_output(self) -> None:
        env = {
            "PORT": "bad",
            "SIGNING_KEY": SECRET_VALUE,
            "DB_PASSWORD": SECRET_VALUE,
            "SESSION_SECRET": SECRET_VALUE,
        }
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        rendered = report.format() + repr(report)
        self.assertNotIn(SECRET_VALUE, rendered)

    def test_non_sensitive_values_shown(self) -> None:
        report = check_env_contract(EXAMPLE, {**valid_env(), "PORT": "eighty"})
        self.assertIn("'eighty'", report.format())


if __name__ == "__main__":
    unittest.main()
