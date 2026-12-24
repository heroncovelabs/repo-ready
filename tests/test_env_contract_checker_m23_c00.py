import unittest

from repo_ready.env_contract_checker_m23_c00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # app"   # display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_KEY=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info#not-a-comment
"""


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_in_order_with_quotes_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo # app"))
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["DB_PASSWORD"].default, "")
        self.assertEqual(specs["LOG_LEVEL"].default, "info#not-a-comment")

    def test_type_annotations_and_optional_flag(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertTrue(specs["PORT"].required)

    def test_secret_flag_from_annotation_or_name(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["SIGNING_KEY"].secret)
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_double_quoted_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"" # type: secret\n')
        self.assertEqual(specs["GREETING"].default, 'say "hi"')

    def test_rejects_malformed_lines(self) -> None:
        for text in ("NOVALUE\n", "1BAD=x\n", "A=1\nA=2\n", 'A="open\n', "A=1 # type: float\n", "A='x' y\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_error_messages_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTest(unittest.TestCase):
    def valid_env(self) -> dict[str, str]:
        return {
            "APP_NAME": "demo",
            "PORT": "8080",
            "DATABASE_URL": "https://db.example.com:5432/app",
            "SIGNING_KEY": "hunter2",
            "DB_PASSWORD": "hunter2",
            "LOG_LEVEL": "debug",
        }

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, self.valid_env()), [])
        env = self.valid_env() | {"DEBUG": "Yes"}
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), env), [])
        self.assertEqual(format_findings([]), "")

    def test_missing_required_keys(self) -> None:
        env = self.valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])

    def test_optional_key_may_be_absent(self) -> None:
        kinds = {f.kind for f in check_env_contract(EXAMPLE, self.valid_env())}
        self.assertNotIn(MISSING_KEY, kinds)

    def test_extra_undocumented_keys(self) -> None:
        env = self.valid_env() | {"UNKNOWN": "value", "EXTRA_FLAG": "1"}
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA_KEY, "EXTRA_FLAG"), (EXTRA_KEY, "UNKNOWN")])
        self.assertIn("'value'", findings[1].message)

    def test_type_mismatches(self) -> None:
        env = self.valid_env() | {
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
            "SIGNING_KEY": "",
        }
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        self.assertIn("expected type int, got 'eighty'", findings[2].message)

    def test_accepted_type_values(self) -> None:
        contract = "N=1 # type: int\nB=on # type: bool\nU=http://x # type: url\n"
        for env in ({"N": "-42", "B": "TRUE", "U": "redis://cache:6379"}, {"N": "+7", "B": "0", "U": "http://a"}):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(contract, env), [])

    def test_findings_are_sorted_deterministically(self) -> None:
        env = {"ZETA": "1", "PORT": "x", "ALPHA": "2"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [f.kind for f in first]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH].index))

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 8080})


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("DB_PASSWORD", "API_TOKEN", "STRIPE_API_KEY", "client_secret", "AUTH_HEADER"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_name(key))
        for key in ("PORT", "LOG_LEVEL", "DATABASE_URL"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_name(key))

    def test_secret_values_never_appear_in_output(self) -> None:
        raw = "sk_" + "live_" + "abc123" * 3
        contract = "SIGNING_KEY=x # type: secret\nAPI_TOKEN=x # type: int\nPORT=1 # type: int\n"
        env = {
            "SIGNING_KEY": raw,  # valid, no finding expected
            "API_TOKEN": raw,  # sensitive name with a type error
            "SERVICE_PASSWORD": raw,  # undocumented sensitive key
            "PORT": raw,  # neither annotated nor sensitive: shown as-is
        }
        findings = check_env_contract(contract, env)
        by_key = {f.key: f for f in findings}
        self.assertEqual(set(by_key), {"API_TOKEN", "SERVICE_PASSWORD", "PORT"})
        self.assertIn(MASK, by_key["API_TOKEN"].message)
        self.assertIn(MASK, by_key["SERVICE_PASSWORD"].message)
        self.assertNotIn(raw, by_key["API_TOKEN"].message)
        self.assertNotIn(raw, by_key["SERVICE_PASSWORD"].message)
        self.assertIn(raw, by_key["PORT"].message)

    def test_secret_annotated_type_error_is_masked(self) -> None:
        contract = "LICENSE=x # type: secret\n"
        findings = check_env_contract(contract, {"LICENSE": ""})
        self.assertEqual(findings[0].message, f"LICENSE expected type secret, got {MASK}")

    def test_report_masks_secrets(self) -> None:
        env = {"DB_PASSWORD": "hunter2", "PORT": "nope", "GITHUB_TOKEN": "hunter2"}
        report = format_findings(check_env_contract(EXAMPLE, env))
        self.assertNotIn("hunter2", report)
        self.assertIn(f"extra_key: GITHUB_TOKEN is not documented (value {MASK})", report)
        self.assertIn("type_mismatch: PORT expected type int, got 'nope'", report)


if __name__ == "__main__":
    unittest.main()
