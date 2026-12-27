import textwrap
import unittest

from repo_ready.env_contract_checker_d27o9a_081 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Service configuration
    export APP_NAME="demo app"
    PORT=8080  # type: int
    DEBUG='false' # type: bool
    DATABASE_URL=postgres://localhost/db # type: url
    API_TOKEN=  # type: secret
    SIGNING_KEY=changeme
    SENTRY_HOST=  # type: url optional
    """
)

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "API_TOKEN": "hunter2",
    "SIGNING_KEY": "hunter3",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order_with_types_and_defaults(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "SIGNING_KEY", "SENTRY_HOST"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["SIGNING_KEY"].type, "str")
        self.assertFalse(specs["SENTRY_HOST"].required)
        self.assertTrue(specs["PORT"].required)

    def test_quoted_values_keep_hash_and_handle_escapes(self) -> None:
        specs = parse_env_example(
            'GREETING="say \\"hi\\" # not a comment"  # type: str\n'
            "RAW='a\\nb # kept'\n"
            "COLOR=#fff\n"
            "TAG=v1#2\n"
        )
        self.assertEqual(specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(specs["RAW"].default, "a\\nb # kept")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "v1#2")

    def test_comment_without_type_defaults_to_str(self) -> None:
        specs = parse_env_example("NAME=value # just a note\n")
        self.assertEqual(specs["NAME"].type, "str")
        self.assertEqual(specs["NAME"].default, "value")

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOT AN ASSIGNMENT\n": "line 1",
            "A=1\nA=2\n": "duplicate",
            "PORT=1 # type: float\n": "unsupported type",
            'A="open\n': "unterminated",
            "A='open\n": "unterminated",
            'A="x" trailing\n': "unexpected text",
            "1BAD=x\n": "expected KEY=value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_missing_required_keys_are_reported_but_optional_are_not(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        self.assertEqual(report.keys("missing"), ["API_TOKEN", "PORT"])
        self.assertNotIn("SENTRY_HOST", report.keys("missing"))

    def test_extra_keys_are_reported_unless_allowed(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(report.keys("extra"), ["ALPHA", "ZETA"])
        self.assertIn("extra: ALPHA: undocumented key (value '2')", report.render())
        self.assertTrue(check_env_contract(EXAMPLE, env, allow_extra=True).ok)

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="localhost/db",
            SENTRY_HOST="not a url",
        )
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            report.keys("type_mismatch"), ["DATABASE_URL", "DEBUG", "PORT", "SENTRY_HOST"]
        )
        self.assertIn("type_mismatch: PORT: expected int, got 'eighty'", report.render())

    def test_type_validators_accept_valid_forms(self) -> None:
        contract = "N=0 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for env in (
            {"N": "-12", "B": "TRUE", "U": "redis://cache:6379/0"},
            {"N": "+7", "B": "off", "U": "http://example.com"},
            {"N": "0", "B": "1", "U": "postgres://db/app"},
        ):
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(contract, env).ok)

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID_ENV, API_TOKEN=""))
        self.assertEqual(report.keys("type_mismatch"), ["API_TOKEN"])

    def test_findings_are_sorted_deterministically(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "APP_NAME": "a"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.kind, f.key) for f in first.findings],
            [
                ("missing", "API_TOKEN"),
                ("missing", "DATABASE_URL"),
                ("missing", "DEBUG"),
                ("extra", "EXTRA"),
                ("type_mismatch", "PORT"),
                ("missing", "SIGNING_KEY"),
            ],
        )

    def test_non_string_values_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID_ENV, PORT=8080))


class MaskingTests(unittest.TestCase):
    def test_is_sensitive_by_name_or_secret_type(self) -> None:
        for name in ("API_TOKEN", "db_password", "AWS_SECRET_ACCESS_KEY", "SESSION", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "AUTHOR"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))
        self.assertTrue(is_sensitive("PLAIN", EnvVarSpec("PLAIN", "", "secret")))

    def test_secret_annotated_value_is_masked_but_plain_value_is_shown(self) -> None:
        report = check_env_contract(
            "OPAQUE=x # type: secret\nCOUNT=0 # type: int\n", {"OPAQUE": "", "COUNT": "many"}
        )
        rendered = report.render()
        self.assertIn(f"type_mismatch: OPAQUE: expected secret, got {MASK}", rendered)
        self.assertIn("type_mismatch: COUNT: expected int, got 'many'", rendered)

    def test_sensitive_named_values_are_masked_in_all_findings(self) -> None:
        secret_value = "sk_" + "live_" + "Q" * 12
        contract = "DB_PASSWORD=x # type: int\nAPI_KEY=x # type: url\n"
        env = {
            "DB_PASSWORD": secret_value,
            "API_KEY": secret_value + "-url",
            "GITHUB_TOKEN": secret_value + "-extra",
            "AUTH_COOKIE": secret_value + "-cookie",
        }
        report = check_env_contract(contract, env)
        self.assertEqual(report.keys("type_mismatch"), ["API_KEY", "DB_PASSWORD"])
        self.assertEqual(report.keys("extra"), ["AUTH_COOKIE", "GITHUB_TOKEN"])
        rendered = report.render()
        self.assertNotIn(secret_value, rendered)
        self.assertNotIn(secret_value, repr(report))
        for finding in report.findings:
            self.assertIn(MASK, finding.message)
            self.assertNotIn(secret_value, str(finding))

    def test_spec_repr_does_not_expose_defaults(self) -> None:
        specs = parse_env_example("API_TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(specs))


if __name__ == "__main__":
    unittest.main()
