import textwrap
import unittest

from repo_ready.env_contract_checker_m23_b00 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="demo app"  # the display name
    export PORT=8080 # type: int
    DEBUG='false' # type: bool
    SERVICE_URL=https://example.invalid/api # type: url
    SIGNING_MATERIAL=changeme # type: secret
    DB_PASSWORD=
    LOG_LEVEL=info # optional

    """
)

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SERVICE_URL": "http://localhost:8000",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter3",
}


def _diagnostics(report):
    """Every piece of text a caller could print from a report."""
    parts = [report.format(), repr(report)]
    for finding in report.findings:
        parts.extend([finding.message, str(finding.value)])
    return "\n".join(parts)


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_types_and_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SIGNING_MATERIAL", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", "str", True, "demo app", 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual(specs["SERVICE_URL"].default, "https://example.invalid/api")
        self.assertEqual(specs["SIGNING_MATERIAL"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_quoted_values_keep_hashes_and_escapes(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment" # type: str\n'
            "B='raw \\n # kept'\n"
            'C="say \\"hi\\""\n'
            "D=abc#def\n"
        )
        self.assertEqual(specs["A"].default, "x # not a comment")
        self.assertEqual(specs["B"].default, "raw \\n # kept")
        self.assertEqual(specs["C"].default, 'say "hi"')
        self.assertEqual(specs["D"].default, "abc#def")

    def test_comment_only_value(self) -> None:
        spec = parse_env_example("TIMEOUT=# type: int optional\n")["TIMEOUT"]
        self.assertEqual((spec.default, spec.type, spec.required), ("", "int", False))

    def test_default_is_not_in_repr(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2 # type: secret\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOT A LINE\n": "line 1: expected KEY=VALUE",
            "1BAD=x\n": "line 1: expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key 'A'",
            'A="open\n': "line 1: unterminated",
            'A="x" trailing\n': "line 1: unexpected text",
            "A=1 # type: float\n": "line 1: unknown type 'float'",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_error_messages_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('DB_PASSWORD="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_is_ok(self) -> None:
        report = check_env_contract(self.specs, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "ok")

    def test_optional_key_may_be_set(self) -> None:
        report = check_env_contract(self.specs, {**VALID_ENV, "LOG_LEVEL": "debug"})
        self.assertTrue(report.ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        report = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertEqual(report.findings[0].message, "APP_NAME is required but not set")
        self.assertIsNone(report.findings[0].value)

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(self.specs, {**VALID_ENV, "UNKNOWN": "x"})
        self.assertEqual([(f.kind, f.key, f.value) for f in report.findings], [(EXTRA, "UNKNOWN", "'x'")])
        self.assertFalse(report.ok)

    def test_type_mismatches(self) -> None:
        env = {
            **VALID_ENV,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SERVICE_URL": "not a url",
        }
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT"), (TYPE_MISMATCH, "SERVICE_URL")],
        )
        self.assertEqual(report.findings[1].message, "PORT expected int, got 'eighty'")

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-12", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+3", "B": "off", "U": "https://example.invalid"},
        ):
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(specs, env).ok)

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        report = check_env_contract(self.specs, {**VALID_ENV, "SIGNING_MATERIAL": ""})
        self.assertEqual([(f.kind, f.key, f.value) for f in report.findings], [(TYPE_MISMATCH, "SIGNING_MATERIAL", MASK)])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        env = {"ZED": "1", "PORT": "x", "AAA": "2", "DEBUG": "true"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [f.kind for f in first.findings]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))
        self.assertEqual(
            first.format().splitlines()[0], "missing: APP_NAME is required but not set"
        )

    def test_non_string_env_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {**VALID_ENV, "PORT": 8080})


class SecretMaskingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(
            "SIGNING_MATERIAL=x # type: secret\n"
            "DB_PASSWORD=x # type: int\n"
            "PORT=1 # type: int\n"
        )

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_MATERIAL=x # type: secret\n")
        report = check_env_contract(specs, {"SIGNING_MATERIAL": ""})
        self.assertEqual(report.findings[0].message, f"SIGNING_MATERIAL expected secret, got {MASK}")

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        report = check_env_contract(self.specs, {"SIGNING_MATERIAL": "s", "DB_PASSWORD": raw, "PORT": "1"})
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn(raw, _diagnostics(report))

    def test_sensitive_extra_keys_are_masked(self) -> None:
        token = "ghp_" + "abcd" * 9
        aws_key = "AKIA" + "ABCD" * 4
        env = {
            "SIGNING_MATERIAL": "s",
            "DB_PASSWORD": "1",
            "PORT": "1",
            "GITHUB_TOKEN": token,
            "AWS_SECRET_ACCESS_KEY": aws_key,
            "STRIPE_APIKEY": "hunter2",
        }
        report = check_env_contract(self.specs, env)
        self.assertEqual({f.key for f in report.findings}, {"GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "STRIPE_APIKEY"})
        self.assertTrue(all(f.value == MASK for f in report.findings))
        text = _diagnostics(report)
        for raw in (token, aws_key, "hunter2"):
            self.assertNotIn(raw, text)

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "MYPASSWORD"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
