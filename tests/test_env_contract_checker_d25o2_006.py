import unittest

from repo_ready.env_contract_checker_d25o2_006 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export PORT=8080          # type: int
DEBUG=false               # type: bool, optional
API_URL="https://example.test/#frag"  # type: url
GREETING='hello # world'
API_TOKEN=                # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info#notacomment
"""

VALID_ENV = {
    "PORT": "9000",
    "DEBUG": "TRUE",
    "API_URL": "https://api.example.test",
    "GREETING": "hi",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter2",
    "LOG_LEVEL": "debug",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_types_quotes_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "API_URL", "GREETING", "API_TOKEN", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, 2, "8080"))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["API_URL"].default, "https://example.test/#frag")
        self.assertEqual(specs["GREETING"].default, "hello # world")
        self.assertEqual(specs["GREETING"].type, "str")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertEqual(specs["LOG_LEVEL"].default, "info#notacomment")

    def test_sensitivity_from_annotation_or_name(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["API_TOKEN"].sensitive)
        self.assertTrue(specs["DB_PASSWORD"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_default_not_in_repr(self) -> None:
        spec = parse_env_example("DB_PASSWORD=hunter2\n")["DB_PASSWORD"]
        self.assertNotIn("hunter2", repr(spec))

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NO_EQUALS\n": "line 1",
            "\n1BAD=x\n": "line 2",
            "A=1\nA=2\n": "duplicate",
            "A='open\n": "unterminated",
            "A='x' junk\n": "unexpected text",
            "A=1 # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "env contract: OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("missing", "API_TOKEN"), ("missing", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZZZ_FEATURE="on", AAA_MODE="fast")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("extra", "AAA_MODE"), ("extra", "ZZZ_FEATURE")],
        )
        self.assertIn("'fast'", report.findings[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV, PORT="80a", DEBUG="maybe", API_URL="not a url", API_TOKEN=""
        )
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                ("type_mismatch", "API_TOKEN"),
                ("type_mismatch", "API_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        messages = {f.key: f.message for f in report.findings}
        self.assertIn("expected int, got '80a'", messages["PORT"])
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("expected url", messages["API_URL"])
        self.assertIn("expected non-empty secret", messages["API_TOKEN"])

    def test_valid_type_variants(self) -> None:
        contract = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for n, b in (("-5", "off"), ("+12", "Yes"), (" 7 ", "0")):
            with self.subTest(n=n, b=b):
                env = {"N": n, "B": b, "U": "postgres://db.local:5432/app"}
                self.assertTrue(check_env_contract(contract, env).ok)

    def test_output_is_deterministic(self) -> None:
        env = {"ZED": "1", "PORT": "x", "ALPHA": "2"}
        first = check_env_contract(EXAMPLE, env).format()
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items())))).format()
        self.assertEqual(first, second)


class MaskingTests(unittest.TestCase):
    def test_secret_annotated_value_is_masked_in_type_error(self) -> None:
        report = check_env_contract("SERVICE_CERT=x # type: secret\n", {"SERVICE_CERT": ""})
        self.assertEqual(
            report.findings[0].message,
            f"SERVICE_CERT: expected non-empty secret, got {MASK!r}",
        )

    def test_sensitive_named_value_is_masked_in_type_error(self) -> None:
        raw = "hunter2"
        report = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": raw})
        self.assertFalse(report.ok)
        self.assertNotIn(raw, report.format())
        self.assertIn(repr(MASK), report.findings[0].message)

    def test_sensitive_extra_keys_are_masked(self) -> None:
        raw_token = "ghp" + "_" + "x9" * 10
        env = dict(VALID_ENV, GITHUB_TOKEN=raw_token, AWS_SECRET_ACCESS_KEY="hunter2")
        output = check_env_contract(EXAMPLE, env).format()
        self.assertNotIn(raw_token, output)
        self.assertNotIn("hunter2", output)
        self.assertEqual(output.count(repr(MASK)), 2)

    def test_secret_values_never_appear_in_any_finding(self) -> None:
        contract = "DB_PASSWORD=1 # type: int\nSIGNING_SECRET=x # type: url\n"
        env = {"DB_PASSWORD": "hunter2", "SIGNING_SECRET": "hunter2", "API_KEY": "hunter2"}
        report = check_env_contract(contract, env)
        self.assertEqual(len(report.findings), 3)
        self.assertNotIn("hunter2", report.format() + repr(report))

    def test_url_userinfo_is_masked(self) -> None:
        output = check_env_contract("", {"DATABASE_URL": "postgres://app:hunter2@db/app"}).format()
        self.assertNotIn("hunter2", output)
        self.assertIn("postgres://***@db/app", output)

    def test_helpers(self) -> None:
        for name in ("API_KEY", "db_password", "SESSION_COOKIE", "STRIPE_SECRET"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "LOG_LEVEL", "API_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))
        self.assertEqual(mask_value("hunter2", True), repr(MASK))
        self.assertEqual(mask_value("info", False), "'info'")


if __name__ == "__main__":
    unittest.main()
