import unittest

from repo_ready.env_contract_checker_d27o10c_016 import (
    MASK,
    EnvFinding,
    EnvSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export PORT=8080            # type: int
DEBUG="false"               # type: bool, optional
API_URL='https://api.example.test/v1#frag'  # type: url
SESSION_SIGNER=change-me    # type: secret
DB_PASSWORD=example         # the database password
GREETING="hello # not a comment"
EMPTY=
"""

VALID_ENV = {
    "PORT": "9000",
    "DEBUG": "true",
    "API_URL": "https://api.example.test",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "correct-horse",
    "GREETING": "hi",
    "EMPTY": "",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["PORT", "DEBUG", "API_URL", "SESSION_SIGNER", "DB_PASSWORD", "GREETING", "EMPTY"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "PORT": "int",
                "DEBUG": "bool",
                "API_URL": "url",
                "SESSION_SIGNER": "secret",
                "DB_PASSWORD": None,
                "GREETING": None,
                "EMPTY": None,
            },
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["API_URL"].example, "https://api.example.test/v1#frag")
        self.assertEqual(self.specs["GREETING"].example, "hello # not a comment")
        self.assertEqual(self.specs["EMPTY"].example, "")

    def test_unquoted_hash_without_space_is_value(self) -> None:
        specs = parse_env_example("CHANNEL=chat#general\nBLANK=   # type: secret\n")
        self.assertEqual(specs["CHANNEL"].example, "chat#general")
        self.assertEqual(specs["BLANK"].example, "")
        self.assertEqual(specs["BLANK"].type, "secret")

    def test_optional_and_line_numbers(self) -> None:
        self.assertTrue(self.specs["PORT"].required)
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertEqual(self.specs["PORT"].line, 2)

    def test_sensitive_flags(self) -> None:
        self.assertTrue(self.specs["SESSION_SIGNER"].sensitive)
        self.assertTrue(self.specs["DB_PASSWORD"].sensitive)
        self.assertFalse(self.specs["PORT"].sensitive)

    def test_spec_repr_hides_example_value(self) -> None:
        self.assertNotIn("change-me", repr(self.specs["SESSION_SIGNER"]))

    def test_errors(self) -> None:
        cases = {
            "NO_EQUALS\n": "expected KEY=VALUE",
            "1BAD=x\n": "invalid key name",
            "A=1\nA=2\n": "duplicate key",
            "A=1  # type: float\n": "unknown type",
            "A='unterminated\n": "unterminated",
            "A='x' trailing\n": "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_error_message_does_not_echo_line(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("not a valid hunter2 line\n")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))


class SensitiveNameTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "GITHUB_TOKEN", "db_password", "CLIENT_SECRET", "STRIPEKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_plain_names(self) -> None:
        for name in ("PORT", "DEBUG", "API_URL", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertTrue(format_findings([]).startswith("OK"))

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [EnvFinding("PORT", "missing", "PORT: required key is missing")],
        )

    def test_extra_key_reported_without_value(self) -> None:
        env = dict(VALID_ENV, UNDOCUMENTED="visible-value")
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.key, f.kind) for f in findings], [("UNDOCUMENTED", "extra")])
        self.assertNotIn("visible-value", format_findings(findings))

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", API_URL="not-a-url")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [("API_URL", "type_mismatch"), ("DEBUG", "type_mismatch"), ("PORT", "type_mismatch")],
        )
        report = format_findings(findings)
        self.assertIn("'eighty'", report)
        self.assertIn("expected an integer", report)

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-42", "B": "YES", "U": "postgres://db.local:5432/app"},
            {"N": "+7", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_empty_secret_is_mismatch(self) -> None:
        env = dict(VALID_ENV, SESSION_SIGNER="")
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.key, f.kind) for f in findings], [("SESSION_SIGNER", "type_mismatch")])

    def test_findings_sorted_deterministically(self) -> None:
        env = {"ZZZ": "1", "AAA": "2", "PORT": "x"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))

    def test_non_string_values_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID_ENV, PORT=8080))


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_named_value_masked_in_type_error(self) -> None:
        raw = "sk_" + "live" + "_notreal" * 3
        specs = parse_env_example("AUTH_TOKEN_TTL=60  # type: int\n")
        findings = check_env_contract(specs, {"AUTH_TOKEN_TTL": raw})
        self.assertEqual(len(findings), 1)
        report = format_findings(findings)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(findings))
        self.assertIn(MASK, report)

    def test_secret_annotated_value_masked(self) -> None:
        specs = {"SIGNER": EnvSpec("SIGNER", type="secret")}
        findings = check_env_contract(specs, {"SIGNER": ""})
        self.assertIn(MASK, findings[0].message)

    def test_no_raw_value_in_full_report(self) -> None:
        specs = parse_env_example(EXAMPLE + "PASSWORD_ROTATION_DAYS=30  # type: int\n")
        env = dict(
            VALID_ENV,
            PASSWORD_ROTATION_DAYS="hunter2",
            EXTRA_API_KEY="hunter3",
        )
        del env["PORT"]
        report = format_findings(check_env_contract(specs, env))
        for raw in ("hunter2", "hunter3", "correct-horse", "change-me"):
            self.assertNotIn(raw, report)
        self.assertIn("[missing] PORT", report)
        self.assertIn("[extra] EXTRA_API_KEY", report)
        self.assertIn(f"PASSWORD_ROTATION_DAYS: expected an integer (type: int), got {MASK}", report)


if __name__ == "__main__":
    unittest.main()
