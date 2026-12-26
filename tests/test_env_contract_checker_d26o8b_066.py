import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d26o8b_066 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_report,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name

PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_SIGNER= # type: secret
LOG_LEVEL=info # optional
"""

SECRET_VALUE = "hunter2"


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_in_file_order_with_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["PORT"].line, 4)

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].example, "demo app")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(specs["SESSION_SIGNER"].example, "")

    def test_hash_inside_quotes_is_not_a_comment(self) -> None:
        specs = parse_env_example(
            'A="x # y" # type: secret\nB=\'p#q\'\nC=r#s\nD="say \\"hi\\"\\n"\n'
        )
        self.assertEqual(specs["A"].example, "x # y")
        self.assertEqual(specs["A"].type, "secret")
        self.assertEqual(specs["B"].example, "p#q")
        self.assertEqual(specs["C"].example, "r#s")
        self.assertEqual(specs["D"].example, 'say "hi"\n')

    def test_optional_annotation(self) -> None:
        specs = parse_env_example("A=1 # type: int, optional\nB=2 # type: int\n")
        self.assertFalse(specs["A"].required)
        self.assertEqual(specs["A"].type, "int")
        self.assertTrue(specs["B"].required)

    def test_spec_repr_hides_example_value(self) -> None:
        specs = parse_env_example(f"API_TOKEN={SECRET_VALUE} # type: secret\n")
        self.assertNotIn(SECRET_VALUE, repr(specs))

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("A=1 # type: float\n")

    def test_rejects_duplicate_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_line_error_does_not_echo_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example(f"{SECRET_VALUE}\n")
        self.assertIn("line 1", str(ctx.exception))
        self.assertNotIn(SECRET_VALUE, str(ctx.exception))

    def test_rejects_unterminated_quote_and_trailing_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example("A='x' y\n")

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)
        self.valid = {
            "APP_NAME": "demo",
            "PORT": "8000",
            "DEBUG": "Yes",
            "DATABASE_URL": "https://db.example.com:5432/app",
            "SESSION_SIGNER": SECRET_VALUE,
        }

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, self.valid), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_optional_key_may_be_present(self) -> None:
        env = dict(self.valid, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(self.valid)
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                EnvFinding("missing", "APP_NAME", "APP_NAME: required key is missing"),
                EnvFinding("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(self.valid, ZETA="1", ALPHA="2")
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [("extra", "ALPHA"), ("extra", "ZETA")])

    def test_type_mismatches(self) -> None:
        env = dict(
            self.valid, PORT="80a", DEBUG="maybe", DATABASE_URL="not a url", SESSION_SIGNER=""
        )
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_SIGNER"),
            ],
        )
        self.assertIn("PORT: expected int, got '80a'", format_report(findings))
        self.assertIn(f"SESSION_SIGNER: expected secret, got '{MASK}'", format_report(findings))

    def test_accepts_valid_type_variants(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\n")
        for env in ({"N": "-12", "B": "OFF"}, {"N": "+3", "B": "1"}, {"N": "7", "B": "true"}):
            self.assertEqual(check_env_contract(specs, env), [])

    def test_output_is_deterministic(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "DEBUG": "nope"}
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(
            check_env_contract(self.specs, env), check_env_contract(self.specs, reversed_env)
        )


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "GITHUB_TOKEN", "CLIENT_SECRET", "DBPASSWORD", "AUTH"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY", "DEBUG", "DATABASE_URL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value(self) -> None:
        specs = parse_env_example("SIGNER=x # type: secret\nPORT=1 # type: int\n")
        self.assertEqual(mask_value("SIGNER", SECRET_VALUE, specs["SIGNER"]), MASK)
        self.assertEqual(mask_value("DB_PASSWORD", SECRET_VALUE), MASK)
        self.assertEqual(mask_value("PORT", "1", specs["PORT"]), "1")

    def test_secret_annotated_value_never_appears(self) -> None:
        specs = parse_env_example("SIGNER=x # type: secret\n")
        findings = check_env_contract(specs, {"SIGNER": ""})
        self.assertEqual(findings[0].message, f"SIGNER: expected secret, got '{MASK}'")

    def test_sensitive_named_values_never_appear(self) -> None:
        specs = parse_env_example("DB_PASSWORD=0 # type: int\nAPI_URL=x # type: url\n")
        env = {"DB_PASSWORD": SECRET_VALUE, "API_URL": "not-a-url", "STRIPE_KEY": SECRET_VALUE}
        findings = check_env_contract(specs, env)
        report = format_report(findings)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("type_mismatch", "API_URL"), ("type_mismatch", "DB_PASSWORD"), ("extra", "STRIPE_KEY")],
        )
        self.assertIn("API_URL: expected url, got 'not-a-url'", report)
        self.assertIn(f"DB_PASSWORD: expected int, got '{MASK}'", report)
        self.assertNotIn(SECRET_VALUE, report)
        for finding in findings:
            self.assertNotIn(SECRET_VALUE, repr(finding))


if __name__ == "__main__":
    unittest.main()
