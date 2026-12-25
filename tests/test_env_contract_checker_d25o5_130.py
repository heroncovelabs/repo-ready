import unittest

from repo_ready.env_contract_checker_d25o5_130 import (
    MASK,
    EnvDiagnostic,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_KEY= # type: secret
HOMEPAGE=http://example.test/#top
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_KEY": "hunter2",
    "HOMEPAGE": "https://example.test/",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY", "HOMEPAGE", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", "demo app", True, 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["SESSION_KEY"].type, "secret")
        self.assertEqual(specs["SESSION_KEY"].default, "")
        self.assertEqual(specs["HOMEPAGE"].default, "http://example.test/#top")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_double_quoted_escapes_and_hash_inside_quotes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\" # not a comment" # type: secret\n')
        self.assertEqual(specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(specs["GREETING"].type, "secret")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("PATTERN='a\\nb' # type: int, optional\n")
        self.assertEqual(specs["PATTERN"].default, "a\\nb")
        self.assertEqual(specs["PATTERN"].type, "int")
        self.assertFalse(specs["PATTERN"].required)

    def test_rejects_malformed_input(self) -> None:
        for text in (
            "NOT_AN_ASSIGNMENT\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            "A=1 # type: float\n",
            'A="unterminated\n',
            "A='unterminated\n",
            'A="x" trailing\n',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class TestValidate(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_optional_key_may_be_present(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": "debug"}), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            diagnostics,
            [
                EnvDiagnostic("missing", "APP_NAME", "APP_NAME is required but not set"),
                EnvDiagnostic("missing", "PORT", "PORT is required but not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "ZONE": "eu", "COLOR": "blue"})
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("extra", "COLOR"), ("extra", "ZONE")])
        self.assertIn("'blue'", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
            "SESSION_KEY": "",
        }
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_KEY"),
            ],
        )
        self.assertIn("'eighty'", diagnostics[2].message)
        self.assertIn("integer", diagnostics[2].message)

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\n")
        for n, b in (("-3", "YES"), ("+12", "off"), ("0", "1")):
            with self.subTest(n=n, b=b):
                self.assertEqual(validate_env(specs, {"N": n, "B": b}), [])

    def test_output_is_deterministic_and_sorted(self) -> None:
        candidate = {"ZZ": "1", "PORT": "x", "AA": "2"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first, key=lambda d: (d.key, d.kind)))

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 9000})


class TestMasking(unittest.TestCase):
    def test_secret_annotation_marks_value_sensitive(self) -> None:
        specs = parse_env_example("OPAQUE=x # type: secret\nPLAIN=x\n")
        self.assertTrue(specs["OPAQUE"].sensitive)
        self.assertFalse(specs["PLAIN"].sensitive)

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        raw = " \t "
        specs = parse_env_example("OPAQUE=x # type: secret\n")
        diagnostics = validate_env(specs, {"OPAQUE": raw})
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("type_mismatch", "OPAQUE")])
        self.assertNotIn(repr(raw), diagnostics[0].message)
        self.assertIn(repr(MASK), diagnostics[0].message)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(len(diagnostics), 1)
        self.assertNotIn(raw, diagnostics[0].message)
        self.assertNotIn(raw, format_report(diagnostics))
        self.assertIn(MASK, diagnostics[0].message)

    def test_sensitive_named_extra_key_is_masked(self) -> None:
        raw = "tok-" + "abcd" * 4
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "GITHUB_TOKEN": raw, "API_KEY": raw})
        report = format_report(diagnostics)
        self.assertEqual([d.key for d in diagnostics], ["API_KEY", "GITHUB_TOKEN"])
        self.assertNotIn(raw, report)
        self.assertEqual(report.count(MASK), 2)

    def test_url_password_is_masked(self) -> None:
        raw_password = "hunter2"
        url = f"postgres://admin:{raw_password}@db.internal/app"
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "REPLICA_URL": url})
        self.assertNotIn(raw_password, format_report(diagnostics))
        self.assertIn(f"postgres://admin:{MASK}@db.internal/app", diagnostics[0].message)

    def test_sensitive_names(self) -> None:
        for name in ("SECRET_KEY", "db_password", "AUTH_HEADER", "AWS_ACCESS_KEY_ID", "STRIPE_API_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("plain", False), "plain")
        self.assertEqual(mask_value("https://u:p@h/x", False), f"https://u:{MASK}@h/x")


if __name__ == "__main__":
    unittest.main()
