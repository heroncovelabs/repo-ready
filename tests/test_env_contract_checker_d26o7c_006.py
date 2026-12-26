import json
import unittest

from repo_ready.env_contract_checker_d26o7c_006 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration

export APP_NAME="Repo # Ready"   # shown in the UI
PORT=8000  # type: int
DEBUG='false' # type: bool?
DATABASE_URL=postgres://localhost:5432/app # type: url
SIGNING_SALT=changeme # type: secret
DB_PASSWORD=example
TIMEOUT= # type: int?
"""

VALID = {
    "APP_NAME": "Repo Ready",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.internal:5432/app",
    "SIGNING_SALT": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "DB_PASSWORD", "TIMEOUT"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "Repo # Ready", 3))
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, "8000", 4))
        self.assertEqual(specs["DEBUG"], EnvVarSpec("DEBUG", "bool", False, "false", 5))
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(specs["SIGNING_SALT"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].type, "str")
        self.assertEqual(specs["TIMEOUT"], EnvVarSpec("TIMEOUT", "int", False, "", 9))

    def test_double_quoted_escapes_and_unquoted_hash(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=abc#def # type: str\n')
        self.assertEqual(specs["A"].default, 'say "hi"\n')
        self.assertEqual(specs["B"].default, "abc#def")

    def test_spec_repr_hides_default(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))

    def test_malformed_input_raises_without_value(self) -> None:
        cases = {
            "JUST_A_WORD\n": "expected KEY=value",
            "1BAD=x\n": "expected KEY=value",
            "A=1\nA=2\n": "duplicate key",
            'A="hunter2\n': "unterminated double-quoted",
            "A='hunter2\n": "unterminated single-quoted",
            'A="x" hunter2\n': "unexpected text",
            "A=1 # type: float\n": "unknown type",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_issues(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.format(), "ok")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_optional_keys_may_be_absent_or_empty(self) -> None:
        candidate = dict(VALID, TIMEOUT="")
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(i.kind, i.key) for i in report.issues], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertIsNone(report.issues[0].value)
        self.assertEqual(report.issues[1].message, "required int key is not set")

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, ZONE="eu-west"))
        self.assertEqual(len(report.issues), 1)
        issue = report.issues[0]
        self.assertEqual((issue.kind, issue.key, issue.value), (EXTRA_KEY, "ZONE", "'eu-west'"))

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", TIMEOUT="1.5")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(i.kind, i.key, i.message) for i in report.issues],
            [
                (TYPE_MISMATCH, "DATABASE_URL", "expected url, got 'localhost'"),
                (TYPE_MISMATCH, "DEBUG", "expected bool, got 'maybe'"),
                (TYPE_MISMATCH, "PORT", "expected int, got 'eighty'"),
                (TYPE_MISMATCH, "TIMEOUT", "expected int, got '1.5'"),
            ],
        )

    def test_accepted_type_spellings(self) -> None:
        for port, debug in (("-1", "YES"), (" 42 ", "off"), ("+7", "0")):
            with self.subTest(port=port, debug=debug):
                self.assertTrue(check_env_contract(EXAMPLE, dict(VALID, PORT=port, DEBUG=debug)).ok)

    def test_empty_required_secret_is_a_mismatch(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, SIGNING_SALT=""))
        self.assertEqual([(i.kind, i.key, i.value) for i in report.issues], [(TYPE_MISMATCH, "SIGNING_SALT", MASK)])

    def test_issues_sorted_deterministically(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA_B="1", EXTRA_A="2")
        del candidate["APP_NAME"]
        reordered = dict(reversed(list(candidate.items())))
        first = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(first, check_env_contract(EXAMPLE, reordered))
        self.assertEqual(
            [(i.kind, i.key) for i in first.issues],
            [(MISSING_KEY, "APP_NAME"), (EXTRA_KEY, "EXTRA_A"), (EXTRA_KEY, "EXTRA_B"), (TYPE_MISMATCH, "PORT")],
        )

    def test_non_string_candidate_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "APP_NAME", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_raw_secret_values_never_appear_in_diagnostics(self) -> None:
        raw_values = {
            "DB_PASSWORD": "hunter2",
            "STRIPE_API_KEY": "hunter3",
            "SESSION_COOKIE": "hunter4",
        }
        example = "DB_PASSWORD=changeme # type: int\nSTRIPE_API_KEY=changeme # type: url\n"
        report = check_env_contract(example, raw_values)
        self.assertEqual(
            [(i.kind, i.key, i.value) for i in report.issues],
            [
                (EXTRA_KEY, "SESSION_COOKIE", MASK),
                (TYPE_MISMATCH, "DB_PASSWORD", MASK),
                (TYPE_MISMATCH, "STRIPE_API_KEY", MASK),
            ],
        )
        output = report.format() + json.dumps(report.to_dict()) + repr(report)
        for raw in raw_values.values():
            self.assertNotIn(raw, output)
        self.assertIn(MASK, output)

    def test_secret_annotated_value_masked_even_with_plain_name(self) -> None:
        report = check_env_contract("BLOB=x # type: secret\n", {"BLOB": ""})
        self.assertEqual(report.issues[0].message, f"expected secret, got {MASK}")

    def test_non_sensitive_values_are_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", report.format())


if __name__ == "__main__":
    unittest.main()
