import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d27o9a_142 import (
    MASK,
    Diagnostic,
    check_env_contract,
    format_report,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME=demo
PORT=8080            # type: int
DEBUG="false"        # type: bool, optional
DATABASE_URL='postgres://localhost/db'  # type: url
API_TOKEN=           # type: secret
DB_PASSWORD=changeme
GREETING="hello # not a comment"
"""

SECRET_VALUE = "hunter2"
PASSWORD_VALUE = "s3cr" + "et-pass"


def valid_candidate() -> dict:
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "true",
        "DATABASE_URL": "https://db.example.com:5432/app",
        "API_TOKEN": SECRET_VALUE,
        "DB_PASSWORD": PASSWORD_VALUE,
        "GREETING": "hi",
    }


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD", "GREETING"],
        )

    def test_defaults_unquoted_and_quoted(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["API_TOKEN"].default, "")
        self.assertEqual(self.specs["GREETING"].default, "hello # not a comment")

    def test_type_annotations(self) -> None:
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["API_TOKEN"].type, "secret")
        self.assertIsNone(self.specs["APP_NAME"].type)

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_double_quoted_escapes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\"\\n"\n')
        self.assertEqual(specs["MSG"].default, 'say "hi"\n')

    def test_hash_handling_in_unquoted_values(self) -> None:
        specs = parse_env_example("COLOR=#fff\nANCHOR=page#top # type: url\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["ANCHOR"].default, "page#top")
        self.assertEqual(specs["ANCHOR"].type, "url")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: expected KEY=value"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('A="x" y\n')

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, valid_candidate()), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = valid_candidate()
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = valid_candidate()
        del candidate["PORT"]
        del candidate["API_TOKEN"]
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("missing", "API_TOKEN"), ("missing", "PORT")])
        self.assertIn("line 3", diagnostics[1].message)

    def test_extra_undocumented_keys(self) -> None:
        candidate = valid_candidate()
        candidate["ZETA"] = "1"
        candidate["ALPHA"] = "2"
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("extra", "ALPHA"), ("extra", "ZETA")])

    def test_type_mismatches(self) -> None:
        candidate = valid_candidate()
        candidate.update(PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", API_TOKEN="")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [
                ("type_mismatch", "API_TOKEN"),
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        by_key = {d.key: d.message for d in diagnostics}
        self.assertEqual(by_key["PORT"], "expected int, got 'eighty'")
        self.assertIn("expected bool", by_key["DEBUG"])
        self.assertIn("expected url", by_key["DATABASE_URL"])

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for number in ("0", "-12", "+7"):
            for flag in ("TRUE", "no", "On", "0"):
                self.assertEqual(check_env_contract(specs, {"N": number, "B": flag}), [])

    def test_output_is_deterministic_and_sorted(self) -> None:
        candidate = valid_candidate()
        del candidate["PORT"]
        candidate["EXTRA"] = "x"
        candidate["APP_NAME"] = "ok"
        first = check_env_contract(self.specs, candidate)
        reversed_candidate = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(self.specs, reversed_candidate))
        self.assertEqual([d.key for d in first], ["EXTRA", "PORT"])

    def test_format_report(self) -> None:
        diagnostics = [Diagnostic("extra", "X", "key is not documented in .env.example")]
        self.assertEqual(format_report(diagnostics), "extra: X: key is not documented in .env.example")


class MaskingTests(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "AUTHOR"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING=  # type: secret\n")
        self.assertEqual(check_env_contract(specs, {"SIGNING": SECRET_VALUE}), [])
        diagnostics = check_env_contract(specs, {"SIGNING": ""})
        self.assertEqual(diagnostics[0].message, f"expected non-empty secret, got {MASK}")

    def test_sensitive_named_value_is_masked_in_type_errors(self) -> None:
        specs = parse_env_example("DB_PASSWORD=  # type: int\nSERVICE_URL= # type: url\n")
        raw_url = "not-a-url-" + SECRET_VALUE
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": PASSWORD_VALUE, "SERVICE_URL": raw_url})
        by_key = {d.key: d.message for d in diagnostics}
        self.assertEqual(by_key["DB_PASSWORD"], f"expected int, got {MASK}")
        self.assertIn(raw_url, by_key["SERVICE_URL"])

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        specs = parse_env_example(EXAMPLE + "SESSION_KEY= # type: url\nSHARED= # type: secret\n")
        candidate = {
            "PORT": "x",
            "API_TOKEN": "",
            "DB_PASSWORD": PASSWORD_VALUE,
            "SESSION_KEY": SECRET_VALUE,
            "UPSTREAM_TOKEN": SECRET_VALUE + "-extra",
            "SHARED": "",
        }
        report = format_report(check_env_contract(specs, candidate))
        self.assertNotIn(SECRET_VALUE, report)
        self.assertNotIn(PASSWORD_VALUE, report)
        self.assertIn(f"SESSION_KEY: expected url with scheme and host, got {MASK}", report)
        self.assertIn(f"API_TOKEN: expected non-empty secret, got {MASK}", report)
        self.assertIn("extra: UPSTREAM_TOKEN", report)


if __name__ == "__main__":
    unittest.main()
