import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o6a_006 import (
    MASK,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_KEY= # type: secret
DB_PASSWORD=changeme
GREETING=hello#world
"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hi",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "GREETING"],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["SIGNING_KEY"].default, "")
        self.assertEqual(self.specs["GREETING"].default, "hello#world")

    def test_double_quote_escapes_and_hash_inside_quotes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\" # not a comment" # type: str\n')
        self.assertEqual(specs["MSG"].default, 'say "hi" # not a comment')

    def test_type_annotations(self) -> None:
        types = {key: spec.type for key, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "DB_PASSWORD": "str",
                "GREETING": "str",
            },
        )

    def test_optional_annotation(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["GREETING"].line, 8)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_line_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_text_after_quoted_value_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "after quoted value"):
            parse_env_example('A="x" y\n')

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)

    def test_spec_repr_hides_example_value(self) -> None:
        specs = parse_env_example("API_TOKEN=hunter2\n")
        self.assertNotIn("hunter2", repr(specs["API_TOKEN"]))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        result = check_env_contract(self.specs, VALID)
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())
        self.assertEqual(result.format_report(), "env contract OK")

    def test_optional_key_may_be_missing(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "SIGNING_KEY")}
        result = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in result.diagnostics],
            [("missing_key", "PORT"), ("missing_key", "SIGNING_KEY")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZEBRA="1", ALPHA="2")
        result = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in result.diagnostics],
            [("extra_key", "ALPHA"), ("extra_key", "ZEBRA")],
        )

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        result = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [str(d) for d in result.diagnostics],
            [
                "type_mismatch: DATABASE_URL: expected url, got 'localhost'",
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_type_validators_accept_valid_forms(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for n, b in (("-5", "YES"), ("+0", "off"), ("42", "1")):
            result = check_env_contract(specs, {"N": n, "B": b, "U": "https://example.com/x"})
            self.assertTrue(result.ok, result.format_report())

    def test_empty_secret_is_type_mismatch(self) -> None:
        result = check_env_contract(self.specs, dict(VALID, SIGNING_KEY=""))
        self.assertEqual([str(d) for d in result.diagnostics], [f"type_mismatch: SIGNING_KEY: expected secret, got {MASK}"])

    def test_diagnostics_are_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        reordered = dict(reversed(list(candidate.items())))
        first = check_env_contract(self.specs, candidate)
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            [(d.code, d.key) for d in first.diagnostics],
            [("missing_key", "APP_NAME"), ("extra_key", "EXTRA"), ("type_mismatch", "PORT")],
        )


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "APP_NAME"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = parse_env_example("SIGNING=x # type: secret\n")
        self.assertFalse(is_sensitive_name("SIGNING"))
        result = check_env_contract(specs, {"SIGNING": raw, "OTHER": raw})
        self.assertNotIn(raw, result.format_report())
        self.assertNotIn(raw, repr(result))
        empty = check_env_contract(specs, {"SIGNING": ""})
        self.assertEqual(empty.format_report(), f"type_mismatch: SIGNING: expected secret, got {MASK}")

    def test_sensitive_named_type_mismatch_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD=1 # type: int\nAUTH_URL=x # type: url\n")
        result = check_env_contract(specs, {"DB_PASSWORD": raw, "AUTH_URL": raw})
        report = result.format_report()
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(result))
        self.assertEqual(
            report.splitlines(),
            [
                f"type_mismatch: AUTH_URL: expected url, got {MASK}",
                f"type_mismatch: DB_PASSWORD: expected int, got {MASK}",
            ],
        )

    def test_extra_sensitive_key_value_not_reported(self) -> None:
        raw = "hunter2"
        result = check_env_contract(parse_env_example("PORT=1 # type: int\n"), {"PORT": "1", "STRAY_TOKEN": raw})
        self.assertEqual([(d.code, d.key) for d in result.diagnostics], [("extra_key", "STRAY_TOKEN")])
        self.assertNotIn(raw, result.format_report())

    def test_non_sensitive_value_shown(self) -> None:
        result = check_env_contract(parse_env_example("PORT=1 # type: int\n"), {"PORT": "abc"})
        self.assertIn("'abc'", result.format_report())


if __name__ == "__main__":
    unittest.main()
