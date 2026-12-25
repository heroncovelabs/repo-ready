import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o2_042 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="Repo Ready"  # shown in the UI
PORT=8080 # type: int
DEBUG='false'  # type: bool, optional
DATABASE_URL=postgres://localhost:5432/app  # type: url
SIGNING_SECRET=  # type: secret
DB_PASSWORD=changeme # type: int
HOMEPAGE=https://example.test/#top
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db:5432/app",
    "SIGNING_SECRET": "hunter2",
    "DB_PASSWORD": "1234",
    "HOMEPAGE": "anything",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}

    def test_parses_keys_in_order_and_skips_comments(self) -> None:
        names = [spec.name for spec in parse_env_example(EXAMPLE)]
        self.assertEqual(
            names,
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SECRET", "DB_PASSWORD", "HOMEPAGE"],
        )

    def test_quoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "Repo Ready")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        specs = parse_env_example('A="say \\"hi\\" # not a comment"\nB=\'a # b\'\n')
        self.assertEqual(specs[0].example, 'say "hi" # not a comment')
        self.assertEqual(specs[1].example, "a # b")

    def test_unquoted_value_keeps_hash_without_whitespace(self) -> None:
        self.assertEqual(self.specs["HOMEPAGE"].example, "https://example.test/#top")
        self.assertEqual(self.specs["PORT"].example, "8080")

    def test_type_annotations(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].type, "str")
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["SIGNING_SECRET"].type, "secret")
        self.assertEqual(self.specs["SIGNING_SECRET"].example, "")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_unknown_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_are_rejected_without_echoing_content(self) -> None:
        cases = {
            "not a pair hunter2": "expected KEY=VALUE",
            "1BAD=hunter2": "expected KEY=VALUE",
            'TOKEN="hunter2': "unterminated double-quoted",
            "TOKEN='hunter2": "unterminated single-quoted",
            'TOKEN="hunter2" trailing': "unexpected text",
            "A=1\nA=2": "duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, expected) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text("PORT=1 # type: int\n", encoding="utf-8")
            self.assertEqual(load_env_example(path), (EnvVarSpec("PORT", "int", True, "1", 1),))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "APP_NAME")}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual([f.key for f in report.by_kind(MISSING)], ["APP_NAME", "PORT"])
        self.assertEqual(report.findings[1].message, "PORT: required key is missing")

    def test_extra_keys_and_ignore_list(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2", PATH="/bin")
        report = check_env_contract(self.specs, candidate, ignore_extra=["PATH"])
        self.assertEqual([f.key for f in report.by_kind(EXTRA)], ["ALPHA", "ZETA"])

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SIGNING_SECRET="")
        report = check_env_contract(self.specs, candidate)
        mismatches = {f.key: f for f in report.by_kind(TYPE_MISMATCH)}
        self.assertEqual(sorted(mismatches), ["DATABASE_URL", "DEBUG", "PORT", "SIGNING_SECRET"])
        self.assertEqual(mismatches["PORT"].message, "PORT: expected int, got 'eighty'")
        self.assertEqual(mismatches["DEBUG"].expected_type, "bool")

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for number, flag, url in (("-3", "TRUE", "https://h"), ("+0", "off", "redis://cache:6379/0")):
            with self.subTest(number=number):
                self.assertTrue(check_env_contract(specs, {"N": number, "B": flag, "U": url}).ok)

    def test_findings_are_sorted_and_deterministic(self) -> None:
        candidate = {"PORT": "x", "EXTRA_B": "1", "EXTRA_A": "1"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(tuple(reversed(self.specs)), dict(reversed(candidate.items())))
        self.assertEqual(first, second)
        kinds = [f.kind for f in first.findings]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "AWS_ACCESS_KEY_ID", "SESSION_SALT", "KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY_COUNT", "DATABASE_HOST"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_and_sensitive_values_never_appear(self) -> None:
        raw_secret = "hunter2" + "-" + "x" * 8
        specs = parse_env_example(
            "WEBHOOK=x  # type: secret, url\n"
            "DB_PASSWORD=1  # type: int\n"
            "API_KEY=  # type: url\n"
            "PORT=1  # type: int\n"
        )
        candidate = {
            "WEBHOOK": "",
            "DB_PASSWORD": raw_secret,
            "API_KEY": raw_secret,
            "PORT": "not-a-number",
            "EXTRA_TOKEN": raw_secret,
        }
        report = check_env_contract(specs, candidate)
        output = "\n".join([report.render(), repr(report), str(report.to_dict())])
        self.assertNotIn(raw_secret, output)
        mismatches = {f.key: f for f in report.by_kind(TYPE_MISMATCH)}
        self.assertEqual(mismatches["DB_PASSWORD"].value, MASK)
        self.assertEqual(mismatches["API_KEY"].message, f"API_KEY: expected url, got {MASK}")
        self.assertEqual(mismatches["WEBHOOK"].value, MASK)
        self.assertEqual(mismatches["PORT"].value, "'not-a-number'")
        self.assertEqual([f.key for f in report.by_kind(EXTRA)], ["EXTRA_TOKEN"])

    def test_mask_does_not_reveal_length(self) -> None:
        specs = parse_env_example("SECRET_A=1 # type: int\nSECRET_B=1 # type: int\n")
        report = check_env_contract(specs, {"SECRET_A": "a", "SECRET_B": "b" * 40})
        self.assertEqual({f.value for f in report.findings}, {MASK})


if __name__ == "__main__":
    unittest.main()
