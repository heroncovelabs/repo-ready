import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o1_074 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    display_value,
    is_sensitive_name,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080 # type: int
DEBUG=false  # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SIGNING_SALT=  # type: secret
API_TOKEN=changeme
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "TRUE",
    "DATABASE_URL": "https://db.internal:5432/app",
    "SIGNING_SALT": "hunter2",
    "API_TOKEN": "hunter3",
}


def codes(report):
    return [(f.code, f.key) for f in report.findings]


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "API_TOKEN", "LOG_LEVEL"],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo app")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["SIGNING_SALT"].example, "")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SIGNING_SALT"], "secret")
        self.assertEqual(types["APP_NAME"], "str")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_hash_inside_quotes_and_escapes(self) -> None:
        specs = parse_env_example('A="x # y\\n\\"z\\""\nB=\'raw\\n\'\nC=a#b\n')
        self.assertEqual(specs["A"].example, 'x # y\n"z"')
        self.assertEqual(specs["B"].example, "raw\\n")
        self.assertEqual(specs["C"].example, "a#b")

    def test_parse_errors(self) -> None:
        for text in ("NOT A LINE", "1BAD=x", "A=1\nA=2", 'A="open', "A=1 # type: float", 'A="x" junk'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_parse_error_does_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('DB_PASSWORD="hunter2')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_parse_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), self.specs)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "env contract: OK")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(codes(report), [("missing_key", "PORT")])

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID)
        self.assertTrue(check_env_contract(self.specs, VALID).ok)

    def test_extra_key(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "UNKNOWN": "1"})
        self.assertEqual(codes(report), [("extra_key", "UNKNOWN")])
        self.assertEqual(report.findings[0].value, "'1'")
        self.assertTrue(check_env_contract(self.specs, {**VALID, "UNKNOWN": "1"}, allow_extra=True).ok)

    def test_type_mismatches(self) -> None:
        candidate = {**VALID, "PORT": "80a", "DEBUG": "maybe", "DATABASE_URL": "localhost", "SIGNING_SALT": ""}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            codes(report),
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_SALT"),
            ],
        )
        self.assertIn("expected int, got '80a'", report.render())

    def test_valid_type_variants(self) -> None:
        specs = {
            "N": EnvVarSpec("N", "", "int"),
            "B": EnvVarSpec("B", "", "bool"),
            "U": EnvVarSpec("U", "", "url"),
        }
        for n, b in (("-5", "on"), ("+7", "No"), ("0", "1")):
            with self.subTest(n=n, b=b):
                self.assertTrue(check_env_contract(specs, {"N": n, "B": b, "U": "http://h"}).ok)

    def test_findings_are_deterministic_and_sorted(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(self.specs, candidate).to_dict()
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items())))).to_dict()
        self.assertEqual(first, second)
        keys = [f["key"] for f in first["findings"]]
        self.assertEqual(keys, sorted(keys))


class TestMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def assert_hidden(self, report, *raw_values: str) -> None:
        outputs = [report.render(), json.dumps(report.to_dict()), repr(report)]
        for raw in raw_values:
            for output in outputs:
                self.assertNotIn(raw, output)

    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH", "private_key"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY", "KEYBOARD_LAYOUT", "PASSAGE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("WEBHOOK=  # type: secret\n")
        self.assertFalse(is_sensitive_name("WEBHOOK"))
        self.assertTrue(specs["WEBHOOK"].sensitive)
        report = check_env_contract(specs, {"WEBHOOK": ""})
        self.assertEqual(codes(report), [("type_mismatch", "WEBHOOK")])
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn("''", report.render())

    def test_sensitive_url_type_error_is_masked(self) -> None:
        specs = {"TOKEN_URL": EnvVarSpec("TOKEN_URL", "", "url")}
        report = check_env_contract(specs, {"TOKEN_URL": "hunter2-raw"})
        self.assertEqual(report.findings[0].value, MASK)
        self.assert_hidden(report, "hunter2-raw")

    def test_sensitive_name_type_error_is_masked(self) -> None:
        specs = {"MAX_SESSION": EnvVarSpec("MAX_SESSION", "", "int")}
        report = check_env_contract(specs, {"MAX_SESSION": "hunter2"})
        self.assertIn(MASK, report.render())
        self.assert_hidden(report, "hunter2")

    def test_extra_sensitive_key_is_masked(self) -> None:
        fake_key = "AKIA" + "ABCD" * 4
        report = check_env_contract(self.specs, {**VALID, "AWS_SECRET_ACCESS_KEY": fake_key, "STRIPE_KEY": "hunter2"})
        self.assertEqual(codes(report), [("extra_key", "AWS_SECRET_ACCESS_KEY"), ("extra_key", "STRIPE_KEY")])
        self.assertTrue(all(f.value == MASK for f in report.findings))
        self.assert_hidden(report, fake_key, "hunter2")

    def test_valid_secrets_never_appear(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "PORT": "nope"})
        self.assert_hidden(report, "hunter2", "hunter3")

    def test_url_credentials_are_masked(self) -> None:
        specs = {"DATABASE_URL": EnvVarSpec("DATABASE_URL", "", "int")}
        report = check_env_contract(specs, {"DATABASE_URL": "postgres://admin:hunter2@db/app"})
        self.assertIn(f"admin:{MASK}@db", report.render())
        self.assert_hidden(report, "hunter2")

    def test_display_value(self) -> None:
        self.assertEqual(display_value("hunter2", True), MASK)
        self.assertEqual(display_value("plain", False), "'plain'")


if __name__ == "__main__":
    unittest.main()
