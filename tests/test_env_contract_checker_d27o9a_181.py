import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d27o9a_181 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name

PORT=8080  # type: int
DEBUG=false # type: bool
SITE_URL='https://example.test/#home'  # type: url
SESSION_SIGNING=changeme # type: secret
DB_PASSWORD=
WORKERS=4 # type: int?
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SITE_URL": "https://example.test",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SIGNING", "DB_PASSWORD", "WORKERS"],
        )
        self.assertEqual(entries["APP_NAME"].default, "demo app")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["SITE_URL"].default, "https://example.test/#home")
        self.assertEqual(entries["SITE_URL"].type, "url")
        self.assertEqual(entries["SESSION_SIGNING"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].default, "")
        self.assertTrue(entries["PORT"].required)
        self.assertFalse(entries["WORKERS"].required)
        self.assertEqual(entries["PORT"].line, 4)

    def test_double_quote_escapes_and_hash_in_value(self) -> None:
        entries = parse_env_example('A="say \\"hi\\" # not a comment"\nB=x#y\n')
        self.assertEqual(entries["A"].default, 'say "hi" # not a comment')
        self.assertEqual(entries["B"].default, "x#y")

    def test_entry_repr_hides_default(self) -> None:
        entry = parse_env_example("SESSION_SIGNING=hunter2 # type: secret\n")["SESSION_SIGNING"]
        self.assertNotIn("hunter2", repr(entry))

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOT A LINE\n": "line 1",
            "A=1\nA=2\n": "duplicate",
            "A=1 # type: float\n": "unknown type",
            'A="open\n': "unterminated",
            "A='open\n": "unterminated",
            'A="x" trailing\n': "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.contract, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract satisfied")

    def test_optional_key_may_be_set_or_absent(self) -> None:
        self.assertTrue(check_env_contract(self.contract, {**VALID, "WORKERS": "8"}).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in {"PORT", "DEBUG"}}
        report = check_env_contract(self.contract, candidate)
        self.assertFalse(report.ok)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(MISSING, "DEBUG"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(self.contract, {**VALID, "ZETA": "1", "ALPHA": "two"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertEqual(report.findings[0].value, "'two'")

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SITE_URL": "not a url",
            "SESSION_SIGNING": "",
            "WORKERS": "1.5",
        }
        report = check_env_contract(self.contract, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNING"),
                (TYPE_MISMATCH, "SITE_URL"),
                (TYPE_MISMATCH, "WORKERS"),
            ],
        )
        port = next(f for f in report.findings if f.key == "PORT")
        self.assertEqual(port.message, "key 'PORT' expects type int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        contract = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for candidate in (
            {"N": "-12", "B": "TRUE", "U": "postgres://db.internal:5432/app"},
            {"N": "+3", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(candidate=candidate):
                self.assertTrue(check_env_contract(contract, candidate).ok)

    def test_findings_are_ordered_deterministically(self) -> None:
        candidate = {"EXTRA_B": "1", "PORT": "x", "EXTRA_A": "2"}
        first = check_env_contract(self.contract, candidate)
        second = check_env_contract(self.contract, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        kinds = [f.kind for f in first.findings]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_appear_in_diagnostics(self) -> None:
        contract = parse_env_example(
            "SESSION_SIGNING=x # type: secret\n"
            "API_KEY=x # type: int\n"
            "DB_PASSWORD=x # type: url\n"
        )
        raw_values = ["hunter" + str(n) for n in range(2, 6)]
        candidate = {
            "SESSION_SIGNING": "",
            "API_KEY": raw_values[0],
            "DB_PASSWORD": raw_values[1],
            "STRIPE_SECRET": raw_values[2],
            "AUTH_TOKEN": raw_values[3],
        }
        report = check_env_contract(contract, candidate)
        self.assertEqual(len(report.findings), 5)
        rendered = report.format() + repr(report) + repr(report.to_dict())
        for raw in raw_values:
            self.assertNotIn(raw, rendered)
        for finding in report.findings:
            self.assertEqual(finding.value, MASK)
            if finding.kind == TYPE_MISMATCH:
                self.assertIn(MASK, finding.message)

    def test_non_sensitive_values_are_shown(self) -> None:
        contract = parse_env_example("PORT=1 # type: int\n")
        report = check_env_contract(contract, {"PORT": "abc"})
        self.assertIn("'abc'", report.format())


if __name__ == "__main__":
    unittest.main()
