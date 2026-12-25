import json
import unittest

from repo_ready.env_contract_checker_d25o1_098 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
SITE_URL='https://example.com/#top'  # type: url
SESSION_SIGNER="change-me"  # type: secret
DB_PASSWORD=  # sensitive by name
LOG_LEVEL=info  # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "SITE_URL": "https://example.org",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
}


def keys(report, kind):
    return [item.key for item in report.by_kind(kind)]


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SIGNER", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "str", True, 2, "demo"))
        self.assertEqual((entries["PORT"].type, entries["PORT"].example), ("int", "8080"))
        self.assertEqual((entries["DEBUG"].type, entries["DEBUG"].example), ("bool", "false"))
        self.assertEqual(entries["SITE_URL"].example, "https://example.com/#top")
        self.assertEqual(entries["SITE_URL"].type, "url")
        self.assertEqual(entries["SESSION_SIGNER"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].example, "")
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertTrue(entries["PORT"].required)

    def test_double_quoted_escapes_and_hash_in_unquoted_value(self) -> None:
        entries = parse_env_example('A="say \\"hi\\"\\n" # x\nB=a#b\nC=#only comment\n')
        self.assertEqual([entry.example for entry in entries], ['say "hi"\n', "a#b", ""])

    def test_malformed_lines_raise_without_values(self) -> None:
        cases = {
            "NO_EQUALS\n": "expected KEY=VALUE",
            "1BAD=x\n": "invalid key",
            'A="open\n': "unterminated double-quoted",
            "A='open\n": "unterminated single-quoted",
            "A='x' trailing\n": "unexpected text",
            "A=1 # type: float\n": "unknown type",
            "A=1\nA=2\n": "line 2: duplicate key",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_secret_example_hidden_from_repr(self) -> None:
        (entry,) = parse_env_example("API_TOKEN=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(entry))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "ok")

    def test_accepts_parsed_entries(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "APP_NAME")}
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(keys(report, MISSING_KEY), ["APP_NAME", "PORT"])
        self.assertEqual(report.diagnostics[0].message, "required key APP_NAME is not set")

    def test_optional_key_may_be_absent_but_is_validated(self) -> None:
        report = check_env_contract("RETRIES=3  # type: int, optional\n", {})
        self.assertTrue(report.ok)
        report = check_env_contract("RETRIES=3  # type: int, optional\n", {"RETRIES": "x"})
        self.assertEqual(keys(report, TYPE_MISMATCH), ["RETRIES"])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2", PATH="/bin")
        report = check_env_contract(EXAMPLE, env, allow_extra=["PATH"])
        self.assertEqual(keys(report, EXTRA_KEY), ["ALPHA", "ZETA"])
        self.assertEqual(report.diagnostics[0].value, "")

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV, PORT="80a", DEBUG="maybe", SITE_URL="example.com", SESSION_SIGNER=""
        )
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            keys(report, TYPE_MISMATCH), ["DEBUG", "PORT", "SESSION_SIGNER", "SITE_URL"]
        )
        by_key = {item.key: item for item in report.diagnostics}
        self.assertEqual(by_key["PORT"].message, "PORT has value '80a': expected an integer (int)")
        self.assertEqual(by_key["DEBUG"].value, "'maybe'")
        self.assertIn("expected a URL", by_key["SITE_URL"].message)

    def test_accepted_type_values(self) -> None:
        contract = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for env in (
            {"N": "-42", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+0", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(contract, env).ok)

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        env = {"EXTRA": "1", "PORT": "x", "DEBUG": "nope"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [item.kind for item in first.diagnostics]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH].index))


class SecretMaskingTest(unittest.TestCase):
    RAW = "hunter2-" + "x" * 8

    def assert_masked(self, report) -> None:
        rendered = report.format() + json.dumps(report.to_dict()) + repr(report)
        self.assertNotIn(self.RAW, rendered)

    def test_valid_secret_is_never_rendered(self) -> None:
        report = check_env_contract("SIGNER=x  # type: secret\n", {"SIGNER": self.RAW})
        self.assertTrue(report.ok)
        self.assert_masked(report)

    def test_secret_type_mismatch_is_masked(self) -> None:
        contract = "SIGNER=1  # type: secret\nCOUNT=1 # type: int\n"
        report = check_env_contract(contract, {"SIGNER": "", "COUNT": "1"})
        (diagnostic,) = report.diagnostics
        self.assertEqual(diagnostic.value, MASK)
        self.assertIn(MASK, diagnostic.message)

    def test_sensitive_named_value_is_masked(self) -> None:
        for key in ("DB_PASSWORD", "GITHUB_TOKEN", "STRIPE_API_KEY", "AWS_SECRET", "ADMIN_PWD"):
            with self.subTest(key=key):
                report = check_env_contract(f"{key}=1  # type: int\n", {key: self.RAW})
                (diagnostic,) = report.diagnostics
                self.assertEqual(diagnostic.kind, TYPE_MISMATCH)
                self.assertEqual(diagnostic.value, MASK)
                self.assert_masked(report)

    def test_extra_key_values_never_rendered(self) -> None:
        report = check_env_contract("", {"STRAY": self.RAW, "API_TOKEN": self.RAW})
        self.assertEqual(keys(report, EXTRA_KEY), ["API_TOKEN", "STRAY"])
        self.assert_masked(report)

    def test_parse_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example(f"API_TOKEN={self.RAW}  # type: password\n")
        self.assertNotIn(self.RAW, str(caught.exception))

    def test_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("db_password"))
        self.assertTrue(is_sensitive("PRIVATE_KEY"))
        self.assertFalse(is_sensitive("KEYBOARD_LAYOUT"))
        self.assertFalse(is_sensitive("PORT"))


if __name__ == "__main__":
    unittest.main()
