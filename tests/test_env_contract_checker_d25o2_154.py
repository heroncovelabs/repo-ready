import unittest

from repo_ready.env_contract_checker_d25o2_154 import (
    MASK,
    EnvContractEntry,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG=false # type: bool optional
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_KEY=changeme # type: secret
DB_PASSWORD=  # sensitive by name

LOG_LEVEL=info#not-a-comment
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "TRUE",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "swordfish",
    "LOG_LEVEL": "debug",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {e.key: e for e in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"], EnvContractEntry("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].example, "8080")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertEqual(entries["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SESSION_KEY"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].example, "")
        self.assertEqual(entries["LOG_LEVEL"].example, "info#not-a-comment")

    def test_quoted_value_keeps_hash(self) -> None:
        (entry,) = parse_env_example('GREETING="hi # there" # type: str\n')
        self.assertEqual(entry.example, "hi # there")

    def test_sensitivity(self) -> None:
        entries = {e.key: e for e in parse_env_example(EXAMPLE)}
        self.assertTrue(entries["SESSION_KEY"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)
        self.assertTrue(is_sensitive_name("GITHUB_TOKEN"))
        self.assertTrue(is_sensitive_name("stripe_api_key"))
        self.assertFalse(is_sensitive_name("HOSTNAME"))

    def test_malformed_lines_raise(self) -> None:
        for text in (
            "NOT A LINE\n",
            "1BAD=x\n",
            'A="unterminated\n',
            'A="x" trailing\n',
            "A=1 # type: float\n",
            "A=1\nA=2\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_accepts_parsed_entries(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), VALID_ENV)
        self.assertTrue(report.ok)

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.key for f in report.by_kind("missing")], ["APP_NAME", "PORT"])
        self.assertEqual(report.findings[0].message, "APP_NAME is required but not set")

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.key for f in report.findings], ["ALPHA", "ZETA"])
        self.assertTrue(all(f.kind == "extra" for f in report.findings))

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(EXAMPLE, env)
        messages = {f.key: f.message for f in report.by_kind("type_mismatch")}
        self.assertEqual(
            messages,
            {
                "DATABASE_URL": "DATABASE_URL expected url, got 'localhost'",
                "DEBUG": "DEBUG expected bool, got 'maybe'",
                "PORT": "PORT expected int, got 'eighty'",
            },
        )

    def test_type_checks_accept_valid_forms(self) -> None:
        contract = "N=1 # type: int\nB=yes # type: bool\nU=http://x # type: url\n"
        for env in ({"N": "-5", "B": "off", "U": "redis://h:6379"}, {"N": "+0", "B": "1", "U": "ftp://h"}):
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(contract, env).ok)

    def test_findings_are_ordered_deterministically(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA="1")
        del env["APP_NAME"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.kind for f in report.findings], ["missing", "type_mismatch", "extra"])
        self.assertEqual(report, check_env_contract(EXAMPLE, dict(reversed(list(env.items())))))


class TestMasking(unittest.TestCase):
    def test_secret_type_mismatch_is_masked(self) -> None:
        contract = "SIGNING=x # type: secret\nAPI_TOKEN=x # type: int\n"
        raw = "hunter2"
        report = check_env_contract(contract, {"SIGNING": "", "API_TOKEN": raw})
        text = report.format()
        self.assertNotIn(raw, text)
        self.assertEqual(
            text,
            f"type_mismatch: API_TOKEN expected int, got {MASK}\n"
            f"type_mismatch: SIGNING expected secret, got {MASK}",
        )

    def test_no_raw_values_in_any_diagnostic(self) -> None:
        secret = "hunter2-" + "do-not-leak"
        contract = (
            "DB_PASSWORD=x # type: url\n"
            "PRIVATE_KEY=x # type: bool\n"
            "VAULT=x # type: secret\n"
            "PORT=1 # type: int\n"
        )
        env = {
            "DB_PASSWORD": secret,
            "PRIVATE_KEY": secret,
            "VAULT": secret,
            "UNDOCUMENTED_SECRET": secret,
        }
        report = check_env_contract(contract, env)
        self.assertEqual(len(report.findings), 4)
        for finding in report.findings:
            self.assertNotIn(secret, finding.message)
        self.assertNotIn(secret, report.format())
        self.assertNotIn(secret, repr(report))

    def test_non_sensitive_values_are_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", report.format())


if __name__ == "__main__":
    unittest.main()
