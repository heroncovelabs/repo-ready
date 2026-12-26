import unittest

from repo_ready.env_contract_checker_d25o6a_193 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration

PORT=8000  # type: int
export DEBUG=false # type: bool
DATABASE_URL="postgres://localhost:5432/app" # type: url
APP_NAME="Repo # Ready"  # shown in the UI
GREETING='hello "world"'
SESSION_KEY=changeme # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

SECRET_VALUE = "hunter2"
VALID_ENV = {
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "APP_NAME": "Repo Ready",
    "GREETING": "hi",
    "SESSION_KEY": SECRET_VALUE,
    "DB_PASSWORD": SECRET_VALUE,
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_order_skipping_comments_and_blanks(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            [
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "APP_NAME",
                "GREETING",
                "SESSION_KEY",
                "DB_PASSWORD",
                "LOG_LEVEL",
            ],
        )

    def test_type_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "8000", "int", True, 3))
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SESSION_KEY"].type, "secret")
        self.assertEqual(entries["APP_NAME"].type, "str")

    def test_quoted_values(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(entries["APP_NAME"].default, "Repo # Ready")
        self.assertEqual(entries["GREETING"].default, 'hello "world"')

    def test_double_quote_escapes(self) -> None:
        entries = parse_env_example('MOTD="say \\"hi\\"\\n" # type: str\n')
        self.assertEqual(entries["MOTD"].default, 'say "hi"\n')

    def test_unquoted_hash_starts_comment_only_after_whitespace(self) -> None:
        entries = parse_env_example("TAG=a#b # type: int\nEMPTY= # type: bool\n")
        self.assertEqual(entries["TAG"], EnvEntry("TAG", "a#b", "int", True, 1))
        self.assertEqual(entries["EMPTY"], EnvEntry("EMPTY", "", "bool", True, 2))

    def test_optional_marker(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertTrue(entries["PORT"].required)

    def test_sensitivity(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertTrue(entries["SESSION_KEY"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)

    def test_rejects_malformed_input(self) -> None:
        for text in (
            "NOT AN ASSIGNMENT\n",
            'KEY="unterminated\n',
            "KEY='unterminated\n",
            'KEY="value" trailing\n',
            "KEY=1 # type: float\n",
            "KEY=1\nKEY=2\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "ok")

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["DATABASE_URL"]
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(MISSING, "DATABASE_URL"), (MISSING, "PORT")],
        )

    def test_missing_optional_key_is_allowed(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")]
        )
        self.assertIn("'2'", findings[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", SESSION_KEY=""
        )
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_KEY"),
            ],
        )
        self.assertEqual(findings[2].message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        contract = "N=1 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for number in ("0", "-12", "+7"):
            for flag in ("TRUE", "no", "On", "0"):
                env = {"N": number, "B": flag, "U": "https://example.com/path"}
                with self.subTest(env=env):
                    self.assertEqual(check_env_contract(contract, env), [])

    def test_findings_are_deterministic_and_ordered_by_kind(self) -> None:
        env = dict(VALID_ENV, EXTRA_KEY="x", PORT="x")
        del env["DEBUG"]
        forward = check_env_contract(EXAMPLE, env)
        backward = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(forward, backward)
        self.assertEqual([f.kind for f in forward], [MISSING, EXTRA, TYPE_MISMATCH])
        self.assertEqual(
            format_findings(forward).splitlines()[0], "[missing] DEBUG: required key is not set"
        )


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("DB_PASSWORD", "API_TOKEN", "STRIPE_API_KEY", "client_secret", "AWS_ACCESS_KEY_ID"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_name(key))
        for key in ("PORT", "DEBUG", "DATABASE_URL", "PWD"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_name(key))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value(SECRET_VALUE, True), MASK)
        self.assertEqual(mask_value("plain", False), "'plain'")

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        findings = check_env_contract("HOOK=x # type: secret\n", {"HOOK": ""})
        self.assertEqual(findings[0].message, f"HOOK: expected secret, got {MASK}")

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "tok-" + "abcd" * 4
        findings = check_env_contract("API_TOKEN=x # type: int\n", {"API_TOKEN": raw})
        self.assertNotIn(raw, format_findings(findings))
        self.assertEqual(findings[0].message, f"API_TOKEN: expected int, got {MASK}")

    def test_non_sensitive_values_are_shown(self) -> None:
        findings = check_env_contract("PIN=1 # type: int\n", {"PIN": "abc"})
        self.assertEqual(findings[0].message, "PIN: expected int, got 'abc'")

    def test_sensitive_extra_key_is_masked(self) -> None:
        raw = SECRET_VALUE + "-extra"
        findings = check_env_contract(EXAMPLE, dict(VALID_ENV, GITHUB_TOKEN=raw))
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "GITHUB_TOKEN")])
        self.assertNotIn(raw, findings[0].message)
        self.assertIn(MASK, findings[0].message)

    def test_raw_secret_values_never_appear_in_any_diagnostic(self) -> None:
        raw = "s3cr3t-" + "xyz" * 5
        env = {
            "SESSION_KEY": raw,
            "DB_PASSWORD": raw,
            "PORT": "8080",
            "SERVICE_SECRET": raw,
            "PRIVATE_KEY": raw,
        }
        contract = "SESSION_KEY=x # type: secret\nDB_PASSWORD=x # type: url\nPORT=1 # type: int\n"
        findings = check_env_contract(contract, env)
        self.assertEqual(len(findings), 3)
        for finding in findings:
            self.assertNotIn(raw, finding.message)
            self.assertNotIn(raw, repr(finding))
        self.assertNotIn(raw, format_findings(findings))


if __name__ == "__main__":
    unittest.main()
