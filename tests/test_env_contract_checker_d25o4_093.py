import unittest

from repo_ready.env_contract_checker_d25o4_093 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8080 # type: int
DEBUG=false  # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SESSION_SIGNER=changeme # type: secret
DB_PASSWORD=
GREETING="hello # not a comment"
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/main",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hi",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_types_and_values(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER",
             "DB_PASSWORD", "GREETING", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"].default, "demo app")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(entries["SESSION_SIGNER"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].default, "")
        self.assertEqual(entries["GREETING"].default, "hello # not a comment")
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertTrue(entries["PORT"].required)
        self.assertEqual(entries["PORT"].line, 3)

    def test_escaped_double_quotes_and_annotation_after_quotes(self) -> None:
        entries = parse_env_example('MOTD="say \\"hi\\"" # type: str\nN="7" # type: int\n')
        self.assertEqual(entries["MOTD"].default, 'say "hi"')
        self.assertEqual(entries["N"].type, "int")

    def test_comment_only_value(self) -> None:
        entry = parse_env_example("RETRIES=# type: int\n")["RETRIES"]
        self.assertEqual((entry.default, entry.type), ("", "int"))

    def test_hash_inside_bare_value_is_literal(self) -> None:
        self.assertEqual(parse_env_example("TAG=a#b\n")["TAG"].default, "a#b")
        self.assertEqual(parse_env_example("COLOR='#fff'\n")["COLOR"].default, "#fff")

    def test_rejects_malformed_input(self) -> None:
        for text in ("NOVALUE\n", "1BAD=x\n", "A=1\nA=2\n", 'A="open\n',
                     "A='x' junk\n", "A=1 # type: float\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_error_messages_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example("API_TOKEN='hunter2' trailing\n")
        self.assertNotIn("hunter2", str(caught.exception))

    def test_entry_repr_hides_default(self) -> None:
        entry = EnvEntry("API_TOKEN", "secret", True, 1, "hunter2")
        self.assertNotIn("hunter2", repr(entry))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_issues(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.format(), "OK")

    def test_accepts_parsed_entries(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(issue.kind, issue.key) for issue in report.issues],
            [(MISSING, "APP_NAME"), (MISSING, "PORT")],
        )

    def test_optional_key_may_be_absent_or_empty(self) -> None:
        self.assertTrue(check_env_contract("RETRIES=3 # type: int optional\n", {}).ok)
        self.assertTrue(check_env_contract("RETRIES=3 # type: int optional\n", {"RETRIES": ""}).ok)
        report = check_env_contract("RETRIES=3 # type: int optional\n", {"RETRIES": "x"})
        self.assertEqual([issue.kind for issue in report.issues], [TYPE_MISMATCH])

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(issue.kind, issue.key) for issue in report.issues],
            [(EXTRA, "ALPHA"), (EXTRA, "ZETA")],
        )

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(issue.kind, issue.key) for issue in report.issues],
            [(TYPE_MISMATCH, "DATABASE_URL"), (TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT")],
        )
        messages = {issue.key: issue.message for issue in report.issues}
        self.assertIn("'eighty'", messages["PORT"])
        self.assertIn("expected int", messages["PORT"])
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("expected url", messages["DATABASE_URL"])

    def test_valid_type_variants(self) -> None:
        contract = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for n, b, u in (("-5", "YES", "http://h"), ("+0", "off", "redis://cache:6379/0")):
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(contract, {"N": n, "B": b, "U": u}).ok)

    def test_empty_secret_is_a_type_error(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, SESSION_SIGNER=""))
        self.assertEqual([issue.key for issue in report.issues], ["SESSION_SIGNER"])

    def test_issue_order_is_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA_KEY="1")
        del candidate["DEBUG"]
        forward = check_env_contract(EXAMPLE, candidate)
        backward = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(forward, backward)
        self.assertEqual([issue.kind for issue in forward.issues], [MISSING, EXTRA, TYPE_MISMATCH])


class SecretMaskingTests(unittest.TestCase):
    def test_non_sensitive_value_is_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "eighty"})
        self.assertIn("'eighty'", report.format())
        self.assertNotIn(MASK, report.format())

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        for key in ("DB_PASSWORD", "API_TOKEN", "STRIPE_API_KEY", "CLIENT_SECRET"):
            with self.subTest(key=key):
                report = check_env_contract(f"{key}=1 # type: int\n", {key: raw})
                self.assertEqual([issue.kind for issue in report.issues], [TYPE_MISMATCH])
                self.assertIn(MASK, report.issues[0].message)
                self.assertNotIn(raw, report.format())
                self.assertNotIn(raw, repr(report))

    def test_secret_typed_mismatch_never_shows_value(self) -> None:
        report = check_env_contract("SIGNER=x # type: secret\n", {"SIGNER": ""})
        self.assertIn(MASK, report.issues[0].message)

    def test_secret_values_never_appear_in_any_output(self) -> None:
        raw_secret = "AKIA" + "ABCD" * 4
        raw_password = "hunter2"
        candidate = dict(VALID, SESSION_SIGNER=raw_secret, DB_PASSWORD=raw_password,
                         PORT="bad", UNDOCUMENTED="1")
        del candidate["DEBUG"]
        report = check_env_contract(EXAMPLE, candidate)
        output = report.format() + repr(report) + repr(parse_env_example(EXAMPLE))
        self.assertNotIn(raw_secret, output)
        self.assertNotIn(raw_password, output)

    def test_sensitive_name_detection(self) -> None:
        for key in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "APIKEY", "AWS_SECRET_ACCESS_KEY",
                    "KEY", "PRIVATE_PEM", "AUTH_HEADER", "SERVICE_CREDENTIALS"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_name(key))
        for key in ("PORT", "MONKEY_COUNT", "DEBUG", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_name(key))


if __name__ == "__main__":
    unittest.main()
