import unittest

from repo_ready.env_contract_checker_d24e1_199 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    check_env_contract,
    format_issues,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo # not a comment"
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SESSION_KEY=changeme  # type: secret
DB_PASSWORD=changeme
SENTRY_DSN=  # type: url, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_in_order_skipping_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY", "DB_PASSWORD", "SENTRY_DSN"],
        )

    def test_quoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        escaped = parse_env_example('GREETING="say \\"hi\\"\\n"#trailing\n')
        self.assertEqual(escaped["GREETING"].default, 'say "hi"\n')

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_KEY"].type, "secret")
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["SENTRY_DSN"].required)
        self.assertEqual(specs["SENTRY_DSN"].default, "")
        self.assertEqual(specs["PORT"].line, 3)

    def test_unquoted_hash_without_space_is_value(self) -> None:
        specs = parse_env_example("HOME_URL=http://example.test/#top\n")
        self.assertEqual(specs["HOME_URL"].default, "http://example.test/#top")

    def test_rejects_malformed_input(self) -> None:
        for text in ("NOT A PAIR\n", "1KEY=x\n", "A=1\nA=2\n", "A='open\n", "A=1 # type: float\n", 'A="x" y\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example("API_TOKEN='hunter2\n")
        self.assertNotIn("hunter2", str(caught.exception))

    def test_spec_repr_hides_default(self) -> None:
        specs = parse_env_example("SESSION_KEY=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(specs["SESSION_KEY"]))


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_issues(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])
        self.assertEqual(format_issues([]), "ok")

    def test_optional_key_may_be_present(self) -> None:
        candidate = dict(VALID, SENTRY_DSN="https://sentry.example.test/1")
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        issues = check_env_contract(self.specs, candidate)
        self.assertEqual([(i.kind, i.key) for i in issues], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        issues = check_env_contract(self.specs, candidate)
        self.assertEqual([(i.kind, i.key) for i in issues], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SESSION_KEY="")
        issues = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_KEY"),
            ],
        )
        port = next(i for i in issues if i.key == "PORT")
        self.assertEqual(port.message, "key 'PORT' expects int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        for port, debug in (("-1", "YES"), (" 42 ", "0"), ("+7", "Off")):
            with self.subTest(port=port, debug=debug):
                candidate = dict(VALID, PORT=port, DEBUG=debug)
                self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_issues_are_deterministic_and_ordered_by_kind(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA_KEY="1")
        del candidate["DEBUG"]
        forward = check_env_contract(self.specs, candidate)
        backward = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(forward, backward)
        self.assertEqual([i.kind for i in forward], [MISSING, EXTRA, TYPE_MISMATCH])

    def test_non_string_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID, PORT=8080))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_appear_in_diagnostics(self) -> None:
        raw = "hunter" + "2-not-a-url"
        specs = parse_env_example(
            "SESSION_KEY=x  # type: secret\n"
            "DB_PASSWORD=x  # type: int\n"
            "AUTH_CALLBACK=x  # type: url\n"
        )
        candidate = {"SESSION_KEY": raw, "DB_PASSWORD": raw, "AUTH_CALLBACK": raw, "STRAY_TOKEN": raw}
        issues = check_env_contract(specs, candidate)
        report = format_issues(issues)
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [(EXTRA, "STRAY_TOKEN"), (TYPE_MISMATCH, "AUTH_CALLBACK"), (TYPE_MISMATCH, "DB_PASSWORD")],
        )
        self.assertNotIn(raw, report)
        self.assertNotIn("hunter", report)
        self.assertEqual(report.count(MASK), 2)
        for issue in issues:
            self.assertNotIn(raw, repr(issue))

    def test_empty_secret_is_reported_masked(self) -> None:
        specs = parse_env_example("SESSION_KEY=x  # type: secret\n")
        issues = check_env_contract(specs, {"SESSION_KEY": ""})
        self.assertEqual(issues[0].message, f"key 'SESSION_KEY' expects secret, got {MASK}")

    def test_format_issues_lists_kind_and_message(self) -> None:
        specs = parse_env_example("PORT=1  # type: int\n")
        report = format_issues(check_env_contract(specs, {"PORT": "abc", "NEW": "1"}))
        self.assertEqual(
            report,
            "extra: key 'NEW' is not documented in .env.example\n"
            "type_mismatch: key 'PORT' expects int, got 'abc'",
        )


if __name__ == "__main__":
    unittest.main()
