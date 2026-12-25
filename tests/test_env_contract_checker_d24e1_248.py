import unittest

from repo_ready.env_contract_checker_d24e1_248 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    Diagnostic,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
export DEBUG=false  # type: bool, optional

APP_NAME="Repo # Ready"  # shown in the UI
GREETING='hello world'
API_TOKEN=  # type: secret
SESSION_SECRET=changeme
"""

VALID_ENV = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "PORT": "8080",
    "DEBUG": "true",
    "APP_NAME": "Repo Ready",
    "GREETING": "hi",
    "API_TOKEN": "hunter2",
    "SESSION_SECRET": "swordfish",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "GREETING", "API_TOKEN", "SESSION_SECRET"],
        )

    def test_type_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertEqual(entries["APP_NAME"].type, "str")

    def test_values_comments_and_quotes(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(entries["PORT"].default, "8000")
        self.assertEqual(entries["APP_NAME"].default, "Repo # Ready")
        self.assertEqual(entries["GREETING"].default, "hello world")
        self.assertEqual(entries["API_TOKEN"].default, "")

    def test_escaped_double_quote_and_hash_without_space(self) -> None:
        entries = parse_env_example('A="say \\"hi\\""\nB=abc#def\n')
        self.assertEqual(entries["A"].default, 'say "hi"')
        self.assertEqual(entries["B"].default, "abc#def")

    def test_optional_marker(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertFalse(entries["DEBUG"].required)
        self.assertTrue(entries["PORT"].required)

    def test_entry_records_line_number(self) -> None:
        self.assertEqual(parse_env_example(EXAMPLE)["PORT"], EnvEntry("PORT", "8000", "int", True, 3))

    def test_sensitive_entries(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertTrue(entries["API_TOKEN"].sensitive)
        self.assertTrue(entries["SESSION_SECRET"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)

    def test_malformed_lines_raise_without_echoing_content(self) -> None:
        cases = {
            "NOT_AN_ASSIGNMENT hunter2": "expected KEY=VALUE",
            "1BAD=hunter2": "invalid key name",
            'A="hunter2': "unterminated",
            'A="x" hunter2': "unexpected text",
            "A=1 # type: float": "unknown type",
            "A=1\nA=hunter2": "duplicate key",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(fragment, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_diagnostics(check_env_contract(EXAMPLE, VALID_ENV)), "ok")

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_optional_key_may_be_missing(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING_KEY, "API_TOKEN"), (MISSING_KEY, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", API_TOKEN="")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        port = next(d for d in diagnostics if d.key == "PORT")
        self.assertEqual(port.message, "key PORT expects int, got 'eighty'")

    def test_valid_type_variants(self) -> None:
        contract = "N=1 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for env in (
            {"N": "-42", "B": "OFF", "U": "https://example.com/path"},
            {"N": "+7", "B": "1", "U": "redis://cache:6379"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(contract, env), [])
        for env in ({"N": "1.5"}, {"B": "Y"}, {"U": "1http://x"}, {"U": "mailto:"}):
            with self.subTest(env=env):
                full = {"N": "1", "B": "true", "U": "http://x", **env}
                self.assertEqual([d.kind for d in check_env_contract(contract, full)], [TYPE_MISMATCH])

    def test_output_is_deterministic_and_sorted(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))

    def test_format_diagnostics(self) -> None:
        diagnostics = [Diagnostic(MISSING_KEY, "PORT", "required key PORT is not set")]
        self.assertEqual(format_diagnostics(diagnostics), "missing_key: required key PORT is not set")


class SecretMaskingTests(unittest.TestCase):
    def assert_masked(self, diagnostics: list[Diagnostic], raw: str) -> None:
        report = format_diagnostics(diagnostics)
        self.assertNotIn(raw, report)
        for item in diagnostics:
            self.assertNotIn(raw, item.message)
            self.assertNotIn(raw, repr(item))

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "tok" + "-value-" + "1234"
        contract = "SERVICE_CRED_VALUE=  # type: secret\nPORT=1  # type: int\n"
        diagnostics = check_env_contract(contract, {"SERVICE_CRED_VALUE": raw, "PORT": raw})
        self.assertEqual([d.key for d in diagnostics], ["PORT"])
        self.assertIn(MASK, diagnostics[0].message)
        self.assert_masked(diagnostics, raw)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract("DB_PASSWORD=x  # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(diagnostics[0].message, f"key DB_PASSWORD expects int, got {MASK}")
        self.assert_masked(diagnostics, raw)

    def test_extra_sensitive_key_value_never_appears(self) -> None:
        raw = "sk_" + "live_" + "abcd" * 4
        diagnostics = check_env_contract(EXAMPLE, dict(VALID_ENV, STRIPE_API_KEY=raw, PORT=raw))
        self.assertEqual({d.key for d in diagnostics}, {"PORT", "STRIPE_API_KEY"})
        self.assert_masked(diagnostics, raw)

    def test_secret_embedded_in_other_value_is_masked(self) -> None:
        raw = "hunter2"
        env = dict(VALID_ENV, API_TOKEN=raw, DATABASE_URL="not a url " + raw)
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([d.key for d in diagnostics], ["DATABASE_URL"])
        self.assertIn(MASK, diagnostics[0].message)
        self.assert_masked(diagnostics, raw)

    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
