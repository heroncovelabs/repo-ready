import unittest

from repo_ready.env_contract_checker_d24e1_087 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME="demo app # not a comment"
export PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SIGNING_KEY=changeme  # type: secret
API_TOKEN=placeholder
SENTRY_URL=  # type: url, optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "True",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_KEY": "hunter2",
    "API_TOKEN": "hunter3",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "API_TOKEN", "SENTRY_URL"],
        )
        self.assertEqual(entries["APP_NAME"].example, "demo app # not a comment")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "int", True, 3, "8080"))
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SIGNING_KEY"].type, "secret")
        self.assertFalse(entries["SENTRY_URL"].required)
        self.assertEqual(entries["SENTRY_URL"].example, "")

    def test_hash_without_leading_space_is_part_of_unquoted_value(self) -> None:
        entries = parse_env_example("ANCHOR=page#top  # type: str\n")
        self.assertEqual(entries["ANCHOR"].example, "page#top")

    def test_repr_hides_example_value(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertNotIn("changeme", repr(entries["SIGNING_KEY"]))

    def test_rejects_malformed_input(self) -> None:
        for text, fragment in [
            ("NOT A LINE\n", "line 1: expected KEY=VALUE"),
            ("A=1\nA=2\n", "line 2: duplicate key"),
            ("A=1 # type: float\n", "unknown type 'float'"),
            ('A="open\n', "unterminated"),
            ('A="x" trailing\n', "unexpected text"),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_optional_key_may_be_absent_but_is_type_checked(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        diagnostics = check_env_contract(EXAMPLE, {**VALID_ENV, "SENTRY_URL": "nope"})
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(TYPE_MISMATCH, "SENTRY_URL")])

    def test_extra_undocumented_keys(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, {**VALID_ENV, "ZED": "1", "ALPHA": "2"})
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZED")])
        self.assertEqual(diagnostics[0].message, "ALPHA: key is not documented in .env.example")

    def test_type_mismatches(self) -> None:
        env = {
            **VALID_ENV,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
            "SIGNING_KEY": "",
        }
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        self.assertEqual(diagnostics[2].message, "PORT: expected int, got 'eighty'")

    def test_valid_type_variants(self) -> None:
        for value in ["0", "-3", "+42", " 7 "]:
            with self.subTest(value=value):
                self.assertEqual(check_env_contract("N=1 # type: int\n", {"N": value}), [])
        for value in ["yes", "OFF", "1", "False"]:
            with self.subTest(value=value):
                self.assertEqual(check_env_contract("B=1 # type: bool\n", {"B": value}), [])

    def test_order_is_deterministic(self) -> None:
        env = {"EXTRA_B": "1", "PORT": "x", "EXTRA_A": "2"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.kind for d in first][:1], [MISSING])
        self.assertEqual(first[-1].kind, TYPE_MISMATCH)

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID_ENV, "PORT": 8080})


class TestMasking(unittest.TestCase):
    def test_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("DB_PASSWORD"))
        self.assertTrue(is_sensitive("github_token"))
        self.assertTrue(is_sensitive("STRIPE_API_KEY"))
        self.assertTrue(is_sensitive("PLAIN", EnvEntry("PLAIN", "secret")))
        self.assertFalse(is_sensitive("PORT", EnvEntry("PORT", "int")))

    def test_secret_typed_value_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        contract = "CERT=x # type: secret\n"
        diagnostics = check_env_contract(contract, {"CERT": ""})
        self.assertEqual(diagnostics[0].message, f"CERT: expected secret, got {MASK}")
        report = format_diagnostics(check_env_contract(contract, {"CERT": raw, "X": raw}))
        self.assertEqual(report, "[extra] X: key is not documented in .env.example")
        self.assertNotIn(raw, report)

    def test_sensitive_named_values_are_masked_in_all_output(self) -> None:
        secret_value = "hunter2-" + "s3cr3t"
        contract = (
            "DB_PASSWORD=x  # type: int\n"
            "AUTH_TOKEN=x  # type: url\n"
            "PRIVATE_FLAG=x  # type: bool\n"
        )
        env = {
            "DB_PASSWORD": secret_value,
            "AUTH_TOKEN": secret_value,
            "PRIVATE_FLAG": secret_value,
            "SESSION_SECRET": secret_value,
        }
        diagnostics = check_env_contract(contract, env)
        self.assertEqual(len(diagnostics), 4)
        for item in diagnostics:
            self.assertNotIn(secret_value, item.message)
            self.assertNotIn(secret_value, repr(item))
        self.assertNotIn(secret_value, format_diagnostics(diagnostics))
        self.assertIn(f"DB_PASSWORD: expected int, got {MASK}", format_diagnostics(diagnostics))

    def test_format_diagnostics(self) -> None:
        diagnostics = check_env_contract("A=1 # type: int\nB=2\n", {"A": "z", "C": "3"})
        self.assertEqual(
            format_diagnostics(diagnostics),
            "[missing] B: required key is missing\n"
            "[extra] C: key is not documented in .env.example\n"
            "[type_mismatch] A: expected int, got 'z'",
        )
        self.assertEqual(format_diagnostics([]), "")


if __name__ == "__main__":
    unittest.main()
