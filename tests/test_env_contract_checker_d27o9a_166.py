import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d27o9a_166 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
HOMEPAGE=https://example.com/#top  # type: url
SESSION_SIGNER='change-me'  # type: secret
DB_PASSWORD=
GREETING="say \\"hi\\"\\n"
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "yes",
    "HOMEPAGE": "https://example.org",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "correct-horse",
    "GREETING": "hello",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        keys = [entry.key for entry in parse_env_example(EXAMPLE)]
        self.assertEqual(
            keys,
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "SESSION_SIGNER", "DB_PASSWORD", "GREETING"],
        )

    def test_quoted_values(self) -> None:
        self.assertEqual(self.entries["APP_NAME"].default, "demo app")
        self.assertEqual(self.entries["SESSION_SIGNER"].default, "change-me")
        self.assertEqual(self.entries["GREETING"].default, 'say "hi"\n')

    def test_inline_comment_and_hash_inside_unquoted_value(self) -> None:
        self.assertEqual(self.entries["PORT"].default, "8080")
        self.assertEqual(self.entries["HOMEPAGE"].default, "https://example.com/#top")
        self.assertEqual(self.entries["DB_PASSWORD"].default, "")

    def test_type_annotations_and_optional(self) -> None:
        types = {key: entry.type for key, entry in self.entries.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "HOMEPAGE": "url",
                "SESSION_SIGNER": "secret",
                "DB_PASSWORD": "str",
                "GREETING": "str",
            },
        )
        self.assertFalse(self.entries["DEBUG"].required)
        self.assertTrue(self.entries["PORT"].required)
        self.assertEqual(self.entries["PORT"].line, 3)

    def test_sensitive_detection(self) -> None:
        self.assertTrue(self.entries["SESSION_SIGNER"].sensitive)
        self.assertTrue(self.entries["DB_PASSWORD"].sensitive)
        self.assertFalse(self.entries["PORT"].sensitive)
        self.assertTrue(is_sensitive_name("github_token"))
        self.assertTrue(is_sensitive_name("STRIPE_API_KEY"))
        self.assertFalse(is_sensitive_name("MONKEY_COUNT"))

    def test_malformed_lines_raise(self) -> None:
        cases = {
            "JUST_A_WORD": "expected KEY=value",
            "1BAD=x": "invalid key",
            "A=1\nA=2": "duplicate key",
            'A="open': "unterminated double-quoted",
            "A='open": "unterminated single-quoted",
            'A="x" trailing': "unexpected text",
            "A=1 # type: float": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_parse_error_does_not_leak_value(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_TOKEN="hunter2 trailing')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text("PORT=1 # type: int\n", encoding="utf-8")
            self.assertEqual(
                load_env_example(path),
                [EnvEntry(key="PORT", default="1", type="int", required=True, line=1)],
            )


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.entries, VALID_ENV), [])
        self.assertEqual(format_diagnostics([]), "")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.entries, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        diagnostics = check_env_contract(self.entries, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertIn("line 3", diagnostics[1].message)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2", PATH="/usr/bin")
        diagnostics = check_env_contract(self.entries, env, ignore_extra=["PATH"])
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", HOMEPAGE="not a url")
        diagnostics = check_env_contract(self.entries, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "HOMEPAGE"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertEqual(diagnostics[2].message, "PORT must be int, got 'eighty'")

    def test_type_checks_accept_valid_forms(self) -> None:
        entries = parse_env_example("N=0 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for env in ({"N": "-12", "B": "TRUE", "U": "postgres://db:5432/app"}, {"N": "+3", "B": "off", "U": "http://h"}):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(entries, env), [])

    def test_diagnostics_are_sorted_by_kind_then_key(self) -> None:
        env = {"PORT": "x", "EXTRA_ONE": "1", "SESSION_SIGNER": "s"}
        kinds = [d.kind for d in check_env_contract(self.entries, env)]
        self.assertEqual(kinds, [MISSING] * 4 + [EXTRA] + [TYPE_MISMATCH])

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.entries, {"PORT": 8080})


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        raw = "hunter2"
        entries = parse_env_example("DB_PASSWORD_ROTATION_DAYS=30 # type: int\n")
        diagnostics = check_env_contract(entries, {"DB_PASSWORD_ROTATION_DAYS": raw})
        output = format_diagnostics(diagnostics)
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)

    def test_secret_typed_value_never_appears_anywhere(self) -> None:
        raw = "hunter2-payment-seed"
        entries = parse_env_example("PAYMENT_SEED=  # type: secret\nPORT=1 # type: int\n")
        env = {"PAYMENT_SEED": raw, "PORT": "nope", "UNDOCUMENTED_TOKEN": raw}
        diagnostics = check_env_contract(entries, env)
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw, output)
        self.assertEqual([d.kind for d in diagnostics], [EXTRA, TYPE_MISMATCH])

    def test_url_password_is_masked(self) -> None:
        raw = "hunter2"
        entries = parse_env_example("DATABASE_URL=postgres://localhost/app # type: url\n")
        diagnostics = check_env_contract(entries, {"DATABASE_URL": f"postgres://admin:{raw}@db host/app"})
        output = format_diagnostics(diagnostics)
        self.assertNotIn(raw, output)
        self.assertIn(f"admin:{MASK}@", output)


if __name__ == "__main__":
    unittest.main()
