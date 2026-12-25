import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d24e1_148 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_report,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    export PORT=8080  # type: int
    DEBUG="false" # type: bool
    SITE_URL='https://example.com/#home' # type: url
    SIGNING_KEY="change me" # type: secret

    DB_PASSWORD=example # optional
    GREETING="say \\"hi\\"" # shown to users
    TOKEN_TTL=60 # type: int, optional
    """
)

SECRET_VALUE = "hunter2"


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.entries),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SITE_URL",
                "SIGNING_KEY",
                "DB_PASSWORD",
                "GREETING",
                "TOKEN_TTL",
            ],
        )

    def test_type_annotations(self) -> None:
        types = {key: entry.type for key, entry in self.entries.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "SITE_URL": "url",
                "SIGNING_KEY": "secret",
                "DB_PASSWORD": "str",
                "GREETING": "str",
                "TOKEN_TTL": "int",
            },
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.entries["PORT"].example, "8080")
        self.assertEqual(self.entries["DEBUG"].example, "false")
        self.assertEqual(self.entries["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(self.entries["SIGNING_KEY"].example, "change me")
        self.assertEqual(self.entries["GREETING"].example, 'say "hi"')

    def test_hash_inside_value_is_kept(self) -> None:
        entries = parse_env_example("COLOR='#fff'\nTAG=a#b # note\n")
        self.assertEqual(entries["COLOR"].example, "#fff")
        self.assertEqual(entries["TAG"].example, "a#b")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertTrue(self.entries["PORT"].required)
        self.assertFalse(self.entries["DB_PASSWORD"].required)
        self.assertFalse(self.entries["TOKEN_TTL"].required)
        self.assertEqual(self.entries["APP_NAME"].line, 2)
        self.assertEqual(self.entries["TOKEN_TTL"].line, 10)

    def test_empty_value(self) -> None:
        entries = parse_env_example("EMPTY=\nRETRIES= # type: int\n")
        self.assertEqual(entries["EMPTY"].example, "")
        self.assertEqual(entries["RETRIES"].example, "")
        self.assertEqual(entries["RETRIES"].type, "int")

    def test_errors_cite_line_without_content(self) -> None:
        cases = {
            "not a pair hunter2\n": "line 1: expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key 'A'",
            "A=1 # type: float\n": "line 1: unknown type 'float'",
            'A="hunter2\n': "line 1: unterminated double-quoted value",
            "A='hunter2\n": "line 1: unterminated single-quoted value",
            'A="x" hunter2\n': "line 1: unexpected text after quoted value",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn(SECRET_VALUE, str(caught.exception))

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.entries)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)
        self.valid = {
            "APP_NAME": "prod",
            "PORT": "443",
            "DEBUG": "Yes",
            "SITE_URL": "https://prod.example.com",
            "SIGNING_KEY": SECRET_VALUE,
            "GREETING": "hello",
        }

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.contract, self.valid), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_missing_required_keys_only(self) -> None:
        env = dict(self.valid)
        del env["PORT"]
        del env["APP_NAME"]
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertEqual(diagnostics[0].message, "APP_NAME: required key is missing")

    def test_extra_undocumented_keys(self) -> None:
        env = dict(self.valid, ZETA="z", ALPHA="a")
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])
        self.assertEqual(diagnostics[0].message, "ALPHA: undocumented key (value 'a')")

    def test_type_mismatches(self) -> None:
        cases = {
            "PORT": ["abc", "8.5", ""],
            "DEBUG": ["maybe", "2"],
            "SITE_URL": ["example.com", "https://", "not a url"],
            "TOKEN_TTL": ["soon"],
        }
        for key, values in cases.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    env = dict(self.valid, **{key: value})
                    diagnostics = check_env_contract(self.contract, env)
                    self.assertEqual([(d.kind, d.key) for d in diagnostics], [(TYPE_MISMATCH, key)])

    def test_type_mismatch_message_shows_plain_value(self) -> None:
        env = dict(self.valid, PORT="abc")
        (diagnostic,) = check_env_contract(self.contract, env)
        self.assertEqual(diagnostic.message, "PORT: expected int, got 'abc'")

    def test_accepted_type_spellings(self) -> None:
        for port in ("0", "-1", "+22", " 80 "):
            for debug in ("true", "FALSE", "1", "0", "on", "off", "no"):
                env = dict(self.valid, PORT=port, DEBUG=debug)
                self.assertEqual(check_env_contract(self.contract, env), [])

    def test_deterministic_order_independent_of_input_order(self) -> None:
        env = {"EXTRA": "x", "PORT": "bad", "DEBUG": "bad", "SITE_URL": "bad"}
        forward = check_env_contract(self.contract, env)
        backward = check_env_contract(
            dict(reversed(list(self.contract.items()))), dict(reversed(list(env.items())))
        )
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(d.kind, d.key) for d in forward],
            [
                (MISSING_KEY, "APP_NAME"),
                (MISSING_KEY, "GREETING"),
                (MISSING_KEY, "SIGNING_KEY"),
                (EXTRA_KEY, "EXTRA"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )

    def test_format_report(self) -> None:
        env = dict(self.valid, PORT="abc")
        del env["APP_NAME"]
        self.assertEqual(
            format_report(check_env_contract(self.contract, env)),
            "missing_key: APP_NAME: required key is missing\n"
            "type_mismatch: PORT: expected int, got 'abc'",
        )


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_PRIVATE_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "SITE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_entry_sensitivity(self) -> None:
        self.assertTrue(EnvEntry("SIGNING", "", type="secret").sensitive)
        self.assertTrue(EnvEntry("TOKEN_TTL", "", type="int").sensitive)
        self.assertFalse(EnvEntry("PORT", "", type="int").sensitive)

    def test_secret_type_accepts_any_value(self) -> None:
        contract = parse_env_example("SIGNER=x # type: secret\n")
        self.assertEqual(check_env_contract(contract, {"SIGNER": SECRET_VALUE}), [])

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        contract = parse_env_example("SESSION_TOKEN_TTL=60 # type: int\n")
        (diagnostic,) = check_env_contract(contract, {"SESSION_TOKEN_TTL": SECRET_VALUE})
        self.assertEqual(diagnostic.kind, TYPE_MISMATCH)
        self.assertEqual(diagnostic.message, f"SESSION_TOKEN_TTL: expected int, got {MASK}")

    def test_sensitive_extra_key_masked(self) -> None:
        (diagnostic,) = check_env_contract({}, {"STRIPE_API_KEY": SECRET_VALUE})
        self.assertEqual(diagnostic.message, f"STRIPE_API_KEY: undocumented key (value {MASK})")

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        contract = parse_env_example(EXAMPLE)
        credential = "sk_" + "live_" + "abcd" * 6
        env = {
            "SIGNING_KEY": credential,
            "TOKEN_TTL": credential,
            "GITHUB_TOKEN": credential,
            "DB_PASSWORD": credential,
            "UNDOCUMENTED_SECRET": credential,
            "PORT": "not-a-port",
        }
        diagnostics = check_env_contract(contract, env)
        rendered = format_report(diagnostics) + "".join(repr(d) for d in diagnostics)
        self.assertNotIn(credential, rendered)
        self.assertIn(MASK, rendered)
        self.assertIn("'not-a-port'", rendered)


if __name__ == "__main__":
    unittest.main()
