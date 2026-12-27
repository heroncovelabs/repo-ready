import unittest

from repo_ready.env_contract_checker_d27o9a_154 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8000  # type: int
DEBUG=false # type: bool
BASE_URL="https://example.com/#home" # type: url
DB_PASSWORD='changeme' # type: secret
SESSION_SIGNER=  # type: secret
GITHUB_TOKEN=
export LOG_LEVEL=info # optional
TIMEOUT=30 # type: int, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "TRUE",
    "BASE_URL": "https://api.example.com/v1",
    "DB_PASSWORD": "hunter2",
    "SESSION_SIGNER": "s3cr3t-signer",
    "GITHUB_TOKEN": "tok-" + "abc" * 4,
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_entries_in_file_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "BASE_URL",
                "DB_PASSWORD",
                "SESSION_SIGNER",
                "GITHUB_TOKEN",
                "LOG_LEVEL",
                "TIMEOUT",
            ],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo", "str", True, 2))

    def test_type_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["BASE_URL"].type, "url")
        self.assertEqual(entries["DB_PASSWORD"].type, "secret")
        self.assertEqual(entries["SESSION_SIGNER"].type, "secret")
        self.assertEqual(entries["APP_NAME"].type, "str")

    def test_quoted_values_keep_hash_and_strip_quotes(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["BASE_URL"].default, "https://example.com/#home")
        self.assertEqual(entries["DB_PASSWORD"].default, "changeme")
        self.assertEqual(entries["SESSION_SIGNER"].default, "")
        self.assertEqual(entries["PORT"].default, "8000")

    def test_double_quote_escapes(self) -> None:
        entries = parse_env_example('GREETING="say \\"hi\\"\\nbye"\n')
        self.assertEqual(entries["GREETING"].default, 'say "hi"\nbye')

    def test_optional_marker_and_export_prefix(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertFalse(entries["TIMEOUT"].required)
        self.assertEqual(entries["TIMEOUT"].type, "int")
        self.assertTrue(entries["PORT"].required)

    def test_comments_and_blank_lines_ignored(self) -> None:
        entries = parse_env_example("\n# FOO=bar\n   # indented comment\n\nBAR=1\n")
        self.assertEqual(list(entries), ["BAR"])

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_lines_do_not_echo_content(self) -> None:
        for text in ("not an assignment hunter2\n", 'API_KEY="hunter2\n', "X='hunter2\n", 'X="a" hunter2\n'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as context:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(context.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_keys_may_be_present_and_valid(self) -> None:
        candidate = dict(VALID, LOG_LEVEL="debug", TIMEOUT="-5")
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in {"PORT", "DB_PASSWORD"}}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING_KEY, "DB_PASSWORD"), (MISSING_KEY, "PORT")])
        self.assertEqual(diagnostics[0].message, "required key 'DB_PASSWORD' is missing")
        self.assertEqual(diagnostics[0].value, "")

    def test_extra_undocumented_keys(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, dict(VALID, ZETA="z", ALPHA="a"))
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])
        self.assertEqual(diagnostics[0].message, "key 'ALPHA' is not documented in .env.example (value 'a')")

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", BASE_URL="example.com", TIMEOUT="1.5")
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "BASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "TIMEOUT"),
            ],
        )
        port = diagnostics[2]
        self.assertEqual(port.message, "key 'PORT' expects type int but got 'eighty'")
        self.assertEqual(port.value, "eighty")

    def test_empty_secret_is_a_type_error(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, dict(VALID, SESSION_SIGNER=""))
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(TYPE_MISMATCH, "SESSION_SIGNER")])

    def test_diagnostics_are_sorted_by_kind_then_key(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [d.kind for d in diagnostics],
            [MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH],
        )
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(check_env_contract(EXAMPLE, reordered), diagnostics)


class SecretMaskingTest(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        contract = "SIGNING_MATERIAL= # type: secret\nPORT=1 # type: int\n"
        diagnostics = check_env_contract(contract, {"SIGNING_MATERIAL": "", "PORT": "1"})
        self.assertEqual(diagnostics[0].value, MASK)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2-" + "x" * 8
        contract = "API_TOKEN_TTL=60 # type: int\n"
        diagnostics = check_env_contract(contract, {"API_TOKEN_TTL": raw})
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertIn(MASK, diagnostics[0].message)
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_sensitive_named_extra_keys_are_masked(self) -> None:
        raws = {
            "AWS_SECRET_ACCESS_KEY": "AKIA" + "ABCD" * 4,
            "db_password": "hunter2",
            "STRIPE_API_KEY": "hunter4",
            "OAUTH_CLIENT_CREDENTIAL": "hunter3",
        }
        diagnostics = check_env_contract("", raws)
        self.assertEqual(len(diagnostics), 4)
        report = format_diagnostics(diagnostics)
        for raw in raws.values():
            self.assertNotIn(raw, report)
        for diagnostic in diagnostics:
            self.assertNotIn(raws[diagnostic.key], repr(diagnostic))
            self.assertEqual(diagnostic.value, MASK)

    def test_secret_url_is_masked(self) -> None:
        raw = "postgres-" + "hunter2"
        contract = "DATABASE_AUTH_URL= # type: url\n"
        diagnostics = check_env_contract(contract, {"DATABASE_AUTH_URL": raw})
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_non_sensitive_values_are_shown(self) -> None:
        diagnostics = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertEqual(format_diagnostics(diagnostics), "type_mismatch: key 'PORT' expects type int but got 'abc'")


if __name__ == "__main__":
    unittest.main()
