import unittest

from repo_ready.env_contract_checker_d25o1_049 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_key,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
APP_NAME=demo
export PORT=8080  # type: int
DEBUG=false # type: bool, optional
BASE_URL="https://example.test/#home"  # type: url
GREETING='hello # not a comment'
SESSION_SIGNER=changeme  # type: secret
DB_PASSWORD=
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "BASE_URL": "https://example.test",
    "GREETING": "hi",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_entries_in_order_with_types(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "BASE_URL", "GREETING", "SESSION_SIGNER", "DB_PASSWORD"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "str", True, 2, "demo"))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertEqual(entries["SESSION_SIGNER"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].default, "")

    def test_quoted_values_keep_hash_characters(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["BASE_URL"].default, "https://example.test/#home")
        self.assertEqual(entries["BASE_URL"].type, "url")
        self.assertEqual(entries["GREETING"].default, "hello # not a comment")

    def test_double_quote_escapes(self) -> None:
        entries = parse_env_example('MSG="say \\"hi\\"\\nbye"  # type: str\n')
        self.assertEqual(entries["MSG"].default, 'say "hi"\nbye')

    def test_unquoted_inline_comment_boundaries(self) -> None:
        self.assertEqual(parse_env_example("TAG=a#b # note\n")["TAG"].default, "a#b")
        empty = parse_env_example("WORKERS=# type: int\n")["WORKERS"]
        self.assertEqual((empty.default, empty.type), ("", "int"))

    def test_comment_only_and_blank_lines_are_ignored(self) -> None:
        self.assertEqual(parse_env_example("# KEY=value\n\n   \n  # type: int\n"), {})

    def test_malformed_input_raises(self) -> None:
        for text in (
            "NOT AN ENTRY\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            "A=1 # type: float\n",
            'A="open\n',
            "A='open\n",
            'A="x" trailing\n',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_entry_repr_hides_example_value(self) -> None:
        entry = parse_env_example("API_TOKEN=hunter2\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(entry))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", BASE_URL="not a url", SESSION_SIGNER="")
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "BASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
            ],
        )
        self.assertIn("'eighty'", diagnostics[2].message)

    def test_valid_type_variants(self) -> None:
        contract = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for n, b, u in (("-3", "YES", "postgres://db:5432/app"), ("+0", "off", "http://localhost")):
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": u}), [])

    def test_diagnostics_are_sorted_by_kind_then_key(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA_KEY="1")
        del candidate["APP_NAME"]
        kinds = [d.kind for d in check_env_contract(EXAMPLE, candidate)]
        self.assertEqual(kinds, [MISSING, EXTRA, TYPE_MISMATCH])

    def test_deterministic_regardless_of_candidate_order(self) -> None:
        candidate = dict(VALID, PORT="x", B_EXTRA="1", A_EXTRA="2")
        reversed_candidate = dict(reversed(list(candidate.items())))
        self.assertEqual(check_env_contract(EXAMPLE, candidate), check_env_contract(EXAMPLE, reversed_candidate))

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_key_names(self) -> None:
        for key in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AWS_ACCESS_KEY_ID", "AUTH"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_key(key))
        for key in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "AUTHOR_NAME", "TOKENIZER_MODEL"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_key(key))

    def test_secret_annotated_value_is_masked(self) -> None:
        diagnostics = check_env_contract("SESSION_SIGNER=x # type: secret\n", {"SESSION_SIGNER": ""})
        self.assertEqual(len(diagnostics), 1)
        self.assertTrue(diagnostics[0].message.endswith(f"got {MASK}"))

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(len(diagnostics), 1)
        self.assertIn(MASK, diagnostics[0].message)
        self.assertNotIn(raw, diagnostics[0].message)

    def test_raw_values_never_appear_in_any_output(self) -> None:
        raw_values = ["hunter2", "s3cr3t-" + "value", "tok" + "en-xyz"]
        contract = "API_TOKEN=x # type: url\nPRIVATE_KEY=x # type: int\nPLAIN=x # type: bool\n"
        candidate = {
            "API_TOKEN": raw_values[0],
            "PRIVATE_KEY": raw_values[1],
            "STRAY_PASSWORD": raw_values[2],
            "STRAY_PLAIN": raw_values[2],
        }
        diagnostics = check_env_contract(contract, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (MISSING, "PLAIN"),
                (EXTRA, "STRAY_PASSWORD"),
                (EXTRA, "STRAY_PLAIN"),
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "PRIVATE_KEY"),
            ],
        )
        rendered = format_diagnostics(diagnostics) + repr(diagnostics) + repr([d.to_dict() for d in diagnostics])
        for raw in raw_values:
            with self.subTest(raw=raw):
                self.assertNotIn(raw, rendered)
        self.assertIn(MASK, format_diagnostics(diagnostics))

    def test_non_sensitive_values_are_shown(self) -> None:
        diagnostics = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertEqual(
            format_diagnostics(diagnostics),
            "type_mismatch: PORT has type int: expected an integer, got 'abc'",
        )


if __name__ == "__main__":
    unittest.main()
