import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_m23_b00 import (
    MASK,
    EnvDiagnostic,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app # not a comment"
PORT=8000  # type: int
DEBUG=false # type: bool optional
API_URL='https://api.example.test/v1'  # type: url
API_TOKEN=   # type: secret
DB_PASSWORD=changeme
GREETING="say \\"hi\\"\\n" # plain comment
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.test/v2",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hello",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_values_comments_and_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "API_TOKEN", "DB_PASSWORD", "GREETING"],
        )
        self.assertEqual(entries["APP_NAME"].default, "demo app # not a comment")
        self.assertIsNone(entries["APP_NAME"].type)
        self.assertEqual(entries["PORT"].default, "8000")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].line, 3)
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertTrue(entries["PORT"].required)
        self.assertEqual(entries["API_URL"].default, "https://api.example.test/v1")
        self.assertEqual(entries["API_URL"].type, "url")
        self.assertEqual(entries["API_TOKEN"].default, "")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertEqual(entries["GREETING"].default, 'say "hi"\n')
        self.assertIsNone(entries["GREETING"].type)

    def test_hash_handling_in_bare_values(self) -> None:
        entries = parse_env_example("EMPTY=# type: int\nTAG=a#b # type: secret\n")
        self.assertEqual(entries["EMPTY"].default, "")
        self.assertEqual(entries["EMPTY"].type, "int")
        self.assertEqual(entries["TAG"].default, "a#b")
        self.assertEqual(entries["TAG"].type, "secret")

    def test_sensitive_property(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertTrue(entries["API_TOKEN"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)

    def test_default_not_in_repr(self) -> None:
        entries = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", repr(entries["DB_PASSWORD"]))

    def test_malformed_input_raises_with_line_number(self) -> None:
        cases = {
            "A=1\nNOEQUALS\n": "line 2: expected KEY=VALUE",
            "1BAD=x\n": "line 1: invalid key name",
            "A=1\nA=2\n": "line 2: duplicate key A",
            "A=1 # type: float\n": "line 1: unknown type 'float'",
            'A="open\n': "line 1: unterminated double-quoted value",
            "A='open\n": "line 1: unterminated single-quoted value",
            'A="x" trailing\n': "line 1: unexpected text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(message, str(ctx.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_key_may_be_absent_or_empty(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])
        candidate["DEBUG"] = ""
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["API_TOKEN"]
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate),
            [
                EnvDiagnostic("API_TOKEN", "missing", "API_TOKEN is required but not set"),
                EnvDiagnostic("PORT", "missing", "PORT is required but not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZEBRA="1", STRIPE_SECRET="hunter2")
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.key, d.code) for d in diagnostics],
            [("STRIPE_SECRET", "extra"), ("ZEBRA", "extra")],
        )
        self.assertNotIn("hunter2", format_diagnostics(diagnostics))

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", API_URL="not a url")
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate),
            [
                EnvDiagnostic("API_URL", "type_mismatch", "API_URL expected url, got 'not a url'"),
                EnvDiagnostic("DEBUG", "type_mismatch", "DEBUG expected bool, got 'maybe'"),
                EnvDiagnostic("PORT", "type_mismatch", "PORT expected int, got 'eighty'"),
            ],
        )

    def test_type_checks_accept_valid_forms(self) -> None:
        contract = "N=1 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for n, b, u in [("-3", "YES", "postgres://db:5432/app"), ("+0", "off", "http://h")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": u}), [])

    def test_empty_required_secret_is_type_mismatch(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, dict(VALID, API_TOKEN=""))
        self.assertEqual(
            diagnostics,
            [EnvDiagnostic("API_TOKEN", "type_mismatch", f"API_TOKEN expected secret, got {MASK}")],
        )

    def test_combined_output_is_sorted_and_deterministic(self) -> None:
        candidate = {"PORT": "x", "EXTRA": "1", "API_URL": "https://h", "DB_PASSWORD": "p"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.key, d.code) for d in first],
            [
                ("API_TOKEN", "missing"),
                ("APP_NAME", "missing"),
                ("EXTRA", "extra"),
                ("GREETING", "missing"),
                ("PORT", "type_mismatch"),
            ],
        )

    def test_non_string_candidate_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))  # type: ignore[dict-item]


class TestSecretMasking(unittest.TestCase):
    def test_non_sensitive_value_is_shown(self) -> None:
        diagnostics = check_env_contract("COUNT=1 # type: int\n", {"COUNT": "hunter2"})
        self.assertIn("'hunter2'", format_diagnostics(diagnostics))

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "hunter2-" + "x" * 8
        contract = "DB_PASSWORD=1 # type: int\nAPI_KEY=x # type: url\nAUTH_TOKEN=1 # type: bool\n"
        candidate = {"DB_PASSWORD": raw, "API_KEY": raw, "AUTH_TOKEN": raw}
        diagnostics = check_env_contract(contract, candidate)
        self.assertEqual(len(diagnostics), 3)
        output = format_diagnostics(diagnostics)
        self.assertNotIn(raw, output)
        self.assertNotIn(raw, repr(diagnostics))
        for diagnostic in diagnostics:
            self.assertTrue(diagnostic.message.endswith(f"got {MASK}"))

    def test_secret_type_masks_non_sensitive_name(self) -> None:
        contract = "SIGNING_SEED=  # type: secret\n"
        diagnostics = check_env_contract(contract, {"SIGNING_SEED": ""})
        self.assertEqual(str(diagnostics[0]), f"type_mismatch: SIGNING_SEED expected secret, got {MASK}")

    def test_is_sensitive_name(self) -> None:
        for name in ["PASSWORD", "db_password", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "PRIVATE_PEM"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "MONKEY", "DEBUG", "TOKENIZER_MODEL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
