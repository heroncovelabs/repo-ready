import unittest

from repo_ready.env_contract_checker_d25o4_054 import (
    MASK,
    EnvDiagnostic,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name
PORT=8000  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db'  # type: url
API_TOKEN=  # type: secret

LOG_FORMAT=json#compact
"""


def _codes(diagnostics: list[EnvDiagnostic]) -> list[tuple[str, str]]:
    return [(d.key, d.code) for d in diagnostics]


class ParseEnvExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "LOG_FORMAT"],
        )

    def test_types_and_required(self) -> None:
        self.assertEqual(self.entries["PORT"], EnvEntry("PORT", "int", True, 3, "8000"))
        self.assertEqual(self.entries["DEBUG"].type, "bool")
        self.assertFalse(self.entries["DEBUG"].required)
        self.assertEqual(self.entries["DATABASE_URL"].type, "url")
        self.assertEqual(self.entries["API_TOKEN"].type, "secret")
        self.assertEqual(self.entries["APP_NAME"].type, "str")

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.entries["APP_NAME"].default, "demo app")
        self.assertEqual(self.entries["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.entries["API_TOKEN"].default, "")
        self.assertEqual(self.entries["LOG_FORMAT"].default, "json#compact")

    def test_double_quoted_escapes_and_hash(self) -> None:
        entries = parse_env_example('GREETING="say \\"hi\\" # not a comment"  # type: secret\n')
        self.assertEqual(entries["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(entries["GREETING"].type, "secret")

    def test_single_quotes_are_literal(self) -> None:
        entries = parse_env_example("PATTERN='a\\nb'\n")
        self.assertEqual(entries["PATTERN"].default, "a\\nb")

    def test_default_not_in_repr(self) -> None:
        entries = parse_env_example("DB_PASSWORD=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(entries))

    def test_errors_name_line(self) -> None:
        cases = {
            "A=1\nnot a declaration\n": "line 2",
            "A=1\nA=2\n": "duplicate key A",
            "A=1  # type: float\n": "unknown type 'float'",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "1BAD=x\n": "line 1",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_parse_is_deterministic(self) -> None:
        self.assertEqual(parse_env_example(EXAMPLE), parse_env_example(EXAMPLE))


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)
        self.valid = {
            "APP_NAME": "demo",
            "PORT": "8080",
            "DEBUG": "TRUE",
            "DATABASE_URL": "https://db.example.com:5432/app",
            "API_TOKEN": "hunter2",
            "LOG_FORMAT": "text",
        }

    def test_valid_config(self) -> None:
        self.assertEqual(check_env_contract(self.entries, self.valid), [])
        self.assertEqual(format_diagnostics([]), "OK")

    def test_optional_key_may_be_absent(self) -> None:
        del self.valid["DEBUG"]
        self.assertEqual(check_env_contract(self.entries, self.valid), [])

    def test_missing_required_keys(self) -> None:
        del self.valid["PORT"]
        del self.valid["API_TOKEN"]
        diagnostics = check_env_contract(self.entries, self.valid)
        self.assertEqual(_codes(diagnostics), [("API_TOKEN", "missing"), ("PORT", "missing")])
        self.assertEqual(diagnostics[1].message, "PORT: required int key is missing")

    def test_extra_undocumented_keys(self) -> None:
        self.valid["EXTRA_FLAG"] = "on"
        diagnostics = check_env_contract(self.entries, self.valid)
        self.assertEqual(_codes(diagnostics), [("EXTRA_FLAG", "undocumented")])
        self.assertIn("'on'", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        self.valid.update(PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", API_TOKEN="")
        diagnostics = check_env_contract(self.entries, self.valid)
        self.assertEqual(
            _codes(diagnostics),
            [
                ("API_TOKEN", "type_mismatch"),
                ("DATABASE_URL", "type_mismatch"),
                ("DEBUG", "type_mismatch"),
                ("PORT", "type_mismatch"),
            ],
        )
        self.assertEqual(diagnostics[3].message, "PORT: expected int, got 'eighty'")

    def test_valid_type_variants(self) -> None:
        for port in ("0", "-1", "+42"):
            for debug in ("yes", "Off", "1"):
                with self.subTest(port=port, debug=debug):
                    self.valid.update(PORT=port, DEBUG=debug)
                    self.assertEqual(check_env_contract(self.entries, self.valid), [])

    def test_output_is_sorted_and_deterministic(self) -> None:
        candidate = {"ZED": "1", "AAA": "2", "PORT": "x"}
        first = check_env_contract(self.entries, candidate)
        second = check_env_contract(self.entries, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "SECRET_KEY", "AWS_SECRET", "AUTH"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive(key))
        for key in ("PORT", "MONKEY", "AUTHOR", "KEYBOARD_LAYOUT"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive(key))

    def test_secret_annotated_value_masked_on_type_error(self) -> None:
        raw = "s3cr3t-" + "value" * 3
        # PIN has an innocuous name; its secret annotation alone must trigger masking.
        entries = parse_env_example("SIGNING=  # type: secret\nPIN=1234  # type: secret\n")
        self.assertFalse(is_sensitive("PIN"))
        diagnostics = check_env_contract(entries, {"SIGNING": raw, "PIN": ""})
        self.assertEqual(_codes(diagnostics), [("PIN", "type_mismatch")])
        self.assertIn(MASK, diagnostics[0].message)
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_sensitive_name_masked_on_type_error(self) -> None:
        raw = "not-a-number-" + "x" * 8
        entries = parse_env_example("TOKEN_TTL=60  # type: int\n")
        diagnostics = check_env_contract(entries, {"TOKEN_TTL": raw})
        self.assertEqual(diagnostics[0].message, f"TOKEN_TTL: expected int, got {MASK}")
        self.assertNotIn(raw, repr(diagnostics))

    def test_undocumented_sensitive_value_masked(self) -> None:
        raw = "ghp_" + "Ab1" * 12
        diagnostics = check_env_contract({}, {"STRAY_TOKEN": raw, "STRAY_PASSWORD": "hunter2"})
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw, output)
        self.assertNotIn("hunter2", output)
        self.assertEqual(output.count(MASK), 4)

    def test_non_sensitive_values_shown(self) -> None:
        diagnostics = check_env_contract({}, {"REGION": "eu-west-1"})
        self.assertEqual(
            format_diagnostics(diagnostics),
            "[undocumented] REGION: undocumented key not in .env.example (value 'eu-west-1')",
        )


if __name__ == "__main__":
    unittest.main()
