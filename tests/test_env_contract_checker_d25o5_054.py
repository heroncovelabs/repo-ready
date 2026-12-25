import unittest

from repo_ready.env_contract_checker_d25o5_054 import (
    MASK,
    Diagnostic,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # not a comment"
PORT=8080            # type: int
DEBUG=false          # type: bool, optional
API_URL='https://example.invalid/v1'  # type: url
DB_PASSWORD=         # type: secret
SESSION_TOKEN=changeme
GREETING="say \\"hi\\""
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://example.invalid/v1",
    "DB_PASSWORD": "hunter2",
    "SESSION_TOKEN": "tok-hunter2",
    "GREETING": "hello",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.contract),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "API_URL",
                "DB_PASSWORD",
                "SESSION_TOKEN",
                "GREETING",
            ],
        )

    def test_quoted_values(self) -> None:
        self.assertEqual(self.contract["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(self.contract["API_URL"].default, "https://example.invalid/v1")
        self.assertEqual(self.contract["GREETING"].default, 'say "hi"')

    def test_type_annotations(self) -> None:
        types = {key: entry.type for key, entry in self.contract.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "API_URL": "url",
                "DB_PASSWORD": "secret",
                "SESSION_TOKEN": "str",
                "GREETING": "str",
            },
        )
        self.assertEqual(self.contract["PORT"].default, "8080")
        self.assertEqual(self.contract["DB_PASSWORD"].default, "")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.contract["DEBUG"].required)
        self.assertTrue(self.contract["PORT"].required)

    def test_bare_value_keeps_hash_without_preceding_space(self) -> None:
        contract = parse_env_example("COLOR=#ff0000 # type: str\n")
        self.assertEqual(contract["COLOR"].default, "#ff0000")

    def test_single_quotes_are_literal(self) -> None:
        contract = parse_env_example("PATTERN='a\\nb'\n")
        self.assertEqual(contract["PATTERN"].default, "a\\nb")

    def test_default_not_in_repr(self) -> None:
        contract = parse_env_example("API_KEY=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(contract["API_KEY"]))

    def test_errors_name_the_line(self) -> None:
        cases = {
            "A=1\nnot an assignment\n": "line 2",
            "A=1\nA=2\n": "duplicate key A",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "A=1 # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.contract, VALID), ())

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertEqual(check_env_contract(self.contract, candidate), ())

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "API_URL")}
        self.assertEqual(
            check_env_contract(self.contract, candidate),
            (
                Diagnostic("API_URL", "missing", "API_URL: required key is missing"),
                Diagnostic("PORT", "missing", "PORT: required key is missing"),
            ),
        )

    def test_extra_keys(self) -> None:
        candidate = dict(VALID, LOG_LEVEL="info")
        self.assertEqual(
            check_env_contract(self.contract, candidate),
            (Diagnostic("LOG_LEVEL", "extra", "LOG_LEVEL: undocumented key (value 'info')"),),
        )

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="80a", DEBUG="maybe", API_URL="not a url", DB_PASSWORD=""
        )
        result = check_env_contract(self.contract, candidate)
        self.assertEqual(
            [(d.key, d.kind) for d in result],
            [
                ("API_URL", "type_mismatch"),
                ("DB_PASSWORD", "type_mismatch"),
                ("DEBUG", "type_mismatch"),
                ("PORT", "type_mismatch"),
            ],
        )
        self.assertEqual(result[3].message, "PORT: expected int, got '80a'")
        self.assertEqual(result[0].message, "API_URL: expected url, got 'not a url'")

    def test_accepted_type_values(self) -> None:
        contract = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for n, b, u in [("-5", "YES", "postgres://db:5432/app"), ("+0", "off", "http://h")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": u}), ())

    def test_result_is_deterministic(self) -> None:
        candidate = dict(VALID, ZED="1", ALPHA="2", PORT="x")
        del candidate["API_URL"]
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(
            check_env_contract(self.contract, candidate),
            check_env_contract(self.contract, reordered),
        )

    def test_non_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.contract, dict(VALID, PORT=8080))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("DB_PASSWORD", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "STRIPE_API_KEY", "KEY"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_name(key))
        for key in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "MONKEY_MODE"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_name(key))

    def test_secret_annotation_marks_entry_sensitive(self) -> None:
        self.assertTrue(EnvEntry("SIGNING_SEED", "secret").sensitive)
        self.assertTrue(EnvEntry("DB_PASSWORD", "str").sensitive)
        self.assertFalse(EnvEntry("SIGNING_SEED", "str").sensitive)

    def test_secret_annotated_value_masked_in_type_mismatch(self) -> None:
        contract = parse_env_example("SIGNING_SEED=1 # type: secret\n")
        result = check_env_contract(contract, {"SIGNING_SEED": ""})
        self.assertEqual(result[0].message, f"SIGNING_SEED: expected secret, got {MASK}")

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        raw = "hunter2"
        contract = parse_env_example("DB_PASSWORD_LENGTH=12 # type: int\nAUTH_RETRIES=3 # type: int\n")
        result = check_env_contract(contract, {"DB_PASSWORD_LENGTH": raw, "AUTH_RETRIES": raw})
        output = format_diagnostics(result)
        self.assertNotIn(raw, output)
        self.assertEqual(output.count(MASK), 2)

    def test_sensitive_extra_key_masked(self) -> None:
        raw = "ghp_" + "hunter2" * 4
        result = check_env_contract({}, {"GITHUB_TOKEN": raw, "REGION": "eu"})
        output = format_diagnostics(result)
        self.assertNotIn(raw, output)
        self.assertEqual(
            output,
            "[extra] GITHUB_TOKEN: undocumented key (value ***)\n"
            "[extra] REGION: undocumented key (value 'eu')",
        )

    def test_no_raw_secret_anywhere_in_full_report(self) -> None:
        contract = parse_env_example(EXAMPLE)
        secrets = ["hunter2-a", "hunter2-b", "hunter2-c"]
        candidate = dict(
            VALID,
            SESSION_TOKEN=secrets[0],
            DB_PASSWORD=secrets[1],
            PRIVATE_KEY_PEM=secrets[2],
        )
        del candidate["PORT"]
        diagnostics = check_env_contract(contract, candidate)
        report = format_diagnostics(diagnostics) + repr(diagnostics)
        for secret in secrets:
            self.assertNotIn(secret, report)
        self.assertIn("PRIVATE_KEY_PEM: undocumented key (value ***)", report)


if __name__ == "__main__":
    unittest.main()
