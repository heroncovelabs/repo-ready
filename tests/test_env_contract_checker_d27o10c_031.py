import unittest

from repo_ready.env_contract_checker_d27o10c_031 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000  # type: int
export DEBUG=false  # type: bool optional
APP_NAME="Repo Ready"  # shown in the UI
API_SIGNING=  # type: secret
DB_PASSWORD='changeme'
GREETING="say \\"hi\\" # not a comment"
COLOR=blue#green
"""

VALID = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "9000",
    "DEBUG": "yes",
    "APP_NAME": "demo",
    "API_SIGNING": "hunter2",
    "DB_PASSWORD": "swordfish",
    "GREETING": "hello",
    "COLOR": "red",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "DATABASE_URL",
                "PORT",
                "DEBUG",
                "APP_NAME",
                "API_SIGNING",
                "DB_PASSWORD",
                "GREETING",
                "COLOR",
            ],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["API_SIGNING"], "secret")
        self.assertEqual(types["APP_NAME"], "str")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_values_quotes_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(self.specs["APP_NAME"].default, "Repo Ready")
        self.assertEqual(self.specs["DB_PASSWORD"].default, "changeme")
        self.assertEqual(self.specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(self.specs["COLOR"].default, "blue#green")
        self.assertEqual(self.specs["API_SIGNING"].default, "")

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["DATABASE_URL"].line, 2)
        self.assertEqual(self.specs["COLOR"].line, 9)

    def test_default_hidden_from_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["DB_PASSWORD"]))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("PORT=1  # type: float\n")

    def test_malformed_lines_rejected_without_echoing_value(self) -> None:
        for text in ("JUST_A_WORD\n", "1BAD=x\n", "A='hunter2\n", "A='x' trailing\n"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])

    def test_optional_key_may_be_absent(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [("missing", "APP_NAME"), ("missing", "PORT")],
        )

    def test_extra_keys(self) -> None:
        candidate = dict(VALID, HOME="/root", EDITOR="vim")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [("extra", "EDITOR"), ("extra", "HOME")],
        )
        self.assertIn("'vim'", diagnostics[0].message)

    def test_allowed_extra_keys_are_ignored(self) -> None:
        candidate = dict(VALID, HOME="/root")
        self.assertEqual(check_env_contract(self.specs, candidate, allowed_extra=["HOME"]), [])

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", API_SIGNING=""
        )
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "API_SIGNING"),
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertIn("expected an integer, got 'eighty'", diagnostics[3].message)

    def test_valid_type_variants(self) -> None:
        for port in ("0", "-1", "+42"):
            self.assertEqual(
                check_env_contract(self.specs, dict(VALID, PORT=port)), [], port
            )
        for flag in ("TRUE", "off", "1", "No"):
            self.assertEqual(
                check_env_contract(self.specs, dict(VALID, DEBUG=flag)), [], flag
            )

    def test_diagnostics_are_deterministic_and_ordered_by_kind(self) -> None:
        candidate = dict(VALID, ZED="1", PORT="x")
        del candidate["APP_NAME"]
        first = check_env_contract(self.specs, candidate)
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            [d.kind for d in first], ["missing", "type_mismatch", "extra"]
        )

    def test_accepts_hand_built_contract(self) -> None:
        contract = {"PORT": EnvVarSpec("PORT", type="int")}
        diagnostics = check_env_contract(contract, {"PORT": "abc"})
        self.assertEqual([d.kind for d in diagnostics], ["type_mismatch"])


class SecretMaskingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(
            "API_SIGNING=  # type: secret\n"
            "DB_PASSWORD=  # type: int\n"
            "PORT=  # type: int\n"
        )
        self.raw = "s3cr3t-" + "value" * 3

    def assert_masked(self, diagnostics) -> None:
        output = format_diagnostics(diagnostics)
        self.assertNotIn(self.raw, output)
        for diagnostic in diagnostics:
            self.assertNotIn(self.raw, repr(diagnostic))
            self.assertNotIn(self.raw, str(diagnostic))
            self.assertEqual(diagnostic.value, MASK)
            self.assertIn(MASK, diagnostic.message)

    def test_secret_annotated_value_masked_in_type_error(self) -> None:
        # WEBHOOK is masked through its annotation even though its name is not sensitive.
        self.assertFalse(is_sensitive_name("WEBHOOK"))
        contract = parse_env_example("WEBHOOK=  # type: secret\n")
        diagnostics = check_env_contract(contract, {"WEBHOOK": ""})
        self.assertEqual([(d.kind, d.value) for d in diagnostics], [("type_mismatch", MASK)])
        self.assertNotIn("''", diagnostics[0].message)

    def test_sensitive_named_value_masked_in_type_error(self) -> None:
        diagnostics = check_env_contract(
            self.specs, {"API_SIGNING": "x", "DB_PASSWORD": self.raw, "PORT": "1"}
        )
        self.assertEqual([d.key for d in diagnostics], ["DB_PASSWORD"])
        self.assert_masked(diagnostics)

    def test_sensitive_named_extra_key_masked(self) -> None:
        candidate = {
            "API_SIGNING": "x",
            "DB_PASSWORD": "1",
            "PORT": "1",
            "GITHUB_TOKEN": self.raw,
            "AWS_SECRET_ACCESS_KEY": self.raw,
        }
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [d.key for d in diagnostics], ["AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN"]
        )
        self.assert_masked(diagnostics)

    def test_non_sensitive_values_are_shown(self) -> None:
        diagnostics = check_env_contract(
            self.specs, {"API_SIGNING": "x", "DB_PASSWORD": "1", "PORT": "abc"}
        )
        self.assertEqual(diagnostics[0].value, "'abc'")

    def test_is_sensitive_name(self) -> None:
        for name in ("API_KEY", "db_password", "SESSION_SECRET", "AUTH_HEADER", "PASSWD"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "DATABASE_URL"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
