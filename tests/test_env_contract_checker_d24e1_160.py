import unittest

from repo_ready.env_contract_checker_d24e1_160 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # plain string
PORT=8080  # type: int
DEBUG='false' # type: bool
DATABASE_URL=postgres://localhost/app # type: url
API_TOKEN= # type: secret
SIGNING_SALT=changeme
LOG_LEVEL=info # type: str, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "API_TOKEN": "hunter2",
    "SIGNING_SALT": "pepper",
}


class TestParse(unittest.TestCase):
    def test_parses_types_quotes_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(s.name, s.type, s.required, s.example) for s in specs],
            [
                ("APP_NAME", "str", True, "demo app"),
                ("PORT", "int", True, "8080"),
                ("DEBUG", "bool", True, "false"),
                ("DATABASE_URL", "url", True, "postgres://localhost/app"),
                ("API_TOKEN", "secret", True, ""),
                ("SIGNING_SALT", "str", True, "changeme"),
                ("LOG_LEVEL", "str", False, "info"),
            ],
        )
        self.assertEqual(specs[1].line, 3)

    def test_hash_inside_quotes_and_unquoted_words(self) -> None:
        specs = parse_env_example(
            'A="x # y"  # type: secret\nB=a#b\nC="line\\n\\"q\\""\n'
        )
        self.assertEqual(specs[0].example, "x # y")
        self.assertEqual(specs[0].type, "secret")
        self.assertEqual(specs[1].example, "a#b")
        self.assertEqual(specs[2].example, 'line\n"q"')

    def test_single_quotes_are_literal(self) -> None:
        (spec,) = parse_env_example("A='a\\nb' # type: str\n")
        self.assertEqual(spec.example, "a\\nb")

    def test_malformed_input_raises(self) -> None:
        for text in (
            "NOT A PAIR\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            'A="open\n',
            'A="x" trailing\n',
            "A=1 # type: float\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_example_value_hidden_from_repr(self) -> None:
        (spec,) = parse_env_example("API_TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(
            check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": "debug"}), []
        )

    def test_accepts_parsed_specs(self) -> None:
        specs = (EnvVarSpec("PORT", "int"),)
        self.assertEqual(check_env_contract(specs, {"PORT": "1"}), [])

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate),
            [Diagnostic("missing", "PORT", "PORT: required key is missing")],
        )

    def test_extra_undocumented_key(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "STRAY": "1"})
        self.assertEqual(
            diagnostics,
            [Diagnostic("extra", "STRAY", "STRAY: key is not documented in .env.example")],
        )

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
            "LOG_LEVEL": "anything",
        }
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertEqual(diagnostics[2].message, "PORT: expected int, got 'eighty'")

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "API_TOKEN": ""})
        self.assertEqual(
            diagnostics,
            [Diagnostic("type_mismatch", "API_TOKEN", f"API_TOKEN: expected secret, got {MASK}")],
        )

    def test_output_is_deterministic_and_sorted(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "AAA": "1"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_secret_annotated_value_is_masked(self) -> None:
        (spec,) = parse_env_example("OPAQUE=x # type: secret\n")
        self.assertTrue(spec.sensitive)
        diagnostics = check_env_contract((spec,), {"OPAQUE": ""})
        self.assertEqual(
            format_diagnostics(diagnostics),
            f"type_mismatch: OPAQUE: expected secret, got {MASK}",
        )

    def test_realistic_credential_never_rendered(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        contract = "AWS_ACCESS_KEY_ID=x # type: url\n"
        diagnostics = check_env_contract(
            contract, {"AWS_ACCESS_KEY_ID": raw, "AWS_SECRET_ACCESS_KEY": raw}
        )
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertEqual(len(diagnostics), 2)
        self.assertNotIn(raw, rendered)

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "hunter2-not-a-number"
        contract = "DB_PASSWORD=x # type: int\nSESSION_TTL=1 # type: int\n"
        diagnostics = check_env_contract(
            contract, {"DB_PASSWORD": raw, "SESSION_TTL": raw, "EXTRA_TOKEN": raw}
        )
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertEqual(len(diagnostics), 3)
        self.assertNotIn("hunter2", rendered)
        self.assertIn(f"DB_PASSWORD: expected int, got {MASK}", rendered)

    def test_format_diagnostics(self) -> None:
        diagnostics = check_env_contract("PORT=1 # type: int\n", {})
        self.assertEqual(
            format_diagnostics(diagnostics), "missing: PORT: required key is missing"
        )


if __name__ == "__main__":
    unittest.main()
