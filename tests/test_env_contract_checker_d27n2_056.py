import unittest

from repo_ready.env_contract_checker_d27n2_056 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000  # type: int, optional
export DEBUG="false"  # type: bool

APP_NAME='Repo Ready'
SESSION_KEY=  # type: secret
GITHUB_TOKEN=
"""

VALID = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "PORT": "8080",
    "DEBUG": "true",
    "APP_NAME": "repo-ready",
    "SESSION_KEY": "hunter2",
    "GITHUB_TOKEN": "tok-" + "abc" * 4,
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_types_and_optional_flags(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(s.name, s.type, s.required, s.line) for s in specs],
            [
                ("DATABASE_URL", "url", True, 2),
                ("PORT", "int", False, 3),
                ("DEBUG", "bool", True, 4),
                ("APP_NAME", "string", True, 6),
                ("SESSION_KEY", "secret", True, 7),
                ("GITHUB_TOKEN", "string", True, 8),
            ],
        )

    def test_unquotes_values_and_strips_inline_comments(self) -> None:
        specs = {s.name: s for s in parse_env_example(EXAMPLE)}
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["APP_NAME"].default, "Repo Ready")
        self.assertEqual(specs["SESSION_KEY"].default, "")

    def test_quoted_value_keeps_hash_and_escapes(self) -> None:
        (spec,) = parse_env_example('GREETING="say \\"hi\\" # not a comment"  # type: string\n')
        self.assertEqual(spec.default, 'say "hi" # not a comment')
        self.assertEqual(spec.type, "string")

    def test_single_quotes_are_literal(self) -> None:
        (spec,) = parse_env_example("PATTERN='a\\nb'\n")
        self.assertEqual(spec.default, "a\\nb")

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        (spec,) = parse_env_example("COLOR=#fff # type: string\n")
        self.assertEqual(spec.default, "#fff")
        (spec,) = parse_env_example("COLOR=a#b\n")
        self.assertEqual(spec.default, "a#b")

    def test_empty_value_with_comment(self) -> None:
        (spec,) = parse_env_example("TIMEOUT= # type: int\n")
        self.assertEqual((spec.default, spec.type), ("", "int"))
        self.assertEqual(parse_env_example('NAME= "x"\n')[0].default, "x")

    def test_type_annotation_is_case_insensitive(self) -> None:
        (spec,) = parse_env_example("RETRIES=3 # TYPE: INT\n")
        self.assertEqual(spec.type, "int")

    def test_rejects_malformed_lines(self) -> None:
        for text in ("JUST_A_WORD\n", "1BAD=x\n", 'Q="open\n', 'Q="x" trailing\n'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_rejects_unknown_type_and_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("X=1 # type: float\n")
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key X"):
            parse_env_example("X=1\nX=2\n")

    def test_errors_never_quote_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_SECRET="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_repr_hides_default(self) -> None:
        (spec,) = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", repr(spec))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        result = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())
        self.assertEqual(result.format(), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "PORT"}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("APP_NAME", "DEBUG")}
        result = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(result.ok)
        self.assertEqual(
            result.diagnostics,
            (
                Diagnostic("missing", "APP_NAME", "required key is not set"),
                Diagnostic("missing", "DEBUG", "required key is not set"),
            ),
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in result.diagnostics], [("extra", "ALPHA"), ("extra", "ZETA")])

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [d.format() for d in result.diagnostics],
            [
                "type_mismatch: DATABASE_URL: expected url, got 'localhost'",
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_accepted_type_values(self) -> None:
        cases = {
            "int": ["0", "-12", "+7"],
            "bool": ["TRUE", "no", "1", "off"],
            "url": ["https://example.com/x", "redis://cache:6379/0"],
            "secret": ["hunter2"],
        }
        for type_name, values in cases.items():
            for value in values:
                with self.subTest(type=type_name, value=value):
                    result = check_env_contract(f"X= # type: {type_name}\n", {"X": value})
                    self.assertTrue(result.ok)

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        result = check_env_contract(EXAMPLE, dict(VALID, SESSION_KEY=""))
        self.assertEqual(result.format(), f"type_mismatch: SESSION_KEY: expected secret, got {MASK}")

    def test_diagnostics_are_ordered_by_kind_then_key(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([d.kind for d in result.diagnostics], ["missing", "extra", "type_mismatch"])
        self.assertEqual(check_env_contract(EXAMPLE, candidate), result)


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "STRIPE_APIKEY", "client_secret", "AUTH"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "AUTHOR_NAME", "KEYBOARD_LAYOUT", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value(EnvVarSpec("X", "secret"), "hunter2"), MASK)
        self.assertEqual(mask_value(EnvVarSpec("DB_PASSWORD", "int"), "hunter2"), MASK)
        self.assertEqual(mask_value(EnvVarSpec("PORT", "int"), "abc"), "'abc'")

    def test_secret_values_never_appear_in_output(self) -> None:
        raw = "hunter2-" + "x" * 8
        example = "DB_PASSWORD=  # type: int\nSIGNING=  # type: secret\nAPI_TOKEN=  # type: url\n"
        candidate = {"DB_PASSWORD": raw, "SIGNING": "", "API_TOKEN": raw, "LEAKED_SECRET": raw, "OTHER": raw}
        result = check_env_contract(example, candidate)
        self.assertEqual(len(result.diagnostics), 5)
        rendered = result.format() + repr(result)
        self.assertNotIn(raw, rendered)
        self.assertNotIn("hunter2", rendered)
        self.assertIn(f"DB_PASSWORD: expected int, got {MASK}", rendered)
        self.assertIn(f"API_TOKEN: expected url, got {MASK}", rendered)


if __name__ == "__main__":
    unittest.main()
