import textwrap
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d26o8b_142 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvDiagnostic,
    EnvSpec,
    check_env_contract,
    check_env_example,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="demo app"  # display name

    export PORT=8080 # type: int
    DEBUG=false # type: bool
    SERVICE_URL='https://example.invalid/api' # type: url
    SIGNING_MATERIAL= # type: secret
    DB_PASSWORD=changeme
    LOG_LEVEL=info # optional
    TIMEOUT=30 # type: int, optional
    """
)

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "SERVICE_URL": "http://localhost:8000",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SIGNING_MATERIAL", "DB_PASSWORD", "LOG_LEVEL", "TIMEOUT"],
        )
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", None, True, 2, "demo app"))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual(specs["SERVICE_URL"].default, "https://example.invalid/api")
        self.assertEqual(specs["SIGNING_MATERIAL"].type, "secret")
        self.assertEqual(specs["SIGNING_MATERIAL"].default, "")
        self.assertIsNone(specs["DB_PASSWORD"].type)

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["TIMEOUT"].required)
        self.assertEqual(specs["TIMEOUT"].type, "int")
        self.assertTrue(specs["PORT"].required)

    def test_hash_inside_quotes_and_words_is_part_of_value(self) -> None:
        specs = parse_env_example('COLOR="#ff0000" # type: secret\nTAG=a#b\nESC="say \\"hi\\""\n')
        self.assertEqual(specs["COLOR"].default, "#ff0000")
        self.assertEqual(specs["COLOR"].type, "secret")
        self.assertEqual(specs["TAG"].default, "a#b")
        self.assertIsNone(specs["TAG"].type)
        self.assertEqual(specs["ESC"].default, 'say "hi"')

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("PORT=1 # type: INT")["PORT"].type, "int")

    def test_empty_text(self) -> None:
        self.assertEqual(parse_env_example("\n# only comments\n"), {})

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float")

    def test_malformed_lines_raise(self) -> None:
        for text in ("NOT_AN_ASSIGNMENT", "1BAD=x", "=x"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "expected KEY=value"):
                parse_env_example(text)

    def test_unterminated_quote_raises_without_value(self) -> None:
        with self.assertRaises(ValueError) as context:
            parse_env_example('API_TOKEN="hunter2')
        self.assertIn("unterminated", str(context.exception))
        self.assertNotIn("hunter2", str(context.exception))

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "after quoted value"):
            parse_env_example('NAME="a" b')

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key PORT"):
            parse_env_example("PORT=1\nPORT=2\n")

    def test_spec_repr_hides_default_and_is_frozen(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2 # type: secret")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))
        with self.assertRaises(FrozenInstanceError):
            spec.name = "OTHER"  # type: ignore[misc]


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_example(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_diagnostics([]), "")

    def test_optional_keys_may_be_set_or_absent(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug", TIMEOUT="5")
        self.assertEqual(check_env_example(EXAMPLE, env), [])

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "APP_NAME")}
        diagnostics = check_env_example(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertEqual(diagnostics[1].message, "PORT is required by .env.example but not set")

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        diagnostics = check_env_example(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])
        self.assertEqual(diagnostics[0].value, "")

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SERVICE_URL="not a url", TIMEOUT="1.5")
        diagnostics = check_env_example(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key, d.value) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DEBUG", "maybe"),
                (TYPE_MISMATCH, "PORT", "eighty"),
                (TYPE_MISMATCH, "SERVICE_URL", "not a url"),
                (TYPE_MISMATCH, "TIMEOUT", "1.5"),
            ],
        )
        self.assertEqual(diagnostics[1].message, "PORT must be of type int, got 'eighty'")

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-12", "B": "yes", "U": "postgres://db.internal:5432/app"},
            {"N": "+3", "B": "Off", "U": "redis://cache"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_empty_secret_is_type_mismatch(self) -> None:
        diagnostics = check_env_example(EXAMPLE, dict(VALID_ENV, SIGNING_MATERIAL=""))
        self.assertEqual([(d.kind, d.key, d.value) for d in diagnostics], [(TYPE_MISMATCH, "SIGNING_MATERIAL", MASK)])

    def test_diagnostics_are_sorted_and_independent_of_input_order(self) -> None:
        env = {"EXTRA": "x", "PORT": "nope", **{k: v for k, v in VALID_ENV.items() if k not in ("PORT", "DEBUG")}}
        forward = check_env_example(EXAMPLE, env)
        backward = check_env_example(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(forward, backward)
        self.assertEqual([d.kind for d in forward], [MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH])
        self.assertEqual(
            format_diagnostics(forward),
            "missing_key: DEBUG is required by .env.example but not set\n"
            "extra_key: EXTRA is set but not documented in .env.example\n"
            "type_mismatch: PORT must be of type int, got 'nope'",
        )

    def test_non_string_values_raise_without_value(self) -> None:
        with self.assertRaises(TypeError) as context:
            check_env_example(EXAMPLE, dict(VALID_ENV, PORT=8080))
        self.assertIn("PORT", str(context.exception))
        self.assertNotIn("8080", str(context.exception))
        with self.assertRaises(TypeError):
            check_env_example(EXAMPLE, {1: "x"})

    def test_diagnostic_to_dict(self) -> None:
        diagnostic = EnvDiagnostic(EXTRA_KEY, "X", "msg")
        self.assertEqual(diagnostic.to_dict(), {"kind": EXTRA_KEY, "key": "X", "message": "msg", "value": ""})


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER", "SESSION_SALT"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "SERVICE_URL", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("SIGNING_MATERIAL=placeholder # type: secret\nLICENSE_ID= # type: secret\n")
        self.assertFalse(is_sensitive_name("LICENSE_ID"))
        diagnostics = check_env_contract(specs, {"SIGNING_MATERIAL": raw, "LICENSE_ID": ""})
        self.assertEqual([(d.key, d.value) for d in diagnostics], [("LICENSE_ID", MASK)])
        self.assertEqual(diagnostics[0].message, f"LICENSE_ID must be of type secret, got {MASK!r}")
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_sensitive_named_typed_value_is_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD_ROTATION_DAYS=30 # type: int\nAPI_TOKEN_URL=x # type: url\n")
        diagnostics = check_env_contract(specs, {"DB_PASSWORD_ROTATION_DAYS": raw, "API_TOKEN_URL": raw})
        self.assertEqual(len(diagnostics), 2)
        for diagnostic in diagnostics:
            self.assertEqual(diagnostic.value, MASK)
            self.assertIn(repr(MASK), diagnostic.message)
            self.assertNotIn(raw, repr(diagnostic))
            self.assertNotIn(raw, str(diagnostic.to_dict()))
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_mask_does_not_reveal_length(self) -> None:
        specs = parse_env_example("SECRET_COUNT=1 # type: int")
        short = check_env_contract(specs, {"SECRET_COUNT": "a"})
        long = check_env_contract(specs, {"SECRET_COUNT": "a" * 64})
        self.assertEqual(short, long)

    def test_extra_and_missing_keys_never_show_values(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_example(EXAMPLE, {"UNDOCUMENTED_TOKEN": raw, "PLAIN_EXTRA": raw})
        rendered = format_diagnostics(diagnostics)
        self.assertIn("UNDOCUMENTED_TOKEN", rendered)
        self.assertIn("PLAIN_EXTRA", rendered)
        self.assertNotIn(raw, rendered)
        self.assertNotIn("changeme", rendered)

    def test_non_sensitive_values_are_shown(self) -> None:
        diagnostics = check_env_example(EXAMPLE, dict(VALID_ENV, PORT="abc"))
        self.assertEqual(diagnostics[0].value, "abc")


if __name__ == "__main__":
    unittest.main()
