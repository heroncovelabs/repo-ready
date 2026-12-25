import unittest

from repo_ready.env_contract_checker_d25o4_018 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost/app' # type: url
SIGNING_SALT=changeme # type: secret
API_TOKEN=
FEATURE_X=on # type: bool optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_SALT": "hunter2",
    "API_TOKEN": "hunter3",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_types_defaults_and_requiredness(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "API_TOKEN", "FEATURE_X"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo"))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual((specs["DEBUG"].type, specs["DEBUG"].default), ("bool", "false"))
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(specs["SIGNING_SALT"].type, "secret")
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertFalse(specs["FEATURE_X"].required)
        self.assertTrue(specs["PORT"].required)

    def test_hash_inside_quotes_is_part_of_value(self) -> None:
        (spec,) = parse_env_example('COLOR="#ff0000 # not a comment" # type: str\n')
        self.assertEqual(spec.default, "#ff0000 # not a comment")

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\" \\n"\nB=\'raw \\"x\\"\'\n')
        self.assertEqual(specs[0].default, 'say "hi" \\n')
        self.assertEqual(specs[1].default, 'raw \\"x\\"')

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        (spec,) = parse_env_example("ANCHOR=page#top\n")
        self.assertEqual(spec.default, "page#top")

    def test_annotation_on_empty_value(self) -> None:
        (spec,) = parse_env_example("WORKERS=# type: int\n")
        self.assertEqual((spec.default, spec.type), ("", "int"))

    def test_plain_comment_is_not_an_annotation(self) -> None:
        (spec,) = parse_env_example("HOST=localhost # the bind host\n")
        self.assertEqual((spec.default, spec.type), ("localhost", "str"))

    def test_malformed_line_reports_line_number_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("A=1\nnot an entry hunter2\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('A="x" y\n')

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_spec_repr_hides_example_value(self) -> None:
        (spec,) = parse_env_example("DB_PASSWORD=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])

    def test_optional_key_may_be_present_and_valid(self) -> None:
        env = {**VALID_ENV, "FEATURE_X": "off"}
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "DEBUG")}
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "DEBUG"), (MISSING, "PORT")])
        self.assertEqual(diagnostics[1].message, "required key 'PORT' is missing")

    def test_extra_undocumented_keys(self) -> None:
        env = {**VALID_ENV, "ZED": "1", "LEGACY_MODE": "yes"}
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "LEGACY_MODE"), (EXTRA, "ZED")])
        self.assertIsNone(diagnostics[0].value)

    def test_type_mismatches(self) -> None:
        env = {
            **VALID_ENV,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
            "SIGNING_SALT": "",
            "FEATURE_X": "2",
        }
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "FEATURE_X"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SALT"),
            ],
        )
        by_key = {d.key: d for d in diagnostics}
        self.assertEqual(by_key["PORT"].message, "key 'PORT' has value 'eighty': expected an integer (int)")
        self.assertEqual(by_key["PORT"].value, "'eighty'")

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for number in ("0", "-12", "+7"):
            for flag in ("TRUE", "No", "1", "off"):
                env = {"N": number, "B": flag, "U": "https://example.com/x"}
                self.assertEqual(check_env_contract(specs, env), [], (number, flag))

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2", "DEBUG": "true"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(reversed(self.specs), dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.kind, d.key) for d in first],
            [
                (MISSING, "API_TOKEN"),
                (MISSING, "APP_NAME"),
                (MISSING, "DATABASE_URL"),
                (MISSING, "SIGNING_SALT"),
                (EXTRA, "AAA"),
                (EXTRA, "ZZZ"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {**VALID_ENV, "PORT": 8080})


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "apikey", "DB_PASSWORD", "GITHUB_TOKEN", "CLIENT_SECRET", "KEY", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY_COUNT", "DATABASE_URL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_SALT=x # type: secret\n")
        self.assertEqual(check_env_contract(specs, {"SIGNING_SALT": "hunter2"}), [])
        (diagnostic,) = check_env_contract(specs, {"SIGNING_SALT": ""})
        self.assertEqual(diagnostic.value, MASK)
        self.assertIn(MASK, diagnostic.message)

    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example("DB_PASSWORD=x # type: int\nSESSION_TOKEN=x # type: url\n")
        raw_password = "hunter" + "2"
        raw_token = "tok-" + "abcd" * 3
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": raw_password, "SESSION_TOKEN": raw_token})
        self.assertEqual([d.kind for d in diagnostics], [TYPE_MISMATCH, TYPE_MISMATCH])
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw_password, output)
        self.assertNotIn(raw_token, output)
        self.assertEqual([d.value for d in diagnostics], [MASK, MASK])

    def test_raw_values_never_appear_in_any_output(self) -> None:
        specs = parse_env_example(EXAMPLE)
        secrets = {"SIGNING_SALT": "", "API_TOKEN": "hunter2", "STRAY_SECRET": "hunter9"}
        env = {**VALID_ENV, **secrets, "PORT": "abc"}
        diagnostics = check_env_contract(specs, env)
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        for value in ("hunter2", "hunter9"):
            self.assertNotIn(value, output)
        self.assertIn("'abc'", output)

    def test_format_diagnostics(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        text = format_diagnostics(check_env_contract(specs, {"PORT": "x", "OTHER": "y"}))
        self.assertEqual(
            text,
            "extra: key 'OTHER' is not documented in .env.example\n"
            "type_mismatch: key 'PORT' has value 'x': expected an integer (int)",
        )


if __name__ == "__main__":
    unittest.main()
