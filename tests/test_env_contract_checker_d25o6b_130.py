import unittest

from repo_ready.env_contract_checker_d25o6b_130 import (
    MASK,
    Diagnostic,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL='https://api.example.test' # type: url
SIGNING_SECRET= # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_URL": "https://api.internal.test/v1",
    "SIGNING_SECRET": "hunter2",
    "DB_PASSWORD": "swordfish",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_order_skipping_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_SECRET", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["API_URL"].default, "https://api.example.test")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["SIGNING_SECRET"].default, "")

    def test_type_annotations_and_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SIGNING_SECRET"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["PORT"].line, 3)

    def test_hash_inside_quotes_and_escapes(self) -> None:
        specs = parse_env_example('COLOR="#fff \\"x\\"" # type: secret\nTAG=a#b\n')
        self.assertEqual(specs["COLOR"].default, '#fff "x"')
        self.assertEqual(specs["COLOR"].type, "secret")
        self.assertEqual(specs["TAG"].default, "a#b")

    def test_optional_with_type(self) -> None:
        spec = parse_env_example("WORKERS=4 # type: int, optional\n")["WORKERS"]
        self.assertEqual(spec.type, "int")
        self.assertFalse(spec.required)

    def test_malformed_lines_raise(self) -> None:
        for text in (
            "NO_EQUALS\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            'A="unterminated\n',
            "A='x' trailing\n",
            "A=1 # type: float\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_parse_error_does_not_leak_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("API_TOKEN='hunter2\n")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_diagnostics([]), "OK")

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [Diagnostic("missing_key", "PORT", "required key is not set")],
        )

    def test_missing_optional_key_is_allowed(self) -> None:
        self.assertNotIn(
            "LOG_LEVEL", [d.key for d in check_env_contract(self.specs, VALID_ENV)]
        )

    def test_extra_undocumented_key(self) -> None:
        env = dict(VALID_ENV, UNDOCUMENTED="1")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("extra_key", "UNDOCUMENTED")])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", API_URL="not a url")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [("type_mismatch", "API_URL"), ("type_mismatch", "DEBUG"), ("type_mismatch", "PORT")],
        )
        self.assertIn("expected int, got 'eighty'", diagnostics[2].message)

    def test_valid_type_variants(self) -> None:
        for port, debug in (("-1", "TRUE"), (" 42 ", "off"), ("+7", "0")):
            env = dict(VALID_ENV, PORT=port, DEBUG=debug)
            with self.subTest(port=port, debug=debug):
                self.assertEqual(check_env_contract(self.specs, env), [])

    def test_empty_secret_is_type_mismatch(self) -> None:
        env = dict(VALID_ENV, SIGNING_SECRET="")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("type_mismatch", "SIGNING_SECRET")])

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2", PORT="x")
        del env["DEBUG"]
        first = check_env_contract(self.specs, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual([d.key for d in first], ["ALPHA", "DEBUG", "PORT", "ZETA"])


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "MYSECRETVALUE", "apikey"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "MONKEY"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING= # type: secret\n")
        self.assertTrue(specs["SIGNING"].sensitive)
        output = format_diagnostics(check_env_contract(specs, {"SIGNING": ""}))
        self.assertEqual(output, "type_mismatch: SIGNING: expected secret, got " + MASK)

    def test_sensitive_named_value_is_masked_in_all_output(self) -> None:
        raw = "hunter2-" + "x" * 10
        specs = parse_env_example("DB_PASSWORD=changeme # type: int\nAPI_KEY= # type: url\n")
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": raw, "API_KEY": raw, "EXTRA_TOKEN": raw})
        self.assertEqual(len(diagnostics), 3)
        for diagnostic in diagnostics:
            self.assertNotIn(raw, diagnostic.message)
            self.assertNotIn(raw, str(diagnostic))
            self.assertNotIn(raw, repr(diagnostic))
        self.assertNotIn(raw, format_diagnostics(diagnostics))
        self.assertIn("expected int, got " + MASK, format_diagnostics(diagnostics))

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        output = format_diagnostics(check_env_contract(specs, {"PORT": "abc"}))
        self.assertEqual(output, "type_mismatch: PORT: expected int, got 'abc'")


if __name__ == "__main__":
    unittest.main()
