import textwrap
import unittest

from repo_ready.env_contract_checker_d25o5_154 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export PORT=8080  # type: int
    DEBUG="false" # type: bool
    SITE_URL='https://example.invalid/#home'  # type: url
    SIGNING_KEY=  # type: secret
    DB_PASSWORD=changeme
    GREETING="hello # not a comment"  # free text
    LOG_LEVEL=info  # optional

    """
)

VALID_ENV = {
    "PORT": "8080",
    "DEBUG": "true",
    "SITE_URL": "https://app.example.invalid",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hi",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["PORT", "DEBUG", "SITE_URL", "SIGNING_KEY", "DB_PASSWORD", "GREETING", "LOG_LEVEL"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "PORT": "int",
                "DEBUG": "bool",
                "SITE_URL": "url",
                "SIGNING_KEY": "secret",
                "DB_PASSWORD": "str",
                "GREETING": "str",
                "LOG_LEVEL": "str",
            },
        )

    def test_quoted_and_bare_values(self) -> None:
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["SITE_URL"].default, "https://example.invalid/#home")
        self.assertEqual(self.specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(self.specs["SIGNING_KEY"].default, "")

    def test_bare_hash_without_space_is_part_of_value(self) -> None:
        specs = parse_env_example("URL=http://host/#frag # type: url\n")
        self.assertEqual(specs["URL"].default, "http://host/#frag")
        self.assertEqual(specs["URL"].type, "url")

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="x\\"y\\n"\nB=\'x\\ny\'\n')
        self.assertEqual(specs["A"].default, 'x"y\n')
        self.assertEqual(specs["B"].default, "x\\ny")

    def test_required_and_optional(self) -> None:
        self.assertTrue(self.specs["PORT"].required)
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        specs = parse_env_example("WORKERS=4 # type: int optional\n")
        self.assertEqual(specs["WORKERS"], EnvSpec("WORKERS", "int", False, 1, "4"))

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["PORT"].line, 2)
        self.assertEqual(self.specs["LOG_LEVEL"].line, 8)

    def test_sensitivity(self) -> None:
        self.assertTrue(self.specs["SIGNING_KEY"].sensitive)
        self.assertTrue(self.specs["DB_PASSWORD"].sensitive)
        self.assertFalse(self.specs["PORT"].sensitive)

    def test_malformed_lines_raise_without_leaking_content(self) -> None:
        cases = {
            "JUST_A_WORD_hunter2\n": "expected KEY=VALUE",
            "1BAD=x\n": "invalid key",
            "A=1\nA=2\n": "duplicate key",
            'A="hunter2\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "A=1 # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(fragment, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_optional_key_may_be_set(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["SIGNING_KEY"]
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "PORT"), (MISSING, "SIGNING_KEY")])
        self.assertIsNone(diagnostics[0].value)
        self.assertIn("line 2", diagnostics[0].message)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="visible", ALPHA="1")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertEqual(diagnostics[1].value, "'visible'")

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="not a url", SIGNING_KEY="")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        by_key = {d.key: d for d in diagnostics}
        self.assertIn("integer", by_key["PORT"].message)
        self.assertIn("'eighty'", by_key["PORT"].message)
        self.assertIn("boolean", by_key["DEBUG"].message)
        self.assertIn("URL", by_key["SITE_URL"].message)
        self.assertIn("non-empty secret", by_key["SIGNING_KEY"].message)

    def test_accepted_typed_values(self) -> None:
        for port in ("0", "-1", "+42"):
            for debug in ("TRUE", "no", "On", "0"):
                env = dict(VALID_ENV, PORT=port, DEBUG=debug)
                with self.subTest(port=port, debug=debug):
                    self.assertEqual(check_env_contract(self.specs, env), [])

    def test_order_is_deterministic(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA_ONE="1")
        del env["DEBUG"]
        forward = check_env_contract(self.specs, env)
        backward = check_env_contract(dict(reversed(list(self.specs.items()))), dict(reversed(list(env.items()))))
        self.assertEqual(forward, backward)
        self.assertEqual([d.kind for d in forward], [MISSING, EXTRA, TYPE_MISMATCH])

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID_ENV, PORT=8080))


class MaskingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "SITE_URL", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_VALUE=x # type: secret\nCOUNT=1 # type: int\n")
        self.assertTrue(specs["SIGNING_VALUE"].sensitive)
        raw = "hunter2"
        diagnostics = check_env_contract(specs, {"COUNT": "1", "SIGNING_VALUE": raw, "OTHER_TOKEN": raw})
        report = format_report(diagnostics)
        self.assertEqual([d.key for d in diagnostics], ["OTHER_TOKEN"])
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn(raw, report)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "sk-" + "abcd" * 6
        specs = parse_env_example("API_KEY_COUNT=1 # type: int\n")
        diagnostics = check_env_contract(specs, {"API_KEY_COUNT": raw})
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn(raw, diagnostics[0].message)
        self.assertNotIn(raw, repr(diagnostics))

    def test_raw_values_never_appear_in_full_report(self) -> None:
        secrets = {
            "SIGNING_KEY": "pa" + "ss" * 8,
            "DB_PASSWORD": "hunter2",
            "STRIPE_TOKEN": "tok_" + "x1y2" * 5,
            "PRIVATE_KEY": "-----BEGIN-" + "z" * 12,
        }
        env = dict(VALID_ENV, PORT="bad", **secrets)
        report = format_report(check_env_contract(self.specs, env))
        self.assertIn(MASK, report)
        self.assertIn("'bad'", report)
        for raw in secrets.values():
            self.assertNotIn(raw, report)


if __name__ == "__main__":
    unittest.main()
