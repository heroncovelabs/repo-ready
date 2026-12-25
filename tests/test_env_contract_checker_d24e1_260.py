import textwrap
import unittest

from repo_ready.env_contract_checker_d24e1_260 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Service configuration
    APP_NAME="demo # app"  # the display name
    export PORT=8080  # type: int
    DEBUG='false' # type: bool
    API_URL=https://example.invalid/api  # type: url
    SIGNING_SEED=  # type: secret
    DB_PASSWORD=changeme
    SENTRY_URL=  # type: url, optional
    """
)

# Built from parts so no credential-like literal sits in the source.
SECRET_VALUE = "hunter" + "2-" + "s3cr3t"


def valid_env(**overrides):
    env = {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "API_URL": "https://api.example.invalid",
        "SIGNING_SEED": SECRET_VALUE,
        "DB_PASSWORD": "pw-" + SECRET_VALUE,
    }
    env.update(overrides)
    return env


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_types_defaults_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_SEED", "DB_PASSWORD", "SENTRY_URL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo # app"))
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, "8080"))
        self.assertEqual(specs["DEBUG"], EnvVarSpec("DEBUG", "bool", True, "false"))
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SIGNING_SEED"].type, "secret")
        self.assertEqual(specs["SENTRY_URL"], EnvVarSpec("SENTRY_URL", "url", False, ""))

    def test_secret_flag_from_annotation_or_name(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["SIGNING_SEED"].secret)
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=\'raw \\n\'\nC=x#y\n')
        self.assertEqual(specs["A"].default, 'say "hi"\n')
        self.assertEqual(specs["B"].default, "raw \\n")
        self.assertEqual(specs["C"].default, "x#y")

    def test_comment_and_blank_lines_are_ignored(self) -> None:
        self.assertEqual(parse_env_example("\n# A=1\n   # B=2\n"), {})

    def test_invalid_input_raises_without_echoing_content(self) -> None:
        cases = {
            "not an assignment " + SECRET_VALUE: "line 1: expected KEY=VALUE",
            "A=1\nA=2": "line 2: duplicate key 'A'",
            "A=1 # type: float": "line 1: unknown type 'float'",
            'A="' + SECRET_VALUE: "line 1: unterminated quoted value",
            "A='x' " + SECRET_VALUE: "line 1: unexpected text after quoted value",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn(SECRET_VALUE, str(caught.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "")
        self.assertEqual(report.to_dict(), {"ok": True, "diagnostics": []})

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), valid_env()).ok)

    def test_valid_type_variants(self) -> None:
        for value in ("1", "0", "YES", "no", "On", "off", "True"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(EXAMPLE, valid_env(DEBUG=value)).ok)
        self.assertTrue(check_env_contract(EXAMPLE, valid_env(PORT="-12")).ok)
        self.assertTrue(check_env_contract(EXAMPLE, valid_env(SENTRY_URL="postgres://db:5432/x")).ok)

    def test_missing_required_key(self) -> None:
        env = valid_env()
        del env["PORT"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(MISSING, "PORT")])
        self.assertEqual(report.diagnostics[0].message, "missing required key 'PORT' (type int)")

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("SENTRY_URL", valid_env())
        self.assertTrue(check_env_contract(EXAMPLE, valid_env()).ok)

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env(FEATURE_X="on"))
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(EXTRA, "FEATURE_X")])
        self.assertEqual(
            report.diagnostics[0].message,
            "undocumented key 'FEATURE_X' with value 'on' is not in .env.example",
        )

    def test_type_mismatches(self) -> None:
        cases = {
            "PORT": ("eighty", "expected an integer"),
            "DEBUG": ("maybe", "expected a boolean"),
            "API_URL": ("not a url", "expected an absolute URL"),
            "SENTRY_URL": ("https://", "expected an absolute URL"),
            "SIGNING_SEED": ("", "expected a non-empty secret"),
        }
        for key, (value, reason) in cases.items():
            with self.subTest(key=key):
                report = check_env_contract(EXAMPLE, valid_env(**{key: value}))
                self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(TYPE_MISMATCH, key)])
                self.assertIn(reason, report.diagnostics[0].message)

    def test_type_mismatch_shows_non_secret_value(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env(PORT="eighty"))
        self.assertEqual(
            report.diagnostics[0].message,
            "key 'PORT' has invalid int value 'eighty': expected an integer",
        )

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        env = valid_env(ZED="1", ALPHA="2", PORT="x", DEBUG="y")
        del env["API_URL"]
        del env["APP_NAME"]
        report = check_env_contract(EXAMPLE, env)
        expected = [
            (MISSING, "API_URL"),
            (MISSING, "APP_NAME"),
            (EXTRA, "ALPHA"),
            (EXTRA, "ZED"),
            (TYPE_MISMATCH, "DEBUG"),
            (TYPE_MISMATCH, "PORT"),
        ]
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], expected)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(EXAMPLE, reordered), report)
        self.assertEqual(report.format().splitlines(), [d.message for d in report.diagnostics])

    def test_non_string_candidate_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, valid_env(PORT=8080))


class SecretMaskingTests(unittest.TestCase):
    def assert_masked(self, report, raw: str) -> None:
        self.assertFalse(report.ok)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))
        self.assertNotIn(raw, str(report.to_dict()))
        self.assertIn(MASK, report.format())

    def test_is_sensitive_name(self) -> None:
        for name in ("API_TOKEN", "db_password", "AWS_SECRET_ACCESS_KEY", "AUTH", "GH_PWD"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        report = check_env_contract("SESSION_SEED=  # type: secret\n", {"SESSION_SEED": ""})
        self.assertEqual(
            report.format(),
            f"key 'SESSION_SEED' has invalid secret value {MASK}: expected a non-empty secret",
        )

    def test_secret_annotated_value_reused_elsewhere_is_masked(self) -> None:
        contract = "SESSION_SEED=  # type: secret\nRETRIES=3  # type: int\n"
        report = check_env_contract(contract, {"SESSION_SEED": SECRET_VALUE, "RETRIES": SECRET_VALUE})
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(TYPE_MISMATCH, "RETRIES")])
        self.assert_masked(report, SECRET_VALUE)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        report = check_env_contract("TOKEN_TTL=60  # type: int\n", {"TOKEN_TTL": SECRET_VALUE})
        self.assertEqual(report.diagnostics[0].kind, TYPE_MISMATCH)
        self.assert_masked(report, SECRET_VALUE)

    def test_sensitive_named_extra_key_is_masked(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env(STRIPE_API_KEY=SECRET_VALUE))
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(EXTRA, "STRIPE_API_KEY")])
        self.assert_masked(report, SECRET_VALUE)

    def test_secret_embedded_in_other_value_is_masked(self) -> None:
        env = valid_env(PORT="port-" + SECRET_VALUE, DATABASE_URL="postgres://app:" + SECRET_VALUE + "@db")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(EXTRA, "DATABASE_URL"), (TYPE_MISMATCH, "PORT")],
        )
        self.assert_masked(report, SECRET_VALUE)
        self.assertIn("'port-" + MASK + "'", report.format())
        self.assertIn("'postgres://app:" + MASK + "@db'", report.format())

    def test_example_defaults_never_appear_in_diagnostics(self) -> None:
        report = check_env_contract(EXAMPLE, {})
        self.assertNotIn("changeme", report.format())
        self.assertEqual({d.kind for d in report.diagnostics}, {MISSING})


if __name__ == "__main__":
    unittest.main()
