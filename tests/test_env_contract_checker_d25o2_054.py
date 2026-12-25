import textwrap
import unittest

from repo_ready.env_contract_checker_d25o2_054 import (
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

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export APP_NAME="demo app"   # the display name
    PORT=8080                    # type: int
    DEBUG='false'                # type: bool, optional
    SERVICE_URL=https://example.invalid/api  # type: url
    SIGNING_MATERIAL=changeme    # type: secret
    DB_PASSWORD=placeholder
    GREETING="say \\"hi\\" # not a comment"
    """
)

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SERVICE_URL": "https://svc.example.invalid",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hello",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SIGNING_MATERIAL", "DB_PASSWORD", "GREETING"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo app"))
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "8080", "int"))
        self.assertEqual(specs["DEBUG"], EnvVarSpec("DEBUG", "false", "bool", required=False))
        self.assertEqual(specs["SERVICE_URL"].default, "https://example.invalid/api")
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_MATERIAL"].type, "secret")
        self.assertEqual(specs["GREETING"].default, 'say "hi" # not a comment')

    def test_bare_hash_without_whitespace_is_part_of_value(self) -> None:
        specs = parse_env_example("COLOR=#ff0000 # type: str\n")
        self.assertEqual(specs["COLOR"].default, "#ff0000")

    def test_empty_value(self) -> None:
        self.assertEqual(parse_env_example("EMPTY=\n")["EMPTY"].default, "")

    def test_sensitive_flag(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["SIGNING_MATERIAL"].sensitive)
        self.assertTrue(specs["DB_PASSWORD"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_errors_do_not_leak_values(self) -> None:
        cases = {
            "not an assignment hunter2\n": "line 1: expected KEY=value",
            "A=1\nA=2\n": "line 2: duplicate key 'A'",
            'TOKEN="hunter2\n': "line 1: unterminated quoted value",
            "X=hunter2 # type: float\n": "line 1: unknown type 'float'",
            '1BAD="v"\n': "line 1: expected KEY=value",
            'Q="hunter2" trailing\n': "line 1: unexpected text after quoted value",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_optional_key_may_be_absent(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key != "DEBUG"}
        self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertEqual(diagnostics[1].message, "PORT: required int key is missing")

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, UNDOCUMENTED="plain", ANOTHER="x")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ANOTHER"), (EXTRA, "UNDOCUMENTED")])
        self.assertIn("'plain'", diagnostics[1].message)

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SERVICE_URL="not a url")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key, d.message) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DEBUG", "DEBUG: expected bool, got 'maybe'"),
                (TYPE_MISMATCH, "PORT", "PORT: expected int, got 'eighty'"),
                (TYPE_MISMATCH, "SERVICE_URL", "SERVICE_URL: expected url, got 'not a url'"),
            ],
        )

    def test_type_values_accepted(self) -> None:
        contract = "N=0 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for env in (
            {"N": "-12", "B": "TRUE", "U": "postgres://db.example.invalid:5432/app"},
            {"N": "+3", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(contract, env), [])
        diagnostics = check_env_contract(contract, {"N": "", "B": "", "U": ""})
        self.assertEqual([d.kind for d in diagnostics], [TYPE_MISMATCH] * 3)

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        env = dict(VALID_ENV, PORT="x", ZED="1", ALPHA="2")
        del env["APP_NAME"]
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.kind, d.key) for d in first],
            [(MISSING, "APP_NAME"), (EXTRA, "ALPHA"), (EXTRA, "ZED"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertEqual(first[0].to_dict(), {"kind": MISSING, "key": "APP_NAME", "message": first[0].message})


class SecretMaskingTests(unittest.TestCase):
    raw = "hunter2-" + "Zq9" * 4

    def assert_masked(self, diagnostics: list) -> None:
        self.assertTrue(diagnostics)
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(self.raw, rendered)
        self.assertIn(MASK, rendered)

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        blank = " \t "
        diagnostics = check_env_contract("SIGNING_MATERIAL=x # type: secret\n", {"SIGNING_MATERIAL": blank})
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertEqual(diagnostics[0].message, f"SIGNING_MATERIAL: expected secret, got {MASK}")
        self.assertNotIn(repr(blank), format_diagnostics(diagnostics) + repr(diagnostics))

    def test_secret_annotated_value_is_accepted(self) -> None:
        self.assertEqual(check_env_contract("SIGNING_MATERIAL=x # type: secret\n", {"SIGNING_MATERIAL": self.raw}), [])

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        diagnostics = check_env_contract("DB_PASSWORD_LENGTH=1 # type: int\n", {"DB_PASSWORD_LENGTH": self.raw})
        self.assertEqual(diagnostics[0].message, f"DB_PASSWORD_LENGTH: expected int, got {MASK}")
        self.assert_masked(diagnostics)

    def test_extra_sensitive_keys_are_masked(self) -> None:
        env = {name: self.raw for name in ("AUTH_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID", "SMTP_PASS")}
        diagnostics = check_env_contract("", env)
        self.assertEqual(len(diagnostics), 4)
        self.assert_masked(diagnostics)
        for diagnostic in diagnostics:
            self.assertIn(f"value {MASK}", diagnostic.message)

    def test_url_embedded_password_is_masked(self) -> None:
        url = f"postgres://app:{self.raw}@db.example.invalid/app"
        diagnostics = check_env_contract("", {"DATABASE_URL": url})
        self.assert_masked(diagnostics)
        self.assertIn(f"postgres://app:{MASK}@db.example.invalid/app", diagnostics[0].message)

    def test_is_sensitive_name(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "GITHUB_TOKEN", "client_secret", "SENTRY_DSN", "APIKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "DEBUG", "SERVICE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
