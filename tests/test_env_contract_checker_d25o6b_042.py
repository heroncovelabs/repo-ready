import unittest

from repo_ready.env_contract_checker_d25o6b_042 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo # app"   # the display name
PORT=8000 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_SALT= # type: secret
API_TOKEN=changeme
LOG_LEVEL=info # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "TRUE",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_SALT": "hunter2",
    "API_TOKEN": "hunter2",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "API_TOKEN", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].example, "demo # app")
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertEqual(specs["PORT"].example, "8000")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].line, 3)
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_SALT"].example, "")
        self.assertEqual(specs["SIGNING_SALT"].type, "secret")
        self.assertTrue(specs["SIGNING_SALT"].secret)
        self.assertTrue(specs["API_TOKEN"].secret)
        self.assertFalse(specs["PORT"].secret)
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["LOG_LEVEL"].required)

    def test_double_quote_escapes_and_hash_without_space(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\n"\nCOLOR="#fff"\nTAG=a#b # note\nEMPTY=#note\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi"\n')
        self.assertEqual(specs["COLOR"].example, "#fff")
        self.assertEqual(specs["EMPTY"].example, "")
        self.assertEqual(specs["TAG"].example, "a#b")

    def test_malformed_lines_raise_without_leaking_content(self) -> None:
        cases = {
            "not a pair": "expected KEY=value",
            "1BAD=x": "expected KEY=value",
            'DB_PASSWORD="hunter2': "unterminated",
            "DB_PASSWORD='hunter2": "unterminated",
            'DB_PASSWORD="hunter2" trailing': "unexpected text",
            "PORT=1 # type: float": "unknown type",
            "A=1\nA=2": "duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        report = check_env_contract(self.specs, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "ok")

    def test_optional_key_may_be_present_or_absent(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug")
        self.assertTrue(check_env_contract(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in {"PORT", "API_TOKEN"}}
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(item.kind, item.key) for item in report.diagnostics],
            [(MISSING_KEY, "API_TOKEN"), (MISSING_KEY, "PORT")],
        )
        self.assertIsNone(report.diagnostics[0].value)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZONE="eu-1", FEATURE_X="on")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(item.kind, item.key, item.value) for item in report.diagnostics],
            [(EXTRA_KEY, "FEATURE_X", "on"), (EXTRA_KEY, "ZONE", "eu-1")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(item.kind, item.key, item.value) for item in report.diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL", "localhost"),
                (TYPE_MISMATCH, "DEBUG", "maybe"),
                (TYPE_MISMATCH, "PORT", "eighty"),
            ],
        )
        self.assertIn("expects type int", report.diagnostics[2].message)

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for number in ("0", "-12", "+7"):
            for flag in ("yes", "Off", "1"):
                env = {"N": number, "B": flag, "U": "https://example.com/path"}
                with self.subTest(env=env):
                    self.assertTrue(check_env_contract(specs, env).ok)

    def test_diagnostics_sorted_by_kind_then_key_regardless_of_input_order(self) -> None:
        env = {"ZZ": "1", "PORT": "x", "AA": "2"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [item.kind for item in first.diagnostics]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH].index))

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID_ENV, PORT=8080))
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID_ENV, EXTRA=1))


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "SMTP_PASS"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "MONKEY"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("VAULT_PIN= # type: secret\n")
        self.assertTrue(specs["VAULT_PIN"].secret)
        self.assertTrue(check_env_contract(specs, {"VAULT_PIN": "hunter2"}).ok)
        report = check_env_contract(specs, {"VAULT_PIN": "   "})
        diagnostic = report.diagnostics[0]
        self.assertEqual(diagnostic.kind, TYPE_MISMATCH)
        self.assertEqual(diagnostic.value, MASK)
        self.assertIn(MASK, diagnostic.message)
        self.assertNotIn("'   '", report.format())

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("RETRIES=3 # type: int\n")
        report = check_env_contract(specs, {"RETRIES": "three"})
        self.assertEqual(report.format(), "type_mismatch: key 'RETRIES' expects type int, got 'three'")

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "tok-" + "abcd" * 4
        specs = parse_env_example("AUTH_RETRIES=3 # type: int\n")
        report = check_env_contract(specs, {"AUTH_RETRIES": raw})
        diagnostic = report.diagnostics[0]
        self.assertEqual(diagnostic.kind, TYPE_MISMATCH)
        self.assertEqual(diagnostic.value, MASK)
        self.assertNotIn(raw, diagnostic.message)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_extra_sensitive_key_is_masked(self) -> None:
        raw = "hunter2"
        report = check_env_contract({}, {"STRIPE_API_KEY": raw, "REGION": "eu"})
        self.assertEqual([item.value for item in report.diagnostics], ["eu", MASK])
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_url_password_is_redacted(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("CACHE_PORT=1 # type: int\n")
        report = check_env_contract(specs, {"CACHE_PORT": f"redis://admin:{raw}@cache:6379/0"})
        self.assertEqual(report.diagnostics[0].value, f"redis://admin:{MASK}@cache:6379/0")
        self.assertNotIn(raw, report.format())

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("anything", secret=True), MASK)
        self.assertEqual(mask_value("", secret=True), MASK)
        self.assertEqual(mask_value("plain", secret=False), "plain")
        self.assertEqual(mask_value("https://host/path", secret=False), "https://host/path")


if __name__ == "__main__":
    unittest.main()
