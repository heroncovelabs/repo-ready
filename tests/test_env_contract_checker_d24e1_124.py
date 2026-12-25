import unittest

from repo_ready.env_contract_checker_d24e1_124 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    is_sensitive,
    mask_value,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name
PORT=8080  # type: int
DEBUG=false  # type: bool
SITE_URL=https://example.com/#home  # type: url
DB_PASSWORD=''  # type: secret
SIGNING_SALT='x'
GREETING="say \\"hi\\" # not a comment"  # type: str, optional

LOG_LEVEL=info # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "yes",
    "SITE_URL": "http://localhost:8000",
    "DB_PASSWORD": "hunter2",
    "SIGNING_SALT": "pepper",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            self.contract.keys,
            ("APP_NAME", "PORT", "DEBUG", "SITE_URL", "DB_PASSWORD", "SIGNING_SALT", "GREETING", "LOG_LEVEL"),
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.contract.get("APP_NAME").example, "demo app")
        self.assertEqual(self.contract.get("SITE_URL").example, "https://example.com/#home")
        self.assertEqual(self.contract.get("DB_PASSWORD").example, "")
        self.assertEqual(self.contract.get("GREETING").example, 'say "hi" # not a comment')
        self.assertEqual(self.contract.get("LOG_LEVEL").example, "info")

    def test_type_annotations_and_optional(self) -> None:
        self.assertEqual(self.contract.get("PORT"), EnvEntry("PORT", "8080", "int", True, 3))
        self.assertEqual(self.contract.get("DEBUG").type, "bool")
        self.assertEqual(self.contract.get("SITE_URL").type, "url")
        self.assertEqual(self.contract.get("DB_PASSWORD").type, "secret")
        self.assertEqual(self.contract.get("APP_NAME").type, "str")
        self.assertFalse(self.contract.get("GREETING").required)
        self.assertFalse(self.contract.get("LOG_LEVEL").required)
        self.assertTrue(self.contract.get("APP_NAME").required)

    def test_value_starting_with_hash_is_empty(self) -> None:
        entry = parse_env_example("TOKEN=# type: secret\n").get("TOKEN")
        self.assertEqual((entry.example, entry.type), ("", "secret"))

    def test_malformed_lines_raise_without_echoing_content(self) -> None:
        cases = {
            "API_TOKEN hunter2\n": "line 1: expected KEY=VALUE",
            "1BAD=hunter2\n": "line 1: invalid key name",
            "A=1\nA=2\n": "line 2: duplicate key 'A'",
            'A="hunter2\n': "line 1: unterminated double-quoted value",
            "A='hunter2\n": "line 1: unterminated single-quoted value",
            "A='x' hunter2\n": "line 1: unexpected text after quoted value",
            "A=1 # type: float\n": "line 1: unknown type annotation 'float'",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertEqual(str(caught.exception), message)
                self.assertNotIn("hunter2", str(caught.exception))


class TestValidate(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = validate_env(self.contract, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_keys_may_be_set(self) -> None:
        env = dict(VALID_ENV, GREETING="hello", LOG_LEVEL="debug")
        self.assertTrue(validate_env(self.contract, env).ok)

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "DB_PASSWORD")}
        report = validate_env(self.contract, env)
        self.assertEqual([(i.kind, i.key) for i in report.issues], [(MISSING, "DB_PASSWORD"), (MISSING, "PORT")])
        self.assertEqual(report.issues[1].message, "PORT is required (int) but not set")

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = validate_env(self.contract, env)
        self.assertEqual([(i.kind, i.key) for i in report.issues], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertEqual(report.issues[0].message, "ALPHA is set but not documented in .env.example")

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", SITE_URL="localhost")
        report = validate_env(self.contract, env)
        self.assertEqual(
            [(i.kind, i.key) for i in report.issues],
            [(TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT"), (TYPE_MISMATCH, "SITE_URL")],
        )
        self.assertEqual(report.issues[1].message, "PORT='80a' is not a valid int")

    def test_type_acceptance(self) -> None:
        contract = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for env in ({"N": "-42", "B": "ON", "U": "postgres://db:5432/app"}, {"N": "+0", "B": "0", "U": "https://a.b"}):
            with self.subTest(env=env):
                self.assertTrue(validate_env(contract, env).ok)
        for env in ({"N": "", "B": "", "U": ""}, {"N": "1.5", "B": "y", "U": "http://"}):
            with self.subTest(env=env):
                self.assertEqual(len(validate_env(contract, env).issues), 3)

    def test_report_is_deterministic_and_sorted_by_kind(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = validate_env(self.contract, env)
        second = validate_env(self.contract, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [issue.kind for issue in first.issues]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN", "KEY"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive(key))
        for key in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "APP_NAME"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive(key))

    def test_secret_annotated_value_is_masked(self) -> None:
        contract = parse_env_example("OPAQUE=x # type: secret\nPLAIN=x\n")
        opaque, plain = contract.entries
        self.assertTrue(opaque.sensitive)
        self.assertFalse(plain.sensitive)
        self.assertEqual(mask_value("hunter2", opaque.sensitive), MASK)
        self.assertEqual(mask_value("hunter2", plain.sensitive), "'hunter2'")
        report = validate_env(contract, {"OPAQUE": "hunter2", "PLAIN": "y"})
        self.assertTrue(report.ok)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "s3cr" + "et-value"
        contract = parse_env_example("API_TOKEN_TTL=60 # type: int\nAUTH_URL=x # type: url\n")
        report = validate_env(contract, {"API_TOKEN_TTL": raw, "AUTH_URL": raw})
        self.assertEqual(len(report.issues), 2)
        rendered = report.format() + repr(report)
        self.assertNotIn(raw, rendered)
        self.assertIn(f"API_TOKEN_TTL={MASK} is not a valid int", rendered)
        self.assertIn(f"AUTH_URL={MASK} is not a valid url", rendered)

    def test_no_raw_values_in_any_diagnostic(self) -> None:
        raw = "hunter2"
        contract = parse_env_example("DB_PASSWORD=  # type: secret\nPORT=1 # type: int\n")
        env = {"PORT": "x", "STRIPE_API_KEY": raw, "SESSION_COOKIE": raw}
        report = validate_env(contract, env)
        self.assertEqual(
            [(i.kind, i.key) for i in report.issues],
            [(MISSING, "DB_PASSWORD"), (EXTRA, "SESSION_COOKIE"), (EXTRA, "STRIPE_API_KEY"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_example_secret_never_appears_in_diagnostics(self) -> None:
        example_secret = "exam" + "ple-pass"
        contract = parse_env_example(f"ADMIN_PASSWORD={example_secret}\n")
        report = validate_env(contract, {})
        self.assertNotIn(example_secret, report.format() + repr(report))
        self.assertNotIn(example_secret, repr(contract))


if __name__ == "__main__":
    unittest.main()
