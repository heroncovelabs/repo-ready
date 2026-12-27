import unittest

from repo_ready.env_contract_checker_d27o10c_056 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvKeySpec,
    check_env_contract,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG='false' # type: bool, optional
DATABASE_URL=postgres://localhost/db # type: url
SIGNING_SECRET= # type: secret
SESSION_TOKEN=changeme
GREETING=hello#world
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_SECRET": "hunter2",
    "SESSION_TOKEN": "tok-" + "abc" * 3,
    "GREETING": "hi",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SECRET", "SESSION_TOKEN", "GREETING"],
        )

    def test_quoted_values_and_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo app")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(self.specs["GREETING"].example, "hello#world")
        self.assertEqual(self.specs["SIGNING_SECRET"].example, "")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "string",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_SECRET": "secret",
                "SESSION_TOKEN": "string",
                "GREETING": "string",
            },
        )

    def test_optional_annotation(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["GREETING"].line, 8)

    def test_example_hidden_from_repr(self) -> None:
        spec = parse_env_example("SIGNING_SECRET=hunter2 # type: secret")["SIGNING_SECRET"]
        self.assertNotIn("hunter2", repr(spec))

    def test_bom_and_blank_lines(self) -> None:
        specs = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}\n\n  # note\nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("A=1 # type: float")

    def test_malformed_lines_rejected(self) -> None:
        for text in ("NOT AN ASSIGNMENT", 'A="unterminated', "A='x' trailing", "1A=x"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "line 1"):
                parse_env_example(text)

    def test_malformed_line_error_hides_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('API_KEY="hunter2')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "defined again on line 2"):
            parse_env_example("A=1\nA=2")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(None)  # type: ignore[arg-type]


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "")

    def test_optional_key_may_be_missing(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "APP_NAME")}
        report = check_env_contract(self.specs, env)
        self.assertFalse(report.ok)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(MISSING, "APP_NAME"), (MISSING, "PORT")],
        )
        self.assertIn("PORT is required but not set", report.format())

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, UNKNOWN="value", ALSO_UNKNOWN="x")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(EXTRA, "ALSO_UNKNOWN"), (EXTRA, "UNKNOWN")],
        )
        self.assertIn("UNKNOWN is set to 'value' but not documented", report.format())

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SIGNING_SECRET="")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SECRET"),
            ],
        )
        self.assertIn("PORT expected int, got 'eighty'", report.format())
        self.assertIn("SIGNING_SECRET expected secret, got ****", report.format())

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=x # type: bool\nU=x # type: url")
        for n, b, u in (("-3", "YES", "https://example.com"), ("+0", "off", "redis://cache:6379/0")):
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(specs, {"N": n, "B": b, "U": u}).ok)

    def test_diagnostics_sorted_by_kind_then_key(self) -> None:
        env = dict(VALID_ENV, PORT="x", ZED="1", AAA="2")
        del env["APP_NAME"]
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(MISSING, "APP_NAME"), (TYPE_MISMATCH, "PORT"), (EXTRA, "AAA"), (EXTRA, "ZED")],
        )

    def test_deterministic_regardless_of_env_order(self) -> None:
        env = dict(VALID_ENV, PORT="x", ZED="1", AAA="2")
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(self.specs, env), check_env_contract(self.specs, reversed_env))


class TestSecretMasking(unittest.TestCase):
    def test_is_sensitive(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "PRIVATE_KEY", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "APP_NAME", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("plain", False), "'plain'")

    def test_spec_sensitivity(self) -> None:
        self.assertTrue(EnvKeySpec("OPAQUE", "secret").sensitive)
        self.assertTrue(EnvKeySpec("DB_PASSWORD", "int").sensitive)
        self.assertFalse(EnvKeySpec("PORT", "int").sensitive)

    def test_secret_annotated_type_mismatch_masked(self) -> None:
        specs = parse_env_example("VAULT= # type: secret")
        self.assertFalse(is_sensitive("VAULT"))
        self.assertTrue(check_env_contract(specs, {"VAULT": "hunter2"}).ok)
        report = check_env_contract(specs, {"VAULT": ""})
        self.assertEqual(report.format(), f"type_mismatch: VAULT expected secret, got {MASK}")

    def test_sensitive_named_type_mismatch_masked(self) -> None:
        specs = parse_env_example("DB_PASSWORD_LENGTH=12 # type: int")
        raw = "hunter2"
        report = check_env_contract(specs, {"DB_PASSWORD_LENGTH": raw})
        self.assertEqual(report.diagnostics[0].kind, TYPE_MISMATCH)
        self.assertIn(MASK, report.format())
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_sensitive_extra_key_masked(self) -> None:
        raw = "sk_" + "live_" + "x1y2" * 6
        report = check_env_contract({}, {"STRIPE_API_KEY": raw, "COLOR": "blue"})
        rendered = report.format()
        self.assertIn(f"STRIPE_API_KEY is set to {MASK}", rendered)
        self.assertIn("COLOR is set to 'blue'", rendered)
        self.assertNotIn(raw, rendered)
        self.assertNotIn(raw, repr(report))

    def test_no_raw_sensitive_value_in_any_diagnostic(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\nSIGNING_SECRET= # type: secret\nAUTH_URL=x # type: url")
        raws = {"PORT": "hunter2", "SIGNING_SECRET": "", "AUTH_URL": "hunter3", "SESSION_COOKIE": "hunter4"}
        report = check_env_contract(specs, raws)
        rendered = report.format() + repr(report)
        self.assertIn("'hunter2'", rendered)  # PORT is neither secret nor sensitive
        for raw in ("hunter3", "hunter4"):
            self.assertNotIn(raw, rendered)


if __name__ == "__main__":
    unittest.main()
