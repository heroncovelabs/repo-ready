import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d27o9b_018 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    export PORT="8080"  # type: int
    DEBUG='false' # type: bool
    DATABASE_URL=postgres://localhost/app  # type: url
    SIGNING_MATERIAL=  # type: secret

    # Optional tuning
    LOG_LEVEL=info  # optional
    WORKERS=4 # type: int, optional
    """
)

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "TRUE",
    "DATABASE_URL": "https://db.example.com/app",
    "SIGNING_MATERIAL": "hunter2",
}


class ParseTests(unittest.TestCase):
    def test_parses_types_defaults_and_optional_markers(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SIGNING_MATERIAL",
                "LOG_LEVEL",
                "WORKERS",
            ],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, 2, "demo"))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_MATERIAL"].type, "secret")
        self.assertEqual(specs["SIGNING_MATERIAL"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertEqual(specs["WORKERS"].type, "int")
        self.assertFalse(specs["WORKERS"].required)

    def test_quoted_values_keep_hashes_and_escapes(self) -> None:
        specs = parse_env_example(
            'A="x # not comment"  # type: str\n'
            "B='y#z'\n"
            'C="say \\"hi\\""\n'
            "D=plain#hash\n"
            'E="" # type: secret\n'
        )
        self.assertEqual(specs["A"].default, "x # not comment")
        self.assertEqual(specs["B"].default, "y#z")
        self.assertEqual(specs["C"].default, 'say "hi"')
        self.assertEqual(specs["D"].default, "plain#hash")
        self.assertEqual(specs["E"].type, "secret")

    def test_type_annotation_is_case_insensitive(self) -> None:
        specs = parse_env_example("FLAG=1 # Type: BOOL\n")
        self.assertEqual(specs["FLAG"].type, "bool")

    def test_malformed_lines_raise_without_leaking_values(self) -> None:
        cases = {
            "NO_EQUALS hunter2\n": "line 1: expected KEY=VALUE",
            "1BAD=hunter2\n": "line 1: expected KEY=VALUE",
            'Q="hunter2\n': "line 1: unterminated quoted value",
            'Q="a" hunter2\n': "line 1: unexpected text after quoted value",
            "A=1\nA=hunter2\n": "line 2: duplicate key A",
            "A=hunter2 # type: float\n": "line 1: unknown type 'float' for A",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertEqual(str(ctx.exception), message)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))

    def test_spec_repr_hides_default(self) -> None:
        spec = parse_env_example("SIGNING_MATERIAL=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.specs, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_keys_are_type_checked_when_set(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="", WORKERS="many")
        report = check_env_contract(self.specs, env)
        self.assertEqual([issue.key for issue in report.issues], ["WORKERS"])
        self.assertEqual(report.issues[0].message, "WORKERS expected int, got 'many'")

    def test_missing_and_empty_required_keys(self) -> None:
        env = dict(VALID_ENV, APP_NAME="")
        del env["PORT"]
        report = check_env_contract(self.specs, env)
        self.assertFalse(report.ok)
        self.assertEqual(
            [(i.kind, i.key, i.message) for i in report.issues],
            [
                ("missing", "APP_NAME", "required key APP_NAME is empty"),
                ("missing", "PORT", "required key PORT is not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(i.kind, i.key) for i in report.by_kind("undocumented")],
            [("undocumented", "ALPHA"), ("undocumented", "ZETA")],
        )
        self.assertEqual(report.issues[0].message, "undocumented key ALPHA")

    def test_type_errors(self) -> None:
        env = dict(VALID_ENV, PORT="80.5", DEBUG="maybe", DATABASE_URL="localhost/app")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [i.message for i in report.by_kind("type_mismatch")],
            [
                "DATABASE_URL expected url, got 'localhost/app'",
                "DEBUG expected bool, got 'maybe'",
                "PORT expected int, got '80.5'",
            ],
        )

    def test_type_rules(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=no # type: bool\nU=x # type: url\n")
        good = [
            {"N": "-12", "B": "On", "U": "redis://cache:6379/0"},
            {"N": "+3", "B": "0", "U": "http://[::1]:80/"},
        ]
        for env in good:
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(specs, env).ok)
        bad = [
            {"N": "1e3", "B": "2", "U": "http://"},
            {"N": " 1", "B": "y", "U": "http://[::1"},
        ]
        for env in bad:
            with self.subTest(env=env):
                report = check_env_contract(specs, env)
                self.assertEqual([i.key for i in report.issues], ["B", "N", "U"])

    def test_issue_order_is_deterministic(self) -> None:
        env = {"EXTRA": "1", "PORT": "x", "DEBUG": "yes"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [i.kind for i in first.issues],
            ["missing"] * 3 + ["type_mismatch", "undocumented"],
        )
        self.assertEqual(
            first.format().splitlines()[-2:],
            ["type_mismatch: PORT expected int, got 'x'", "undocumented: undocumented key EXTRA"],
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in (
            "DB_PASSWORD",
            "api_key",
            "GITHUB_TOKEN",
            "CLIENT_SECRET",
            "STRIPE_APIKEY",
            "AWS_CREDENTIALS",
            "PRIVATE_PEM",
            "SMTP_PWD",
            "BASIC_AUTH",
            "SENTRY_DSN",
            "KEY",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY_COUNT", "AUTHOR", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "80"), "'80'")
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertEqual(mask_value("PLAIN", "hunter2", secret=True), MASK)

    def test_secret_values_never_appear_in_diagnostics(self) -> None:
        raw = "hunter2-" + "x" * 8
        specs = parse_env_example(
            "DB_PASSWORD_ROTATION_DAYS=30 # type: int\n"
            f"SIGNING_MATERIAL={raw} # type: secret\n"
            "API_KEY=\n"
        )
        env = {
            "DB_PASSWORD_ROTATION_DAYS": raw,
            "SIGNING_MATERIAL": raw,
            "UNDOCUMENTED_TOKEN": raw,
        }
        report = check_env_contract(specs, env)
        self.assertEqual(len(report.issues), 3)
        rendered = report.format() + repr(report) + repr(specs)
        self.assertNotIn(raw, rendered)
        self.assertNotIn("hunter2", rendered)
        self.assertIn(f"DB_PASSWORD_ROTATION_DAYS expected int, got {MASK}", rendered)
        self.assertIn("undocumented key UNDOCUMENTED_TOKEN", rendered)

    def test_spec_sensitivity_by_annotation_or_name(self) -> None:
        self.assertTrue(EnvVarSpec("CALLBACK", "secret").sensitive)
        self.assertTrue(EnvVarSpec("SERVICE_KEY_COUNT", "int").sensitive)
        self.assertFalse(EnvVarSpec("PORT", "int").sensitive)
        specs = {"SERVICE_KEY_COUNT": EnvVarSpec("SERVICE_KEY_COUNT", "int")}
        report = check_env_contract(specs, {"SERVICE_KEY_COUNT": "hunter2"})
        self.assertEqual(
            report.format(), f"type_mismatch: SERVICE_KEY_COUNT expected int, got {MASK}"
        )


if __name__ == "__main__":
    unittest.main()
