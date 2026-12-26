import textwrap
import unittest

from repo_ready.env_contract_checker_d26o7c_093 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    check_environment,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Service configuration
    APP_NAME=demo
    export PORT=8080  # type: int
    DEBUG="false"  # type: bool
    DATABASE_URL='postgres://localhost/db'  # type: url
    SIGNING_KEY=  # type: secret
    DB_PASSWORD=changeme
    SENTRY_HOST=  # type: url optional
    """
)

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_types_and_requirements(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "SENTRY_HOST"],
        )
        self.assertEqual(
            {key: spec.type for key, spec in specs.items()},
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "DB_PASSWORD": "str",
                "SENTRY_HOST": "url",
            },
        )
        self.assertFalse(specs["SENTRY_HOST"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_values_and_inline_comments(self) -> None:
        specs = parse_env_example(
            textwrap.dedent(
                """\
                A="hello # not a comment"  # trailing
                B='raw \\n'
                C="line\\nbreak \\"quoted\\""
                D=bare value # comment
                E=no#comment
                F=#only comment
                G=
                """
            )
        )
        self.assertEqual(specs["A"].example, "hello # not a comment")
        self.assertEqual(specs["B"].example, "raw \\n")
        self.assertEqual(specs["C"].example, 'line\nbreak "quoted"')
        self.assertEqual(specs["D"].example, "bare value")
        self.assertEqual(specs["E"].example, "no#comment")
        self.assertEqual(specs["F"].example, "")
        self.assertEqual(specs["G"].example, "")

    def test_type_name_is_case_insensitive(self) -> None:
        specs = parse_env_example("RETRIES=3 # type: INT\n")
        self.assertEqual(specs["RETRIES"].type, "int")

    def test_annotation_inside_quotes_is_ignored(self) -> None:
        specs = parse_env_example('NOTE="# type: int"\n')
        self.assertEqual(specs["NOTE"].type, "str")
        self.assertEqual(specs["NOTE"].example, "# type: int")

    def test_rejects_malformed_input(self) -> None:
        for text in (
            "NOT AN ASSIGNMENT\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            'A="unterminated\n',
            'A="x" trailing\n',
            "A=1 # type: float\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_parse_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_spec_repr_hides_example_value(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))


class CheckEnvironmentTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_optional_key_may_be_present_and_is_type_checked(self) -> None:
        env = dict(VALID_ENV, SENTRY_HOST="https://sentry.example.com")
        self.assertEqual(check_env_contract(EXAMPLE, env), [])
        env["SENTRY_HOST"] = "not a url"
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([d.kind for d in diagnostics], ["type_mismatch"])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(EXAMPLE, env),
            [
                Diagnostic("missing", "APP_NAME", "APP_NAME: required key is missing"),
                Diagnostic("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys_hide_values(self) -> None:
        env = dict(VALID_ENV, ZED="visible-ish", EXTRA_FLAG="on")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("extra", "EXTRA_FLAG"), ("extra", "ZED")])
        self.assertNotIn("visible-ish", format_diagnostics(diagnostics))

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="localhost/db",
            SIGNING_KEY="",
        )
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_KEY"),
            ],
        )
        self.assertEqual(diagnostics[2].message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_values(self) -> None:
        specs = {
            "N": EnvVarSpec("N", "", type="int"),
            "B": EnvVarSpec("B", "", type="bool"),
            "U": EnvVarSpec("U", "", type="url"),
        }
        for n, b, u in (("-5", "TRUE", "redis://cache:6379"), ("+0", "off", "http://[::1]:80/")):
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_environment(specs, {"N": n, "B": b, "U": u}), [])
        for u in ("http://", "://host", "http://[bad"):
            with self.subTest(u=u):
                diagnostics = check_environment(specs, {"N": "1", "B": "1", "U": u})
                self.assertEqual([d.kind for d in diagnostics], ["type_mismatch"])

    def test_output_is_sorted_and_deterministic(self) -> None:
        env = {"PORT": "x", "AAA_EXTRA": "1", "DEBUG": "true"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))


class MaskingTests(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        for key in ("DB_PASSWORD", "github_token", "AWS_SECRET_ACCESS_KEY", "STRIPE_API_KEY", "SENTRY_DSN"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_name(key))
        for key in ("PORT", "APP_NAME", "DEBUG"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_name(key))

    def test_non_sensitive_values_stay_visible(self) -> None:
        specs = parse_env_example("WORKERS=4  # type: int\n")
        report = format_diagnostics(check_environment(specs, {"WORKERS": "four"}))
        self.assertEqual(report, "[type_mismatch] WORKERS: expected int, got 'four'")

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = {"CERT_BLOB": EnvVarSpec("CERT_BLOB", "", type="secret")}
        diagnostics = check_environment(specs, {"CERT_BLOB": ""})
        self.assertEqual(diagnostics[0].message, f"CERT_BLOB: expected secret, got {MASK}")

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = parse_env_example("API_KEY_ROTATION_DAYS=30  # type: int\n")
        diagnostics = check_environment(specs, {"API_KEY_ROTATION_DAYS": raw})
        report = format_diagnostics(diagnostics)
        self.assertNotIn(raw, report)
        self.assertEqual(report, f"[type_mismatch] API_KEY_ROTATION_DAYS: expected int, got {MASK}")

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        secret = "hunter2"
        specs = parse_env_example(
            textwrap.dedent(
                """\
                AUTH_PORT=  # type: int
                SESSION_FLAG=  # type: bool
                CALLBACK_SECRET=  # type: url
                REQUIRED_NAME=
                """
            )
        )
        env = {
            "AUTH_PORT": secret,
            "SESSION_FLAG": secret,
            "CALLBACK_SECRET": secret,
            "UNDOCUMENTED_TOKEN": secret,
        }
        diagnostics = check_environment(specs, env)
        self.assertEqual({d.kind for d in diagnostics}, {"missing", "extra", "type_mismatch"})
        self.assertNotIn(secret, format_diagnostics(diagnostics))
        self.assertNotIn(secret, repr(diagnostics))


if __name__ == "__main__":
    unittest.main()
