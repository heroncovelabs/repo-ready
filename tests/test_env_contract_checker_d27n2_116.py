import unittest

from repo_ready.env_contract_checker_d27n2_116 import (
    KINDS,
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
export DEBUG="false"  # type: bool, optional
APP_NAME='Repo # Ready'
SIGNING_SECRET=changeme  # type: secret
API_TOKEN=
LOG_LEVEL=info # optional
"""

SECRET = "hunter2"

VALID_ENV = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "PORT": "8080",
    "DEBUG": "true",
    "APP_NAME": "Repo Ready",
    "SIGNING_SECRET": SECRET,
    "API_TOKEN": "tok-" + "abc",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_types_quotes_comments_and_optional(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "SIGNING_SECRET", "API_TOKEN", "LOG_LEVEL"],
        )
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost:5432/app")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].line, 3)
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["APP_NAME"].example, "Repo # Ready")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["SIGNING_SECRET"].type, "secret")
        self.assertTrue(specs["SIGNING_SECRET"].required)
        self.assertEqual(specs["API_TOKEN"].example, "")
        self.assertFalse(specs["LOG_LEVEL"].required)

    def test_double_quote_escapes_and_hash_inside_unquoted_value(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\n"\nHOME_URL=http://x/#top\n')
        self.assertEqual(specs[0].example, 'say "hi"\n')
        self.assertEqual(specs[1].example, "http://x/#top")

    def test_type_annotation_is_case_insensitive(self) -> None:
        (spec,) = parse_env_example("PORT=1 # Type: INT\n")
        self.assertEqual(spec.type, "int")

    def test_quoted_annotation_text_is_not_a_comment(self) -> None:
        (spec,) = parse_env_example('NOTE="# type: int"\n')
        self.assertEqual(spec.type, "str")
        self.assertEqual(spec.example, "# type: int")

    def test_malformed_input_raises_without_echoing_content(self) -> None:
        cases = {
            "not an assignment " + SECRET: "line 1: expected KEY=VALUE",
            "PORT=1\nPORT=2": "line 2: duplicate key PORT",
            "PORT=1 # type: float": "line 1: unknown type 'float' for PORT",
            'DB_PASSWORD="' + SECRET: "line 1: unterminated quoted value",
            "DB_PASSWORD='" + SECRET + "' trailing": "line 1: unexpected text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertEqual(str(caught.exception), message)
                self.assertNotIn(SECRET, str(caught.exception))

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(None)  # type: ignore[arg-type]

    def test_spec_repr_hides_example_value(self) -> None:
        (spec,) = parse_env_example("DB_PASSWORD=" + SECRET + "\n")
        self.assertNotIn(SECRET, repr(spec))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.checked, 7)
        self.assertEqual(
            format_report(report), "OK: 7 documented key(s), 0 error(s), 0 warning(s)\n"
        )

    def test_accepts_parsed_specs(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), VALID_ENV)
        self.assertTrue(report.ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["SIGNING_SECRET"]
        del env["DEBUG"]
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        self.assertEqual(
            [(f.kind, f.key, f.severity) for f in report.findings],
            [("missing_key", "PORT", "error"), ("missing_key", "SIGNING_SECRET", "error")],
        )
        self.assertEqual(report.findings[0].message, "PORT: required key is not set")

    def test_extra_undocumented_keys_are_warnings_without_values(self) -> None:
        env = dict(VALID_ENV, ZETA="visible-value", ALPHA="1")
        report = check_env_contract(EXAMPLE, env)
        self.assertTrue(report.ok)
        self.assertEqual(
            [(f.kind, f.key, f.severity) for f in report.findings],
            [("extra_key", "ALPHA", "warning"), ("extra_key", "ZETA", "warning")],
        )
        self.assertNotIn("visible-value", format_report(report))

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV,
            DATABASE_URL="localhost",
            PORT="eighty",
            DEBUG="maybe",
            SIGNING_SECRET="",
        )
        report = check_env_contract(EXAMPLE, env)
        messages = {f.key: f.message for f in report.findings if f.kind == "type_mismatch"}
        self.assertEqual(
            messages,
            {
                "DATABASE_URL": "DATABASE_URL: expected url, got 'localhost'",
                "DEBUG": "DEBUG: expected bool, got 'maybe'",
                "PORT": "PORT: expected int, got 'eighty'",
                "SIGNING_SECRET": f"SIGNING_SECRET: expected secret, got {MASK}",
            },
        )
        self.assertFalse(report.ok)

    def test_type_rules(self) -> None:
        cases = [
            ("int", "-42", True),
            ("int", "4.2", False),
            ("bool", "YES", True),
            ("bool", "off", True),
            ("bool", "2", False),
            ("url", "https://example.com/path", True),
            ("url", "https://", False),
            ("url", "http://[::1", False),
            ("secret", "x", True),
            ("str", "", True),
        ]
        for var_type, value, valid in cases:
            with self.subTest(var_type=var_type, value=value):
                report = check_env_contract([EnvVarSpec("VALUE", var_type)], {"VALUE": value})
                self.assertEqual(report.ok, valid)

    def test_empty_optional_value_is_not_type_checked(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID_ENV, DEBUG=""))
        self.assertTrue(report.ok)

    def test_findings_sorted_by_kind_then_key(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA="1")
        del env["APP_NAME"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("missing_key", "APP_NAME"), ("type_mismatch", "PORT"), ("extra_key", "EXTRA")],
        )
        self.assertEqual(KINDS, ("missing_key", "type_mismatch", "extra_key"))

    def test_deterministic(self) -> None:
        env = dict(VALID_ENV, PORT="x", B="1", A="2")
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(format_report(first), format_report(second))

    def test_rejects_bad_environ(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, [("PORT", "1")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 1})  # type: ignore[dict-item]


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUBTOKEN", "client_secret", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        report = check_env_contract("CONFIG_BLOB=x # type: secret\n", {"CONFIG_BLOB": ""})
        self.assertIn(MASK, report.findings[0].message)

    def test_sensitive_named_value_is_masked_in_all_output(self) -> None:
        example = "DB_PASSWORD=x # type: int\n"
        report = check_env_contract(example, {"DB_PASSWORD": SECRET})
        self.assertEqual(report.findings[0].message, f"DB_PASSWORD: expected int, got {MASK}")
        for output in (repr(report), str(report.to_dict()), format_report(report)):
            self.assertNotIn(SECRET, output)

    def test_secret_embedded_in_other_value_is_redacted(self) -> None:
        example = "SIGNING_SECRET=x # type: secret\nPORT=1 # type: int\n"
        env = {"SIGNING_SECRET": SECRET, "PORT": "port-" + SECRET}
        report = check_env_contract(example, env)
        self.assertEqual(report.findings[0].message, f"PORT: expected int, got 'port-{MASK}'")
        self.assertNotIn(SECRET, format_report(report))

    def test_undocumented_sensitive_value_is_redacted(self) -> None:
        env = {"PORT": SECRET, "LEGACY_TOKEN": SECRET}
        report = check_env_contract("PORT=1 # type: int\n", env)
        output = format_report(report)
        self.assertIn("LEGACY_TOKEN", output)
        self.assertNotIn(SECRET, output)

    def test_format_report_lists_findings_and_summary(self) -> None:
        report = check_env_contract(EXAMPLE, {"PORT": "x", "EXTRA": "1"})
        text = format_report(report)
        self.assertIn("error: [missing_key] DATABASE_URL: required key is not set\n", text)
        self.assertIn("warning: [extra_key] EXTRA: not documented in .env.example\n", text)
        self.assertTrue(text.endswith("FAILED: 7 documented key(s), 5 error(s), 1 warning(s)\n"))


if __name__ == "__main__":
    unittest.main()
