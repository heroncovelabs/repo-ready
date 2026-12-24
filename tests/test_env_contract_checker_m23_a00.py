import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="Demo App"  # display name
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
API_TOKEN=changeme  # type: secret
SESSION_PASSWORD=
SENTRY_DSN=  # type: url, optional
GREETING="say \\"hi\\" # not a comment"
"""

SECRET_VALUE = "hunter2"


def _valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "API_TOKEN": SECRET_VALUE,
        "SESSION_PASSWORD": SECRET_VALUE,
        "GREETING": "hello",
    }


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "API_TOKEN",
                "SESSION_PASSWORD",
                "SENTRY_DSN",
                "GREETING",
            ],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "Demo App")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(self.specs["GREETING"].example, 'say "hi" # not a comment')
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["SENTRY_DSN"].example, "")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "API_TOKEN": "secret",
                "SESSION_PASSWORD": "str",
                "SENTRY_DSN": "url",
                "GREETING": "str",
            },
        )

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["SENTRY_DSN"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_hash_inside_bare_value_is_kept(self) -> None:
        specs = parse_env_example("COLOR='#fff'\nTAG=a#b # type: secret\nEMPTY=# type: int\n")
        self.assertEqual(specs["COLOR"].example, "#fff")
        self.assertEqual(specs["EMPTY"].example, "")
        self.assertEqual(specs["EMPTY"].type, "int")
        self.assertEqual(specs["TAG"].example, "a#b")
        self.assertEqual(specs["TAG"].type, "secret")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("RAW='a\\nb'\n")
        self.assertEqual(specs["RAW"].example, "a\\nb")

    def test_malformed_input_raises(self) -> None:
        cases = {
            "NOT AN ASSIGNMENT\n": "line 1",
            "1BAD=x\n": "line 1",
            "A=1\nA=2\n": "duplicate key A",
            "A=1 # type: float\n": "unknown type",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, _valid_env())
        self.assertEqual(findings, [])
        self.assertEqual(format_report(findings), "env contract OK")

    def test_optional_key_may_be_absent_but_is_type_checked(self) -> None:
        env = _valid_env()
        env["SENTRY_DSN"] = "not a url"
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.key, f.code) for f in findings], [("SENTRY_DSN", "type_mismatch")])

    def test_missing_required_keys(self) -> None:
        env = _valid_env()
        del env["PORT"]
        del env["API_TOKEN"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.key, f.code) for f in findings],
            [("API_TOKEN", "missing"), ("PORT", "missing")],
        )
        self.assertEqual(findings[1].message, "PORT: required key is not set")

    def test_extra_undocumented_keys(self) -> None:
        env = _valid_env()
        env["EXTRA_FLAG"] = "on"
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.key, f.code) for f in findings], [("EXTRA_FLAG", "undocumented")])
        self.assertEqual(findings[0].value, "'on'")

    def test_type_mismatches(self) -> None:
        env = _valid_env()
        env.update(PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", API_TOKEN="")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.key, f.code) for f in findings],
            [
                ("API_TOKEN", "type_mismatch"),
                ("DATABASE_URL", "type_mismatch"),
                ("DEBUG", "type_mismatch"),
                ("PORT", "type_mismatch"),
            ],
        )
        self.assertEqual(findings[3].message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for env in ({"N": "-42", "B": "YES"}, {"N": "+7", "B": "Off"}):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_findings_are_deterministic(self) -> None:
        env = {"ZETA": "1", "ALPHA": "2", "PORT": "x"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(format_report(first), format_report(second))

    def test_non_string_value_raises(self) -> None:
        env = _valid_env()
        env["PORT"] = 8080  # type: ignore[assignment]
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, env)


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "STRIPE_API_KEY", "AWS_SECRET_ACCESS_KEY", "SMTP_PASS"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "BYPASS_CACHE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_spec_sensitivity(self) -> None:
        self.assertTrue(EnvVarSpec("OPAQUE", "", type="secret").sensitive)
        self.assertTrue(EnvVarSpec("DB_PASSWORD", "").sensitive)
        self.assertFalse(EnvVarSpec("PORT", "", type="int").sensitive)

    def test_secret_annotated_value_is_masked_on_type_mismatch(self) -> None:
        specs = {"OPAQUE": EnvVarSpec("OPAQUE", "", type="secret")}
        findings = check_env_contract(specs, {"OPAQUE": ""})
        self.assertEqual(findings[0].value, MASK)
        self.assertEqual(findings[0].message, f"OPAQUE: expected secret, got {MASK}")

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        specs = parse_env_example("WORKERS=1 # type: int\nSIGNING_SECRET=1 # type: int\n")
        env = {"WORKERS": "abc", "SIGNING_SECRET": SECRET_VALUE}
        findings = check_env_contract(specs, env)
        self.assertEqual([f.value for f in findings], [MASK, "'abc'"])
        self.assertNotIn(SECRET_VALUE, format_report(findings))
        self.assertNotIn(SECRET_VALUE, repr(findings))

    def test_sensitive_undocumented_value_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        env = {"AWS_ACCESS_KEY": raw, "DEPLOY_TOKEN": SECRET_VALUE, "REGION": "eu-west-1"}
        findings = check_env_contract({}, env)
        report = format_report(findings)
        self.assertEqual([f.value for f in findings], [MASK, MASK, "'eu-west-1'"])
        self.assertNotIn(raw, report)
        self.assertNotIn(SECRET_VALUE, report)
        self.assertIn("eu-west-1", report)

    def test_url_password_is_redacted(self) -> None:
        env = {"CACHE_URL": f"redis://admin:{SECRET_VALUE}@cache:6379/0"}
        findings = check_env_contract({}, env)
        self.assertEqual(findings[0].value, f"'redis://admin:{MASK}@cache:6379/0'")
        self.assertNotIn(SECRET_VALUE, format_report(findings))

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        specs = parse_env_example("API_TOKEN=1 # type: int\nSESSION_PASSWORD=1 # type: bool\n")
        env = {
            "API_TOKEN": SECRET_VALUE,
            "SESSION_PASSWORD": SECRET_VALUE,
            "GITHUB_TOKEN": SECRET_VALUE,
        }
        findings = check_env_contract(specs, env)
        self.assertEqual(len(findings), 3)
        self.assertNotIn(SECRET_VALUE, format_report(findings))
        self.assertNotIn(SECRET_VALUE, repr(findings))


if __name__ == "__main__":
    unittest.main()
