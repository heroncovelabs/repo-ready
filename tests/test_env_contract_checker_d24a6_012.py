import unittest

from repo_ready.env_contract_checker_d24a6_012 import (
    MASK,
    EnvExampleError,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # human readable
PORT=8000 # type: int
DEBUG='false' # type: bool
DATABASE_URL= # type: url
SESSION_SIGNER= # type: secret
DB_PASSWORD= # type: string

LOG_LEVEL=info
"""

SECRET_VALUE = "hunter2"


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "yes",
        "DATABASE_URL": "postgres://db.local:5432/app",
        "SESSION_SIGNER": SECRET_VALUE,
        "DB_PASSWORD": SECRET_VALUE,
    }


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER",
             "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["APP_NAME"].type, "string")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8000")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["LOG_LEVEL"].line, 9)

    def test_required_when_example_value_empty(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertTrue(specs["DATABASE_URL"].required)
        self.assertTrue(specs["SESSION_SIGNER"].required)
        self.assertFalse(specs["PORT"].required)
        self.assertFalse(specs["LOG_LEVEL"].required)

    def test_hash_inside_quotes_is_kept(self) -> None:
        (spec,) = parse_env_example('COLOR="#fff" # type: string\n')
        self.assertEqual(spec.default, "#fff")

    def test_unquoted_hash_without_space_is_value(self) -> None:
        (spec,) = parse_env_example("ANCHOR=page#top\n")
        self.assertEqual(spec.default, "page#top")

    def test_malformed_lines_raise(self) -> None:
        cases = {
            "NO_EQUALS\n": "expected KEY=VALUE",
            "1BAD=x\n": "invalid key",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "A=1\nA=2\n": "duplicate key",
            "A=1 # type: float\n": "unknown type",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(EnvExampleError, reason):
                    parse_env_example(text)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("# header\nOK=1\nbroken\n")
        self.assertEqual(ctx.exception.line, 3)

    def test_spec_repr_hides_default(self) -> None:
        (spec,) = parse_env_example(f"API_TOKEN={SECRET_VALUE} # type: secret\n")
        self.assertNotIn(SECRET_VALUE, repr(spec))
        self.assertTrue(spec.sensitive)


class TestCheck(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_accepts_parsed_specs(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), valid_env())
        self.assertTrue(report.ok)

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["DATABASE_URL"]
        del env["PORT"]  # optional: has a default
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.key for f in report.findings], ["DATABASE_URL"])
        self.assertEqual(report.findings[0].kind, "missing")

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["FEATURE_X"] = "on"
        report = check_env_contract(EXAMPLE, env)
        (finding,) = report.by_kind("extra")
        self.assertEqual(finding.key, "FEATURE_X")
        self.assertEqual(finding.value, "on")
        self.assertIn("undocumented", finding.message)

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("type", "DATABASE_URL"), ("type", "DEBUG"), ("type", "PORT")],
        )
        self.assertIn("expected int, got 'eighty'", report.render())

    def test_valid_type_values(self) -> None:
        for value in ("0", "-3", "+42"):
            with self.subTest(value=value):
                env = dict(valid_env(), PORT=value)
                self.assertTrue(check_env_contract(EXAMPLE, env).ok)
        for value in ("true", "FALSE", "1", "off"):
            with self.subTest(value=value):
                env = dict(valid_env(), DEBUG=value)
                self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_findings_are_sorted_deterministically(self) -> None:
        env = {"ZED": "1", "ALPHA": "2", "PORT": "x", "DEBUG": "y"}
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                ("missing", "DATABASE_URL"),
                ("missing", "DB_PASSWORD"),
                ("missing", "SESSION_SIGNER"),
                ("extra", "ALPHA"),
                ("extra", "ZED"),
                ("type", "DEBUG"),
                ("type", "PORT"),
            ],
        )
        self.assertEqual(report, check_env_contract(EXAMPLE, dict(reversed(env.items()))))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "client_secret",
                     "AUTH_HEADER", "AWS_ACCESS_KEY_ID", "PRIVATE_PEM"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_type_error_is_masked(self) -> None:
        text = "SMTP_PASSWORD= # type: int\n"
        report = check_env_contract(text, {"SMTP_PASSWORD": SECRET_VALUE})
        (finding,) = report.findings
        self.assertEqual(finding.value, MASK)
        self.assertNotIn(SECRET_VALUE, finding.message)
        self.assertNotIn(SECRET_VALUE, report.render())
        self.assertNotIn(SECRET_VALUE, repr(report))

    def test_secret_annotated_value_masked(self) -> None:
        spec = EnvVarSpec("SIGNER", "secret", True, 1)
        self.assertTrue(spec.sensitive)
        report = check_env_contract([spec], {"SIGNER": SECRET_VALUE, "X": "1"})
        self.assertNotIn(SECRET_VALUE, report.render())
        self.assertNotIn(SECRET_VALUE, repr(report))

    def test_extra_sensitive_key_masked(self) -> None:
        token = "tok-" + "abcd" * 4
        report = check_env_contract(EXAMPLE, dict(valid_env(), GITHUB_TOKEN=token))
        (finding,) = report.by_kind("extra")
        self.assertEqual(finding.value, MASK)
        self.assertNotIn(token, report.render())
        self.assertNotIn(token, repr(report))

    def test_no_secret_in_any_diagnostic(self) -> None:
        env = {
            "SESSION_SIGNER": SECRET_VALUE,
            "DB_PASSWORD": SECRET_VALUE,
            "STRIPE_API_KEY": SECRET_VALUE,
            "PORT": "bad",
        }
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        self.assertNotIn(SECRET_VALUE, report.render())
        self.assertNotIn(SECRET_VALUE, repr(report))

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example(f'API_TOKEN="{SECRET_VALUE}" junk\n')
        self.assertNotIn(SECRET_VALUE, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
