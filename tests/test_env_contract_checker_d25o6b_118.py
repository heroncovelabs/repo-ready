import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o6b_118 import (
    MASK,
    EnvVarSpec,
    Finding,
    check_env_contract,
    format_report,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false" # type: bool
SITE_URL='https://example.com/#home'  # type: url
STRIPE_KEY=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # type: str?
GREETING="say \\"hi\\" # not a comment"
"""

SECRET = "hunter2-" + "s3cr3t"


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "true",
        "SITE_URL": "https://example.org",
        "STRIPE_KEY": SECRET,
        "DB_PASSWORD": SECRET,
        "GREETING": "hello",
    }


class TestParse(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self):
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SITE_URL",
                "STRIPE_KEY",
                "DB_PASSWORD",
                "LOG_LEVEL",
                "GREETING",
            ],
        )

    def test_types_and_required(self):
        self.assertEqual(self.specs["PORT"], EnvVarSpec("PORT", "8080", "int", True, 3))
        self.assertEqual(self.specs["APP_NAME"].type, "str")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["SITE_URL"].type, "url")
        self.assertEqual(self.specs["STRIPE_KEY"].type, "secret")
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertEqual(self.specs["LOG_LEVEL"].type, "str")

    def test_quoted_values(self):
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["SITE_URL"].default, "https://example.com/#home")
        self.assertEqual(self.specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(self.specs["GREETING"].type, "str")

    def test_inline_comment_stripped_and_empty_value(self):
        self.assertEqual(self.specs["STRIPE_KEY"].default, "changeme")
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")
        self.assertEqual(parse_env_example("A=# type: int")["A"].type, "int")
        self.assertEqual(parse_env_example("A=x#y")["A"].default, "x#y")

    def test_malformed_line(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot a pair " + SECRET)

    def test_errors_do_not_echo_values(self):
        for text in ("1BAD=" + SECRET, "A='" + SECRET, "A='x' " + SECRET):
            with self.assertRaises(ValueError) as ctx:
                parse_env_example(text)
            self.assertNotIn(SECRET, str(ctx.exception))

    def test_unknown_type(self):
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("A=1 # type: float")

    def test_duplicate_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2")

    def test_load_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self):
        self.assertEqual(check_env_contract(self.specs, valid_env()), [])
        self.assertEqual(format_report([]), "OK")

    def test_valid_type_variants(self):
        env = valid_env()
        for port in ("0", "-1", "+42"):
            env["PORT"] = port
            self.assertEqual(check_env_contract(self.specs, env), [])
        for flag in ("TRUE", "no", "1", "Off"):
            env["DEBUG"] = flag
            self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required(self):
        env = valid_env()
        del env["PORT"]
        env["APP_NAME"] = ""
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            findings,
            [
                Finding("missing", "APP_NAME", "APP_NAME: required key is missing"),
                Finding("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_optional_may_be_absent(self):
        env = valid_env()
        env.pop("LOG_LEVEL", None)
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_extra_keys(self):
        env = valid_env()
        env["ZEBRA"] = "stripes"
        env["ALPHA"] = "1"
        findings = check_env_contract(self.specs, env)
        self.assertEqual([f.kind for f in findings], ["extra", "extra"])
        self.assertEqual([f.key for f in findings], ["ALPHA", "ZEBRA"])
        self.assertEqual(findings[1].message, "ZEBRA: undocumented key (value 'stripes')")

    def test_type_mismatches(self):
        env = valid_env()
        env.update(PORT="80a", DEBUG="maybe", SITE_URL="not a url")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SITE_URL"),
            ],
        )
        self.assertEqual(findings[1].message, "PORT: expected int, got '80a'")

    def test_deterministic_order(self):
        env = valid_env()
        env.update(PORT="x", EXTRA="1")
        del env["APP_NAME"]
        reversed_env = dict(reversed(list(env.items())))
        first = check_env_contract(self.specs, env)
        self.assertEqual(first, check_env_contract(self.specs, reversed_env))
        self.assertEqual(
            [f.key for f in first], ["APP_NAME", "EXTRA", "PORT"]
        )


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self):
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "aws_secret", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "APP_NAME", "DEBUG"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_extra_sensitive_value_masked(self):
        specs = parse_env_example("PORT=1 # type: int")
        env = {"PORT": "1", "GITHUB_TOKEN": SECRET, "MY_PASSWORD": SECRET}
        findings = check_env_contract(specs, env)
        report = format_report(findings)
        self.assertEqual(len(findings), 2)
        self.assertNotIn(SECRET, report)
        self.assertIn(MASK, report)

    def test_sensitive_named_type_mismatch_masked(self):
        specs = parse_env_example("SESSION_TTL=60 # type: int")
        findings = check_env_contract(specs, {"SESSION_TTL": SECRET})
        self.assertEqual(findings[0].message, f"SESSION_TTL: expected int, got {MASK}")

    def test_secret_annotated_values_never_shown(self):
        specs = parse_env_example(EXAMPLE)
        env = valid_env()
        env.update(PORT="bad", EXTRA_SECRET=SECRET)
        report = format_report(check_env_contract(specs, env))
        self.assertNotIn(SECRET, report)

    def test_url_password_redacted(self):
        specs = parse_env_example("DATABASE_URL=postgres://localhost/db # type: url")
        env = {"DATABASE_URL": "x", "CACHE_URL": "redis://user:" + SECRET + "@cache:6379/0"}
        findings = check_env_contract(specs, env)
        report = format_report(findings)
        self.assertNotIn(SECRET, report)
        self.assertIn(f"redis://user:{MASK}@cache:6379/0", report)


if __name__ == "__main__":
    unittest.main()
