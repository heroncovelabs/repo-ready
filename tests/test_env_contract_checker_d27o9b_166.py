import unittest

from repo_ready.env_contract_checker_d27o9b_166 import (
    MASK,
    EnvFinding,
    EnvSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
    value_matches_type,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false"  # type: bool
SITE_URL='https://example.com/#home'  # type: url
API_SECRET=  # type: secret
DB_PASSWORD=changeme
MOTTO="say \\"hi\\" # not a comment"
LOG_DIR=/var/log#app
CACHE_TTL=60  # type: int, optional
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "yes",
    "SITE_URL": "https://prod.example.org",
    "API_SECRET": "hunter2",
    "DB_PASSWORD": "correct-horse",
    "MOTTO": "hello",
    "LOG_DIR": "/srv/log",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SITE_URL",
                "API_SECRET",
                "DB_PASSWORD",
                "MOTTO",
                "LOG_DIR",
                "CACHE_TTL",
            ],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["SITE_URL"], "url")
        self.assertEqual(types["API_SECRET"], "secret")
        self.assertEqual(types["CACHE_TTL"], "int")

    def test_quoted_and_bare_values(self) -> None:
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(self.specs["MOTTO"].example, 'say "hi" # not a comment')
        self.assertEqual(self.specs["LOG_DIR"].example, "/var/log#app")
        self.assertEqual(self.specs["API_SECRET"].example, "")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["CACHE_TTL"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["APP_NAME"].line, 2)

    def test_sensitive_specs(self) -> None:
        self.assertTrue(self.specs["API_SECRET"].sensitive)
        self.assertTrue(self.specs["DB_PASSWORD"].sensitive)
        self.assertFalse(self.specs["APP_NAME"].sensitive)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5  # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_lines_rejected_without_echoing_content(self) -> None:
        for text in ("not an assignment hunter2", 'TOKEN="hunter2', "TOKEN='x' hunter2"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))
                self.assertIn("line 1", str(ctx.exception))


class TestTypes(unittest.TestCase):
    def test_value_matches_type(self) -> None:
        cases = [
            ("42", "int", True),
            ("-7", "int", True),
            ("4.2", "int", False),
            ("TRUE", "bool", True),
            ("off", "bool", True),
            ("maybe", "bool", False),
            ("postgres://db:5432/app", "url", True),
            ("example.com", "url", False),
            ("hunter2", "secret", True),
            ("", "secret", False),
            ("", "str", True),
        ]
        for value, type_name, expected in cases:
            with self.subTest(value=value, type_name=type_name):
                self.assertEqual(value_matches_type(value, type_name), expected)

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "github_token", "AWS_SECRET_ACCESS_KEY", "API_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "PASSENGER"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, VALID_ENV)
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "environment matches contract")

    def test_optional_key_may_be_present(self) -> None:
        env = dict(VALID_ENV, CACHE_TTL="30")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "API_SECRET")}
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            findings,
            [
                EnvFinding("missing", "API_SECRET", "API_SECRET: required key is missing"),
                EnvFinding("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, FEATURE_X="on")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            findings,
            [EnvFinding("extra", "FEATURE_X", "FEATURE_X: undocumented key (value 'on')")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="nowhere")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.code, f.key) for f in findings],
            [("type_mismatch", "DEBUG"), ("type_mismatch", "PORT"), ("type_mismatch", "SITE_URL")],
        )
        self.assertEqual(findings[1].message, "PORT: expected int, got 'eighty'")

    def test_findings_are_deterministic_and_sorted(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [(f.key, f.code) for f in first]
        self.assertEqual(keys, sorted(keys))


class TestMasking(unittest.TestCase):
    def test_secret_values_never_appear_in_diagnostics(self) -> None:
        specs = {
            "SIGNING": EnvSpec("SIGNING", type="int"),
            "API_TOKEN": EnvSpec("API_TOKEN", type="url"),
            "VAULT": EnvSpec("VAULT", type="secret"),
        }
        raw_token = "ghp_" + "abcd" * 9
        env = {
            "SIGNING": "notanint",
            "API_TOKEN": raw_token,
            "VAULT": "",
            "STRIPE_SECRET": "sk_" + "live_" + "x" * 20,
            "DB_PASS": "hunter2",
        }
        findings = check_env_contract(specs, env)
        report = format_findings(findings)
        for finding in findings:
            self.assertNotIn(raw_token, finding.message)
        for raw in (raw_token, env["STRIPE_SECRET"], "hunter2"):
            self.assertNotIn(raw, report)
        self.assertIn(f"API_TOKEN: expected url, got {MASK}", report)
        self.assertIn(f"STRIPE_SECRET: undocumented key (value {MASK})", report)
        self.assertIn(f"DB_PASS: undocumented key (value {MASK})", report)
        self.assertIn("SIGNING: expected int, got 'notanint'", report)

    def test_secret_annotated_value_masked_on_type_error(self) -> None:
        specs = parse_env_example("SESSION_BLOB=  # type: secret\nMODE=a\n")
        self.assertTrue(specs["SESSION_BLOB"].sensitive)
        # A secret-typed key with a bad type cannot leak: only empty values fail,
        # and the mask is shown regardless of the value.
        findings = check_env_contract(specs, {"SESSION_BLOB": "", "MODE": "b"})
        self.assertEqual(findings[0].message, f"SESSION_BLOB: expected secret, got {MASK}")

    def test_sensitive_name_masked_on_type_error(self) -> None:
        specs = parse_env_example("DB_PASSWORD=1234  # type: int\n")
        findings = check_env_contract(specs, {"DB_PASSWORD": "hunter2"})
        self.assertEqual(findings[0].message, f"DB_PASSWORD: expected int, got {MASK}")
        self.assertNotIn("hunter2", format_findings(findings))


if __name__ == "__main__":
    unittest.main()
