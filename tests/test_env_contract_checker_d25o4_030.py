import unittest

from repo_ready.env_contract_checker_d25o4_030 import (
    MASK,
    EnvFinding,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
API_TOKEN=changeme  # type: secret
SENTRY_DSN=  # type: url optional
DB_PASSWORD=placeholder
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "Yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "swordfish",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN",
             "SENTRY_DSN", "DB_PASSWORD"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["SENTRY_DSN"].default, "")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {"APP_NAME": "str", "PORT": "int", "DEBUG": "bool", "DATABASE_URL": "url",
             "API_TOKEN": "secret", "SENTRY_DSN": "url", "DB_PASSWORD": "str"},
        )

    def test_optional_annotation(self) -> None:
        self.assertFalse(self.specs["SENTRY_DSN"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["DB_PASSWORD"].line, 8)

    def test_hash_inside_values(self) -> None:
        specs = parse_env_example("A=\"x # y\"\nB=a#b\n")
        self.assertEqual(specs["A"].default, "x # y")
        self.assertEqual(specs["B"].default, "a#b")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\"\\nbye"  # type: str\n')
        self.assertEqual(specs["MSG"].default, 'say "hi"\nbye')

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # TYPE: Int\n")["N"].type, "int")

    def test_errors(self) -> None:
        cases = {
            "NOEQUALS\n": "expected KEY=value",
            "1BAD=x\n": "invalid key name",
            "A=1\nA=2\n": "line 2: duplicate key A",
            "A=1 # type: float\n": "unknown type",
            'A="open\n': "unterminated",
            'A="x" y\n': "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, VALID_ENV)
        self.assertEqual(findings, [])
        self.assertEqual(format_report(findings), "env contract OK")

    def test_optional_key_may_be_set(self) -> None:
        env = dict(VALID_ENV, SENTRY_DSN="https://sentry.example.com/1")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("missing", "API_TOKEN"), ("missing", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZED="1", EXTRA_SECRET="hunter2")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("extra", "EXTRA_SECRET"), ("extra", "ZED")],
        )
        self.assertNotIn("hunter2", format_report(findings))

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", DATABASE_URL="not a url")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("type_mismatch", "DATABASE_URL"), ("type_mismatch", "DEBUG"),
             ("type_mismatch", "PORT")],
        )
        messages = {f.key: f.message for f in findings}
        self.assertEqual(messages["PORT"], "expected int, got '80a'")
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("'not a url'", messages["DATABASE_URL"])

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=1 # type: bool\nU= # type: url\n")
        for env in (
            {"N": "-12", "B": "OFF", "U": "http://localhost:8000"},
            {"N": "+3", "B": "true", "U": "redis://cache:6379/0"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_empty_secret_is_type_mismatch(self) -> None:
        findings = check_env_contract(self.specs, dict(VALID_ENV, API_TOKEN=""))
        self.assertEqual(
            findings,
            [EnvFinding("type_mismatch", "API_TOKEN",
                        f"expected non-empty secret, got {MASK}")],
        )

    def test_findings_sorted_deterministically(self) -> None:
        env = dict(VALID_ENV, PORT="x", AAA="1")
        del env["DEBUG"]
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            format_report(first),
            "extra: AAA: key is not documented in .env.example\n"
            "missing: DEBUG: required key is not set\n"
            "type_mismatch: PORT: expected int, got 'x'",
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY",
                     "PRIVATE_KEY_PEM", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "hunter2-" + "x" * 8
        specs = parse_env_example("SIGNING_SALT=  # type: secret\n")
        spec = specs["SIGNING_SALT"]
        self.assertTrue(spec.sensitive)
        finding = check_env_contract(specs, {"SIGNING_SALT": ""})[0]
        self.assertIn(MASK, finding.message)
        self.assertNotIn(raw, repr(EnvVarSpec("SIGNING_SALT", raw, "secret")))

    def test_sensitive_named_mismatch_value_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = parse_env_example("API_KEY_COUNT=1  # type: int\n")
        findings = check_env_contract(specs, {"API_KEY_COUNT": raw})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].message, f"expected int, got {MASK}")
        for text in (findings[0].message, str(findings[0]), repr(findings[0]),
                     format_report(findings)):
            self.assertNotIn(raw, text)

    def test_spec_repr_masks_sensitive_defaults(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertNotIn("changeme", repr(specs["API_TOKEN"]))
        self.assertNotIn("placeholder", repr(specs["DB_PASSWORD"]))
        self.assertIn("'8080'", repr(specs["PORT"]))

    def test_mask_does_not_leak_length(self) -> None:
        specs = parse_env_example("TOKEN_TTL=1 # type: int\n")
        short = check_env_contract(specs, {"TOKEN_TTL": "a"})[0].message
        long = check_env_contract(specs, {"TOKEN_TTL": "a" * 40})[0].message
        self.assertEqual(short, long)


if __name__ == "__main__":
    unittest.main()
