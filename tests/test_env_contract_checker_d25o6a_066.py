import unittest

from repo_ready.env_contract_checker_d25o6a_066 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # not a comment"
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_KEY=changeme # type: secret
SENTRY_DSN=  # type: url optional
API_TOKEN=
GREETING="line\\none \\"quoted\\""
"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "TRUE",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_KEY": "hunter2",
    "API_TOKEN": "hunter2-token",
    "GREETING": "hi",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SIGNING_KEY",
                "SENTRY_DSN",
                "API_TOKEN",
                "GREETING",
            ],
        )

    def test_quoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["GREETING"].default, 'line\none "quoted"')

    def test_bare_values_strip_inline_comment(self) -> None:
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["SENTRY_DSN"].default, "")
        self.assertEqual(self.specs["API_TOKEN"].default, "")

    def test_bare_value_keeps_hash_without_leading_space(self) -> None:
        specs = parse_env_example("COLOR=#fff\n")
        self.assertEqual(specs["COLOR"].default, "#fff")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": None,
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "SENTRY_DSN": "url",
                "API_TOKEN": None,
                "GREETING": None,
            },
        )

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["SENTRY_DSN"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_rejected(self) -> None:
        for text in ("NOT AN ASSIGNMENT\n", "1BAD=x\n", 'X="open\n', "X='open\n"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_parse_error_does_not_echo_line(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("PASSWORD='hunter2\n")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_default_hidden_from_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["SIGNING_KEY"]))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, VALID)
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "env contract OK")

    def test_optional_url_validated_when_present(self) -> None:
        good = dict(VALID, SENTRY_DSN="https://sentry.example.com/1")
        self.assertEqual(check_env_contract(self.specs, good), [])
        bad = dict(VALID, SENTRY_DSN="not a url")
        self.assertEqual(
            [f.kind for f in check_env_contract(self.specs, bad)], ["type_mismatch"]
        )

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "DEBUG")}
        findings = check_env_contract(self.specs, candidate)
        self.assertEqual(
            findings,
            [
                EnvFinding("missing", "DEBUG", "DEBUG: required key is missing"),
                EnvFinding("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        findings = check_env_contract(self.specs, candidate)
        self.assertEqual([(f.kind, f.key) for f in findings], [("extra", "ALPHA"), ("extra", "ZETA")])

    def test_type_errors(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SIGNING_KEY=""
        )
        findings = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_KEY"),
            ],
        )
        messages = {f.key: f.message for f in findings}
        self.assertEqual(messages["PORT"], "PORT: expected int, got 'eighty'")
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("expected url", messages["DATABASE_URL"])
        self.assertIn("expected non-empty secret", messages["SIGNING_KEY"])

    def test_accepted_type_variants(self) -> None:
        for port in ("0", "-1", "+42", " 8080 "):
            with self.subTest(port=port):
                self.assertEqual(check_env_contract(self.specs, dict(VALID, PORT=port)), [])
        for flag in ("1", "0", "yes", "No", "on", "OFF", "False"):
            with self.subTest(flag=flag):
                self.assertEqual(check_env_contract(self.specs, dict(VALID, DEBUG=flag)), [])

    def test_non_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID, PORT=8080))

    def test_findings_are_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["DEBUG"]
        first = check_env_contract(self.specs, candidate)
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            format_findings(first),
            "missing: DEBUG: required key is missing\n"
            "extra: EXTRA: key is not documented in .env.example\n"
            "type_mismatch: PORT: expected int, got 'x'",
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_TOKEN", "db_password", "AWS_SECRET_ACCESS_KEY", "STRIPE_APIKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("plain", False), "'plain'")

    def test_secret_annotation_marks_spec_sensitive(self) -> None:
        specs = parse_env_example("SEED=  # type: secret\nPORT=1 # type: int\n")
        self.assertTrue(specs["SEED"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_secret_annotated_value_never_reported(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("SEED=  # type: secret\n")
        findings = check_env_contract(specs, {"SEED": raw, "OTHER": raw})
        self.assertEqual([f.kind for f in findings], ["extra"])
        self.assertNotIn(raw, format_findings(findings) + repr(findings))

    def test_sensitive_named_value_masked_in_type_error(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD_LENGTH=12 # type: int\n")
        findings = check_env_contract(specs, {"DB_PASSWORD_LENGTH": raw})
        self.assertEqual(
            findings[0].message, f"DB_PASSWORD_LENGTH: expected int, got {MASK}"
        )
        self.assertNotIn(raw, format_findings(findings))
        self.assertNotIn(raw, repr(findings))

    def test_sensitive_named_url_masked(self) -> None:
        raw = "user:" + "hunter2" + "@nohost"
        specs = parse_env_example("BROKER_AUTH=amqp://localhost # type: url\n")
        findings = check_env_contract(specs, {"BROKER_AUTH": raw})
        self.assertEqual(len(findings), 1)
        self.assertIn(MASK, findings[0].message)
        self.assertNotIn("hunter2", findings[0].message)

    def test_no_raw_values_in_full_report(self) -> None:
        specs = parse_env_example(EXAMPLE)
        secret = "AKIA" + "ABCD" * 4
        candidate = dict(VALID, SIGNING_KEY=secret, API_TOKEN=secret, PORT="bad")
        candidate["GITHUB_TOKEN"] = secret
        findings = check_env_contract(specs, candidate)
        report = format_findings(findings) + repr(findings)
        self.assertNotIn(secret, report)
        self.assertIn("GITHUB_TOKEN", report)


if __name__ == "__main__":
    unittest.main()
