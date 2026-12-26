import unittest

from repo_ready.env_contract_checker_d26o7b_093 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
SITE_URL='https://example.com/#home'  # type: url
API_TOKEN=  # type: secret
SIGNING_SALT=changeme
COLOR=#fff
LOG_LEVEL=info  # optional
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "TRUE",
    "SITE_URL": "https://app.example.org",
    "API_TOKEN": "hunter2",
    "SIGNING_SALT": "pepper",
    "COLOR": "#000",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "API_TOKEN", "SIGNING_SALT", "COLOR", "LOG_LEVEL"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["SITE_URL"], "url")
        self.assertEqual(types["API_TOKEN"], "secret")
        self.assertEqual(types["APP_NAME"], "str")

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(self.specs["COLOR"].example, "#fff")
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["API_TOKEN"].example, "")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\n"  # type: secret\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi"\n')
        self.assertEqual(specs["GREETING"].type, "secret")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_type_annotation_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # Type: INT")["N"].type, "int")

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5  # type: float\n")

    def test_malformed_line_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot a pair\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')

    def test_spec_repr_hides_example_value(self) -> None:
        specs = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", repr(specs["DB_PASSWORD"]))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, VALID_ENV)
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "env contract OK")

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("missing", "APP_NAME"), ("missing", "PORT")],
        )

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            findings,
            [
                EnvFinding("extra", "ALPHA", "ALPHA: undocumented key (value '2')", "2"),
                EnvFinding("extra", "ZETA", "ZETA: undocumented key (value '1')", "1"),
            ],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="not a url", API_TOKEN="")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "API_TOKEN"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SITE_URL"),
            ],
        )
        port = next(f for f in findings if f.key == "PORT")
        self.assertEqual(port.message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=no # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-12", "B": "on", "U": "postgres://db:5432/app"},
            {"N": "+7", "B": "0", "U": "http://localhost"},
        ):
            self.assertEqual(check_env_contract(specs, env), [])
        bad = check_env_contract(specs, {"N": "1.5", "B": "y", "U": "/relative/path"})
        self.assertEqual([f.key for f in bad], ["B", "N", "U"])

    def test_findings_sorted_by_key_then_kind(self) -> None:
        specs = parse_env_example("B=1 # type: int\nD=x\n")
        findings = check_env_contract(specs, {"B": "x", "A": "1", "C": "2"})
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [("A", "extra"), ("B", "type_mismatch"), ("C", "extra"), ("D", "missing")],
        )

    def test_deterministic_regardless_of_env_order(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA_ONE="1", EXTRA_TWO="2")
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(
            check_env_contract(self.specs, env),
            check_env_contract(self.specs, reversed_env),
        )


class MaskingTests(unittest.TestCase):
    # Built from parts so no credential-shaped literal sits in the source.
    RAW = "sk_" + "live_" + "Zq9" * 6

    def assert_masked(self, findings: list[EnvFinding]) -> None:
        self.assertTrue(findings)
        report = format_findings(findings)
        self.assertNotIn(self.RAW, report)
        self.assertNotIn(self.RAW, repr(findings))
        for finding in findings:
            self.assertEqual(finding.value, MASK)
            self.assertIn(MASK, finding.message)

    def test_secret_annotation_marks_non_sensitive_name(self) -> None:
        specs = parse_env_example("WEBHOOK=  # type: secret\nENDPOINT=  # type: url\n")
        self.assertTrue(specs["WEBHOOK"].sensitive)
        self.assertFalse(specs["ENDPOINT"].sensitive)
        self.assertEqual(check_env_contract(specs, {"WEBHOOK": self.RAW, "ENDPOINT": "https://x.io"}), [])

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        specs = parse_env_example("WEBHOOK=  # type: secret\n")
        findings = check_env_contract(specs, {"WEBHOOK": ""})
        self.assertEqual(findings, [EnvFinding("type_mismatch", "WEBHOOK", "WEBHOOK: expected secret, got '***'", MASK)])

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        specs = parse_env_example("DB_PASSWORD=0  # type: int\n")
        self.assert_masked(check_env_contract(specs, {"DB_PASSWORD": self.RAW}))

    def test_extra_sensitive_named_key_is_masked(self) -> None:
        findings = check_env_contract({}, {"STRIPE_API_KEY": self.RAW, "AUTH_TOKEN": self.RAW})
        self.assertEqual([f.key for f in findings], ["AUTH_TOKEN", "STRIPE_API_KEY"])
        self.assert_masked(findings)

    def test_non_sensitive_values_are_shown(self) -> None:
        findings = check_env_contract({}, {"REGION": "eu-west-1"})
        self.assertEqual(findings[0].value, "eu-west-1")

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("KEYBOARD_LAYOUT", "PORT", "TOKENIZER_MODEL", "MONKEY"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
