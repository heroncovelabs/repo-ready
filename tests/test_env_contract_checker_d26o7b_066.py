import unittest

from repo_ready.env_contract_checker_d26o7b_066 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export PORT=8080            # type: int
DEBUG="false"               # type: bool; optional
SITE_URL='https://example.org/#top'  # type: url
API_TOKEN=                  # type: secret
GREETING="say \\"hi\\"\\n"  # plain string
NAME=app # trailing comment
COLOR=red#not-a-comment
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "yes",
    "SITE_URL": "http://localhost:8000",
    "API_TOKEN": "hunter2",
    "GREETING": "hello",
    "NAME": "svc",
    "COLOR": "blue",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_values_types_and_required(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "SITE_URL", "API_TOKEN", "GREETING", "NAME", "COLOR"],
        )
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "8080", "int", True, 2))
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["SITE_URL"].default, "https://example.org/#top")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["GREETING"].default, 'say "hi"\n')
        self.assertEqual(specs["GREETING"].type, "str")
        self.assertEqual(specs["NAME"].default, "app")
        self.assertEqual(specs["COLOR"].default, "red#not-a-comment")

    def test_single_quotes_are_literal(self) -> None:
        (spec,) = parse_env_example("RAW='a\\nb' # type: secret\n")
        self.assertEqual(spec.default, "a\\nb")
        self.assertTrue(spec.sensitive)

    def test_ignores_blank_and_comment_lines(self) -> None:
        self.assertEqual(parse_env_example("\n   \n# A=1\n  # type: int\n"), [])

    def test_rejects_malformed_lines(self) -> None:
        cases = {
            "NOT_AN_ASSIGNMENT\n": "line 1",
            "A=1\n1BAD=2\n": "line 2",
            'A="unterminated\n': "unterminated",
            "A='x' junk\n": "unexpected text",
            "A=1 # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract: OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(check_env_contract(specs, VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "NAME")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("missing", "NAME"), ("missing", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZEBRA="1", APPLE="2")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("extra", "APPLE"), ("extra", "ZEBRA")],
        )
        self.assertIn("'2'", report.findings[0].message)

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", SITE_URL="not a url")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SITE_URL"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", report.findings[1].message)

    def test_type_values_accepted(self) -> None:
        contract = "N=1 # type: int\nB=on # type: bool\nU=x # type: url\n"
        for n, b, u in [("-3", "TRUE", "postgres://db:5432/app"), (" +7 ", "0", "s3://bucket")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(contract, {"N": n, "B": b, "U": u}).ok)

    def test_findings_are_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["NAME"]
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [f.kind for f in first.findings], ["extra", "missing", "type_mismatch"]
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN",
                     "AUTH_HEADER", "PRIVATE_PEM", "KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "MONKEY", "KEYBOARD_LAYOUT", "AUTHOR"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2-" + "x" * 8
        report = check_env_contract("DB_PASSWORD_LEN=1 # type: int\n", {"DB_PASSWORD_LEN": raw})
        (finding,) = report.findings
        self.assertEqual(finding.kind, "type_mismatch")
        self.assertIn(MASK, finding.message)
        self.assertNotIn(raw, finding.message)
        self.assertNotIn(raw, report.format())

    def test_secret_annotation_marks_any_name_sensitive(self) -> None:
        raw = "hunter2"
        spec = EnvVarSpec("OPAQUE", "", type="secret")
        report = check_env_contract([spec], {"OPAQUE": raw})
        self.assertTrue(report.ok)
        self.assertTrue(spec.sensitive)
        self.assertNotIn(raw, report.format())

    def test_extra_sensitive_keys_are_masked(self) -> None:
        secret = "AKIA" + "ABCD" * 4
        report = check_env_contract(EXAMPLE, dict(VALID, AWS_ACCESS_KEY_ID=secret,
                                                  STRIPE_TOKEN="hunter2"))
        text = report.format()
        self.assertEqual([f.key for f in report.findings], ["AWS_ACCESS_KEY_ID", "STRIPE_TOKEN"])
        for finding in report.findings:
            self.assertIn(MASK, finding.message)
        self.assertNotIn(secret, text)
        self.assertNotIn("hunter2", text)

    def test_example_defaults_never_appear(self) -> None:
        contract = "SESSION_SECRET=hunter2 # type: secret\nPORT=1 # type: int\n"
        report = check_env_contract(contract, {"PORT": "bad", "EXTRA_PASSWORD": "hunter3"})
        text = report.format()
        self.assertNotIn("hunter2", text)
        self.assertNotIn("hunter3", text)
        self.assertIn("missing", text)


if __name__ == "__main__":
    unittest.main()
