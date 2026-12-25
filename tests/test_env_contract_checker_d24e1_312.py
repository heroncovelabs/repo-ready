import unittest

from repo_ready.env_contract_checker_d24e1_312 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # the display name
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL='https://api.example.com/v1#frag'  # type: url
SESSION_SIGNING=  # type: secret
DB_PASSWORD=
SENTRY_DSN=  # type: url, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_URL": "https://api.example.com",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "swordfish",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SESSION_SIGNING", "DB_PASSWORD", "SENTRY_DSN"],
        )

    def test_quoted_values_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["API_URL"].default, "https://api.example.com/v1#frag")
        self.assertEqual(specs["PORT"].default, "8080")

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNING"].type, "secret")
        self.assertEqual(specs["SENTRY_DSN"], EnvVarSpec("SENTRY_DSN", "", "url", False, 8))
        self.assertTrue(specs["PORT"].required)

    def test_double_quote_escapes_and_bare_hash(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n" # c\nB=a#b\nC=#only comment\n')
        self.assertEqual(specs["A"].default, 'say "hi"\n')
        self.assertEqual(specs["B"].default, "a#b")
        self.assertEqual(specs["C"].default, "")

    def test_malformed_input_raises(self) -> None:
        for text in ("NOVALUE\n", "1BAD=x\n", "A=1\nA=2\n", "A=1 # type: float\n", 'A="open\n', "A='x' y\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_errors_never_quote_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("TOKEN='hunter2' trailing\n")
        self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(EXAMPLE, VALID)
        self.assertEqual(findings, ())
        self.assertEqual(format_findings(findings), "env contract OK")

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), ())

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "DB_PASSWORD")}
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in findings], [("missing_key", "DB_PASSWORD"), ("missing_key", "PORT")])

    def test_optional_key_may_be_absent_but_is_type_checked(self) -> None:
        findings = check_env_contract(EXAMPLE, {**VALID, "SENTRY_DSN": "not a url"})
        self.assertEqual([(f.kind, f.key) for f in findings], [("type_mismatch", "SENTRY_DSN")])

    def test_extra_undocumented_keys(self) -> None:
        findings = check_env_contract(EXAMPLE, {**VALID, "ZETA": "1", "ALPHA": "2"})
        self.assertEqual([(f.kind, f.key) for f in findings], [("extra_key", "ALPHA"), ("extra_key", "ZETA")])
        self.assertEqual(findings[0].value, "'2'")

    def test_type_errors(self) -> None:
        bad = {**VALID, "PORT": "80a", "DEBUG": "maybe", "API_URL": "example.com", "SESSION_SIGNING": ""}
        findings = check_env_contract(EXAMPLE, bad)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "API_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_SIGNING"),
            ],
        )
        self.assertIn("'80a'", findings[2].message)

    def test_valid_type_variants(self) -> None:
        for port, debug in (("-1", "TRUE"), ("+42", "0"), (" 7 ", "Off")):
            with self.subTest(port=port, debug=debug):
                self.assertEqual(check_env_contract(EXAMPLE, {**VALID, "PORT": port, "DEBUG": debug}), ())

    def test_findings_are_deterministic(self) -> None:
        candidate = {"EXTRA": "x", "PORT": "nope"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})  # type: ignore[dict-item]


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "aws_secret_access_key", "API_KEY", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "MONKEY"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_masked_in_type_mismatch(self) -> None:
        contract = "SESSION_SIGNING=  # type: secret\nSIGNING_URL=  # type: url\n"
        findings = check_env_contract(contract, {"SESSION_SIGNING": "", "SIGNING_URL": "plain"})
        self.assertEqual([(f.key, f.value) for f in findings], [("SESSION_SIGNING", MASK), ("SIGNING_URL", "'plain'")])

    def test_valid_secret_has_no_findings(self) -> None:
        contract = "SIGNING_SALT=  # type: secret\n"
        self.assertEqual(check_env_contract(contract, {"SIGNING_SALT": "hunter2"}), ())

    def test_sensitive_named_typed_value_masked(self) -> None:
        raw = "postgres-" + "pw-" + "hunter2"
        findings = check_env_contract("DATABASE_PASSWORD=  # type: url\n", {"DATABASE_PASSWORD": raw})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].value, MASK)
        self.assertNotIn(raw, findings[0].message)
        self.assertNotIn(raw, format_findings(findings))
        self.assertNotIn(raw, repr(findings))

    def test_extra_sensitive_key_masked(self) -> None:
        raw = "ghp_" + "x" * 8
        findings = check_env_contract(EXAMPLE, {**VALID, "GITHUB_TOKEN": raw})
        self.assertEqual([(f.kind, f.key, f.value) for f in findings], [("extra_key", "GITHUB_TOKEN", MASK)])
        report = format_findings(findings)
        self.assertNotIn(raw, report)
        self.assertIn(MASK, report)

    def test_mask_does_not_leak_length(self) -> None:
        short = check_env_contract("", {"API_TOKEN": "a"})
        long = check_env_contract("", {"API_TOKEN": "a" * 50})
        self.assertEqual(short[0].message, long[0].message)

    def test_full_report_never_contains_secret_values(self) -> None:
        secrets = {"SESSION_SIGNING": "", "DB_PASSWORD": "swordfish", "EXTRA_SECRET": "hunter2"}
        contract = EXAMPLE + "PIN_CODE=  # type: secret, optional\n"
        candidate = {**VALID, **secrets, "PIN_CODE": "1234", "PORT": "x"}
        report = format_findings(check_env_contract(contract, candidate))
        for raw in ("swordfish", "hunter2", "1234"):
            self.assertNotIn(raw, report)
        self.assertIn("type_mismatch: PORT", report)


if __name__ == "__main__":
    unittest.main()
