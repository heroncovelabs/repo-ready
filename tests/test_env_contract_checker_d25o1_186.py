import textwrap
import unittest

from repo_ready.env_contract_checker_d25o1_186 import (
    MASK,
    EnvFinding,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export APP_NAME=demo
    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_URL="https://example.invalid/v1#frag"  # type: url
    GREETING='hello # not a comment'
    SESSION_SIGNER=      # type: secret
    DB_PASSWORD=changeme
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "API_URL": "https://api.example.invalid/v2",
    "GREETING": "hi",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "GREETING", "SESSION_SIGNER", "DB_PASSWORD"],
        )

    def test_type_annotations_and_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_values_keep_hash_characters(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["API_URL"].default, "https://example.invalid/v1#frag")
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["SESSION_SIGNER"].default, "")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\"\\nbye"\n')
        self.assertEqual(specs["MSG"].default, 'say "hi"\nbye')

    def test_type_names_are_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # TYPE: Int\n")["N"].type, "int")

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOT AN ASSIGNMENT\n": "line 1",
            "A=1\nA=2\n": "duplicate key 'A'",
            "A=1 # type: float\n": "unknown type 'float'",
            'A="unterminated\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "1BAD=x\n": "expected KEY=VALUE",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_spec_repr_hides_default(self) -> None:
        spec = parse_env_example("DB_PASSWORD=hunter2\n")["DB_PASSWORD"]
        self.assertNotIn("hunter2", repr(spec))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "API_URL")}
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate),
            [
                EnvFinding("API_URL", "missing", "API_URL: required key is not set"),
                EnvFinding("PORT", "missing", "PORT: required key is not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="two")
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate),
            [
                EnvFinding("ALPHA", "extra", "ALPHA: undocumented key (value 'two')"),
                EnvFinding("ZETA", "extra", "ZETA: undocumented key (value '1')"),
            ],
        )

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", API_URL="not-a-url")
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate),
            [
                EnvFinding("API_URL", "type_mismatch", "API_URL: expected url, got 'not-a-url'"),
                EnvFinding("DEBUG", "type_mismatch", "DEBUG: expected bool, got 'maybe'"),
                EnvFinding("PORT", "type_mismatch", "PORT: expected int, got 'eighty'"),
            ],
        )

    def test_type_validation_accepts_valid_forms(self) -> None:
        contract = "N=0 # type: int\nB=0 # type: bool\nU=x # type: url\n"
        for candidate in (
            {"N": "-42", "B": "off", "U": "postgres://db.internal:5432/app"},
            {"N": "+7", "B": "Yes", "U": "http://localhost"},
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(check_env_contract(contract, candidate), [])

    def test_empty_secret_is_a_type_error(self) -> None:
        findings = check_env_contract(EXAMPLE, dict(VALID, SESSION_SIGNER=""))
        self.assertEqual(
            findings,
            [EnvFinding("SESSION_SIGNER", "type_mismatch", f"SESSION_SIGNER: expected secret, got {MASK}")],
        )

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))

    def test_output_is_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA_B="1", EXTRA_A="2")
        del candidate["APP_NAME"]
        first = check_env_contract(EXAMPLE, candidate)
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(EXAMPLE, reordered))
        self.assertEqual(first, sorted(first))


class MaskingTests(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH", "PRIVATE_KEY_PEM"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        spec = parse_env_example("SESSION_SIGNER=hunter2 # type: secret\n")["SESSION_SIGNER"]
        self.assertFalse(is_sensitive_name("SESSION_SIGNER"))
        self.assertTrue(spec.sensitive)
        findings = check_env_contract("SESSION_SIGNER=hunter2 # type: secret\n", {"SESSION_SIGNER": ""})
        self.assertEqual(findings[0].message, f"SESSION_SIGNER: expected secret, got {MASK}")

    def test_non_sensitive_value_is_shown(self) -> None:
        findings = check_env_contract("SIGNER_PORT=1 # type: int\n", {"SIGNER_PORT": "abc"})
        self.assertIn("'abc'", findings[0].message)

    def test_sensitive_type_mismatch_is_masked(self) -> None:
        raw = "sk_" + "live" + "_abc123"
        findings = check_env_contract("API_TOKEN_TTL=1 # type: int\n", {"API_TOKEN_TTL": raw})
        self.assertEqual(
            findings, [EnvFinding("API_TOKEN_TTL", "type_mismatch", f"API_TOKEN_TTL: expected int, got {MASK}")]
        )
        self.assertNotIn(raw, format_findings(findings))

    def test_sensitive_extra_key_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        findings = check_env_contract(EXAMPLE, dict(VALID, AWS_ACCESS_KEY=raw))
        self.assertEqual(
            findings, [EnvFinding("AWS_ACCESS_KEY", "extra", f"AWS_ACCESS_KEY: undocumented key (value {MASK})")]
        )

    def test_raw_values_never_appear_in_any_diagnostic(self) -> None:
        secrets = {"SESSION_SIGNER": "", "DB_PASSWORD": "hunter2", "STRIPE_SECRET": "s3cr3t-value"}
        contract = EXAMPLE + "PIN_TOKEN=0 # type: int\n"
        candidate = dict(VALID, PIN_TOKEN="hunter2-token", **secrets)
        report = format_findings(check_env_contract(contract, candidate))
        self.assertIn("PIN_TOKEN", report)
        self.assertIn("STRIPE_SECRET", report)
        for value in ("hunter2", "s3cr3t-value", "hunter2-token"):
            self.assertNotIn(value, report)
        self.assertEqual(report.count(MASK), 3)

    def test_mask_does_not_leak_length(self) -> None:
        short = check_env_contract("X_TOKEN=1 # type: int\n", {"X_TOKEN": "a"})
        long = check_env_contract("X_TOKEN=1 # type: int\n", {"X_TOKEN": "a" * 64})
        self.assertEqual(short, long)


class FormatFindingsTests(unittest.TestCase):
    def test_formats_one_line_per_finding(self) -> None:
        findings = [EnvFinding("A", "missing", "A: required key is not set")]
        self.assertEqual(format_findings(findings), "missing: A: required key is not set")
        self.assertEqual(format_findings([]), "")

    def test_spec_defaults(self) -> None:
        spec = EnvVarSpec("PORT")
        self.assertEqual((spec.type, spec.required, spec.sensitive), ("str", True, False))


if __name__ == "__main__":
    unittest.main()
