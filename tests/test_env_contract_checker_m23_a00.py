import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVar,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8000  # type: int
DEBUG="false"  # type: bool
DATABASE_URL='postgres://localhost/app'  # type: url
SESSION_SIGNER=changeme  # type: secret
DB_PASSWORD=example
LOG_LEVEL=info  # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
}


def kinds_and_keys(findings):
    return [(finding.kind, finding.key) for finding in findings]


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_types_and_required_flags_in_order(self) -> None:
        contract = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(contract),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(contract["APP_NAME"], EnvVar("APP_NAME", "str", True, 2, "demo"))
        self.assertEqual(contract["PORT"].type, "int")
        self.assertEqual(contract["PORT"].example, "8000")
        self.assertEqual(contract["DEBUG"].type, "bool")
        self.assertEqual(contract["DATABASE_URL"].type, "url")
        self.assertEqual(contract["SESSION_SIGNER"].type, "secret")
        self.assertFalse(contract["LOG_LEVEL"].required)
        self.assertTrue(contract["PORT"].required)

    def test_quoted_values_and_comments(self) -> None:
        contract = parse_env_example(
            'A="has # hash"  # type: str\n'
            "B='single # kept'\n"
            'C="line\\nbreak \\"quoted\\""\n'
            "D=plain#not-a-comment\n"
            "E=\n"
            "  # indented comment\n"
        )
        self.assertEqual(contract["A"].example, "has # hash")
        self.assertEqual(contract["B"].example, "single # kept")
        self.assertEqual(contract["C"].example, 'line\nbreak "quoted"')
        self.assertEqual(contract["D"].example, "plain#not-a-comment")
        self.assertEqual(contract["E"].example, "")
        self.assertEqual(len(contract), 5)

    def test_type_annotation_with_optional(self) -> None:
        var = parse_env_example("RETRIES=3  # type: int, optional\n")["RETRIES"]
        self.assertEqual((var.type, var.required), ("int", False))

    def test_example_value_is_not_in_repr(self) -> None:
        var = parse_env_example("API_TOKEN=hunter2  # type: secret\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(var))

    def test_malformed_lines_raise_without_echoing_content(self) -> None:
        cases = {
            "hunter2\n": "expected KEY=VALUE",
            "1BAD=hunter2\n": "expected KEY=VALUE",
            'A="hunter2\n': "unterminated",
            "A='hunter2\n": "unterminated",
            'A="hunter2" trailing\n': "unexpected text",
            "A=hunter2  # type: float\n": "unknown type",
            "A=1\nA=hunter2\n": "duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "ok")

    def test_accepts_parsed_contract(self) -> None:
        contract = parse_env_example(EXAMPLE)
        self.assertEqual(check_env_contract(contract, VALID_ENV), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds_and_keys(findings), [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertEqual(findings[1].message, "required key 'PORT' is missing")

    def test_missing_optional_key_is_allowed(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds_and_keys(findings), [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", SESSION_SIGNER="")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            kinds_and_keys(findings),
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
            ],
        )
        self.assertEqual(findings[2].message, "key 'PORT' expects type int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        contract = "N=1  # type: int\nB=1  # type: bool\nU=https://x  # type: url\n"
        for number in ("0", "-5", "+12", " 7 "):
            for flag in ("TRUE", "no", "On", "0"):
                env = {"N": number, "B": flag, "U": "https://example.com/path"}
                self.assertEqual(check_env_contract(contract, env), [], (number, flag))

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "DEBUG": "true"}
        findings = check_env_contract(EXAMPLE, env)
        kinds = [finding.kind for finding in findings]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH].index))
        self.assertEqual(findings, check_env_contract(EXAMPLE, dict(reversed(list(env.items())))))

    def test_non_string_values_raise_type_error(self) -> None:
        with self.assertRaises(TypeError) as caught:
            check_env_contract(EXAMPLE, {"PORT": 8080})
        self.assertNotIn("8080", str(caught.exception))


class MaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "github_token", "CLIENT_SECRET", "AUTH"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY", "LOG_LEVEL", "KEYBOARD_LAYOUT"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_is_masked(self) -> None:
        contract = "SIGNER=x  # type: secret\n"
        findings = check_env_contract(contract, {"SIGNER": ""})
        self.assertEqual(findings[0].message, f"key 'SIGNER' expects type secret, got {MASK}")

    def test_sensitive_named_value_is_masked_in_all_output(self) -> None:
        raw = "hunter2-" + "x" * 8
        contract = "API_TOKEN=x  # type: int\nDB_PASSWORD=x  # type: url\n"
        findings = check_env_contract(contract, {"API_TOKEN": raw, "DB_PASSWORD": raw, "OTHER_SECRET": raw})
        self.assertEqual(
            kinds_and_keys(findings),
            [(EXTRA_KEY, "OTHER_SECRET"), (TYPE_MISMATCH, "API_TOKEN"), (TYPE_MISMATCH, "DB_PASSWORD")],
        )
        rendered = format_findings(findings) + repr(findings) + str([f.to_dict() for f in findings])
        self.assertNotIn(raw, rendered)
        self.assertIn(MASK, findings[1].message)
        self.assertIn(MASK, findings[2].message)

    def test_url_credentials_are_masked(self) -> None:
        contract = "SERVICE_URL=x  # type: int\n"
        findings = check_env_contract(contract, {"SERVICE_URL": "https://admin:hunter2@host/"})
        self.assertNotIn("hunter2", findings[0].message)
        self.assertIn(f"https://{MASK}@host/", findings[0].message)

    def test_non_sensitive_value_is_shown(self) -> None:
        findings = check_env_contract("WORKERS=1  # type: int\n", {"WORKERS": "many"})
        self.assertIn("'many'", findings[0].message)

    def test_format_findings(self) -> None:
        findings = check_env_contract("A=1\n", {"B": "2"})
        self.assertEqual(
            format_findings(findings),
            "missing_key: required key 'A' is missing\n"
            "extra_key: key 'B' is not documented in .env.example",
        )


if __name__ == "__main__":
    unittest.main()
