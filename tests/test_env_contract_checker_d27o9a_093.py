import unittest

from repo_ready.env_contract_checker_d27o9a_093 import (
    MASK,
    EnvEntry,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false" # type: bool
SERVICE_URL='https://example.invalid/api'  # type: url
SIGNING_KEY=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info  # optional

"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "SERVICE_URL": "https://example.invalid/api",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_order_and_skips_comments(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_type_annotations_and_defaults(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "int", True, 3, "8080"))
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["SERVICE_URL"].type, "url")
        self.assertEqual(entries["SIGNING_KEY"].type, "secret")
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertTrue(entries["APP_NAME"].required)

    def test_quoted_values(self) -> None:
        entries = parse_env_example(
            'A="has # hash"  # type: str\n'
            "B='literal \\n'\n"
            'C="line\\nbreak \\"q\\""\n'
            "D=bare#notcomment\n"
            "E=bare # comment\n"
        )
        self.assertEqual(entries["A"].example, "has # hash")
        self.assertEqual(entries["B"].example, "literal \\n")
        self.assertEqual(entries["C"].example, 'line\nbreak "q"')
        self.assertEqual(entries["D"].example, "bare#notcomment")
        self.assertEqual(entries["E"].example, "bare")

    def test_combined_annotations(self) -> None:
        entries = parse_env_example("TOKEN_TTL=  # type: INT; optional\n")
        self.assertEqual(entries["TOKEN_TTL"].type, "int")
        self.assertFalse(entries["TOKEN_TTL"].required)

    def test_example_value_not_in_repr(self) -> None:
        entries = parse_env_example("SIGNING_KEY=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(entries["SIGNING_KEY"]))

    def test_malformed_input_raises_without_leaking_content(self) -> None:
        cases = [
            "not an assignment hunter2",
            'A="hunter2',
            "A='hunter2",
            'A="x" hunter2',
            "A=1\nA=2",
            "A=1  # type: float",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))
                self.assertIn("line ", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["SIGNING_KEY"]
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("missing", "PORT"), ("missing", "SIGNING_KEY")],
        )

    def test_optional_key_may_be_absent_or_present(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": "debug"}), [])

    def test_extra_undocumented_keys(self) -> None:
        candidate = {**VALID, "ZETA": "1", "EXTRA_TOKEN": "hunter2"}
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("extra", "EXTRA_TOKEN"), ("extra", "ZETA")],
        )
        self.assertNotIn("hunter2", format_findings(findings))

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SERVICE_URL": "not a url",
        }
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            findings,
            [
                EnvFinding("type_mismatch", "DEBUG", "expected bool, got 'maybe'"),
                EnvFinding("type_mismatch", "PORT", "expected int, got 'eighty'"),
                EnvFinding("type_mismatch", "SERVICE_URL", "expected url, got 'not a url'"),
            ],
        )

    def test_type_acceptance(self) -> None:
        text = "N=  # type: int\nB=  # type: bool\nU=  # type: url\n"
        for value in ("0", "-12", "+7"):
            self.assertEqual(check_env_contract(text, {"N": value, "B": "1", "U": "http://h"}), [])
        for value in ("TRUE", "no", "On", "0"):
            self.assertEqual(check_env_contract(text, {"N": "1", "B": value, "U": "http://h"}), [])
        for bad in ("", "1.5", "0x10"):
            findings = check_env_contract(text, {"N": bad, "B": "1", "U": "http://h"})
            self.assertEqual([f.key for f in findings], ["N"])
        for bad in ("example.invalid", "http://", "/path"):
            findings = check_env_contract(text, {"N": "1", "B": "1", "U": bad})
            self.assertEqual([f.key for f in findings], ["U"])

    def test_findings_are_deterministic_and_sorted(self) -> None:
        candidate = {"ZZ": "1", "PORT": "x", "AA": "1"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        keys = [f.key for f in first]
        self.assertEqual(keys, sorted(keys))

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("PORT=1  # type: int\n", {"PORT": 1})  # type: ignore[dict-item]


class MaskingTests(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        entry = EnvEntry("SIGNING_MATERIAL", "secret", example=raw)
        self.assertTrue(entry.sensitive)
        self.assertFalse(EnvEntry("COUNT", "int").sensitive)
        findings = check_env_contract(
            {"SIGNING_MATERIAL": entry, "COUNT": EnvEntry("COUNT", "int")},
            {"SIGNING_MATERIAL": raw, "COUNT": "x", "OTHER": "1"},
        )
        self.assertEqual([f.kind for f in findings], ["type_mismatch", "extra"])
        self.assertNotIn(raw, format_findings(findings))
        self.assertNotIn(raw, repr(findings))

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "hunter2"
        findings = check_env_contract("API_TOKEN_TTL=  # type: int\n", {"API_TOKEN_TTL": raw})
        self.assertEqual(findings, [EnvFinding("type_mismatch", "API_TOKEN_TTL", f"expected int, got {MASK}")])
        self.assertNotIn(raw, format_findings(findings))
        self.assertNotIn(raw, repr(findings))

    def test_sensitive_url_is_masked(self) -> None:
        raw = "postgres:hunter2"
        findings = check_env_contract("DATABASE_DSN=  # type: url\n", {"DATABASE_DSN": raw})
        self.assertEqual([f.kind for f in findings], ["type_mismatch"])
        self.assertNotIn(raw, format_findings(findings))
        self.assertIn(MASK, findings[0].message)

    def test_no_raw_values_anywhere_in_report(self) -> None:
        secrets = {"DB_PASSWORD": "hunter2", "SIGNING_KEY": "hunter3", "EXTRA_SECRET": "hunter4"}
        candidate = {**VALID, **secrets, "PORT": "x"}
        output = format_findings(check_env_contract(EXAMPLE, candidate))
        for value in secrets.values():
            self.assertNotIn(value, output)
        self.assertIn("PORT", output)

    def test_mask_does_not_reveal_length(self) -> None:
        text = "SESSION_LIMIT=  # type: int\n"
        short = check_env_contract(text, {"SESSION_LIMIT": "a"})
        long = check_env_contract(text, {"SESSION_LIMIT": "a" * 40})
        self.assertEqual(short, long)

    def test_is_sensitive_name(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "APP_NAME", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)


class FormatFindingsTests(unittest.TestCase):
    def test_format(self) -> None:
        findings = [
            EnvFinding("missing", "A", "required key is not set"),
            EnvFinding("extra", "B", "key is not documented in .env.example"),
        ]
        self.assertEqual(
            format_findings(findings),
            "missing: A: required key is not set\nextra: B: key is not documented in .env.example",
        )
        self.assertEqual(format_findings([]), "")


if __name__ == "__main__":
    unittest.main()
