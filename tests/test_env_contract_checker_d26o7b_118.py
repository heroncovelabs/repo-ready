import unittest

from repo_ready.env_contract_checker_d26o7b_118 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
PORT=8080  # type: int
DEBUG="false" # type: bool
API_URL='https://api.example.com' # type: url
SIGNING_SECRET=  # type: secret
DB_PASSWORD=changeme
export APP_NAME="demo # not a comment"
SENTRY_DSN=  # type: url, optional
"""

VALID = {
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.com/v1",
    "SIGNING_SECRET": "hunter2",
    "DB_PASSWORD": "hunter2",
    "APP_NAME": "demo",
}


class ParseTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["PORT", "DEBUG", "API_URL", "SIGNING_SECRET", "DB_PASSWORD", "APP_NAME", "SENTRY_DSN"],
        )
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "8080", "int", True, 2))
        self.assertEqual(entries["DEBUG"].example, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["API_URL"].example, "https://api.example.com")
        self.assertEqual(entries["API_URL"].type, "url")
        self.assertEqual(entries["SIGNING_SECRET"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].type, "str")
        self.assertEqual(entries["APP_NAME"].example, "demo # not a comment")
        self.assertFalse(entries["SENTRY_DSN"].required)
        self.assertTrue(entries["PORT"].required)

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        (entry,) = parse_env_example("COLOR=red#bold # type: str\n")
        self.assertEqual(entry.example, "red#bold")

    def test_double_quoted_escapes(self) -> None:
        (entry,) = parse_env_example('GREETING="say \\"hi\\"" # type: str\n')
        self.assertEqual(entry.example, 'say "hi"')

    def test_sensitive_property(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertTrue(entries["SIGNING_SECRET"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)

    def test_rejects_malformed_input(self) -> None:
        for text in ("NOT AN ASSIGNMENT\n", "1BAD=x\n", 'Q="open\n', 'Q="a" trailing\n'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "line 1"):
                parse_env_example(text)

    def test_rejects_duplicates_and_unknown_types(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("A=1 # type: float\n")


class CheckTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_key_may_be_absent_but_is_type_checked(self) -> None:
        findings = check_env_contract(EXAMPLE, {**VALID, "SENTRY_DSN": "not a url"})
        self.assertEqual([(f.kind, f.key) for f in findings], [(TYPE_MISMATCH, "SENTRY_DSN")])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")]
        )
        self.assertIsNone(findings[0].value)

    def test_extra_undocumented_keys(self) -> None:
        findings = check_env_contract(EXAMPLE, {**VALID, "ZETA": "z", "ALPHA": "a"})
        self.assertEqual(
            [(f.kind, f.key) for f in findings], [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")]
        )
        self.assertEqual(findings[0].value, "'a'")

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "API_URL": "api.example.com",
            "SIGNING_SECRET": "",
        }
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "API_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SECRET"),
            ],
        )
        self.assertEqual(findings[2].message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        example = "N=1 # type: int\nB=yes # type: bool\nU=x # type: url\n"
        for value in ("-3", "+7", "0"):
            self.assertEqual(check_env_contract(example, {"N": value, "B": "ON", "U": "redis://h:6379"}), [])

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        candidate = {"EXTRA": "x", "PORT": "x", **{k: VALID[k] for k in ("DEBUG", "API_URL")}}
        kinds = [f.kind for f in check_env_contract(EXAMPLE, candidate)]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH].index))
        self.assertEqual(check_env_contract(EXAMPLE, candidate), check_env_contract(EXAMPLE, dict(reversed(candidate.items()))))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "STRIPE_API_KEY", "aws_secret_access_key", "AUTH"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "PASSAGE"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_values_never_appear_in_output(self) -> None:
        raw = "hunter2-" + "abcd" * 4
        example = "SIGNING=x # type: secret\nCOUNT=1 # type: int\n"
        candidate = {"SIGNING": raw, "COUNT": "1"}
        # Sensitive-named keys leak nothing, whether mistyped or undocumented.
        findings = check_env_contract(example + "DB_PASSWORD=x # type: int\n", {**candidate, "DB_PASSWORD": raw})
        findings += check_env_contract(example, {**candidate, "SERVICE_TOKEN": raw, "API_KEY": raw})
        self.assertEqual(
            [(f.kind, f.key, f.value) for f in findings],
            [(TYPE_MISMATCH, "DB_PASSWORD", MASK), (EXTRA_KEY, "API_KEY", MASK), (EXTRA_KEY, "SERVICE_TOKEN", MASK)],
        )
        output = format_findings(findings) + repr(findings)
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        (finding,) = check_env_contract("WEBHOOK=x # type: secret\n", {"WEBHOOK": ""})
        self.assertEqual(finding.value, MASK)
        self.assertEqual(finding.message, f"WEBHOOK: expected secret, got {MASK}")

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('DB_PASSWORD="hunter2" oops\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_format_findings(self) -> None:
        findings = check_env_contract("A=1 # type: int\n", {"A": "x", "B_TOKEN": "hunter2"})
        self.assertEqual(
            format_findings(findings),
            f"extra_key: B_TOKEN: undocumented key (value {MASK})\ntype_mismatch: A: expected int, got 'x'",
        )


if __name__ == "__main__":
    unittest.main()
