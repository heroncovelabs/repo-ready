import unittest

from repo_ready.env_contract_checker_d25o3_018 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG=false  # type: bool optional
SITE_URL='https://example.com/#home'  # type: url
DB_PASSWORD=changeme  # type: secret
SESSION_TOKEN=  # sensitive by name
GREETING=hello world # trailing comment
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "true",
    "SITE_URL": "https://example.org",
    "DB_PASSWORD": "hunter2",
    "SESSION_TOKEN": "s3cr3t-session",
    "GREETING": "hi",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "DB_PASSWORD", "SESSION_TOKEN", "GREETING"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertEqual(entries["SITE_URL"].default, "https://example.com/#home")
        self.assertEqual(entries["SITE_URL"].type, "url")
        self.assertEqual(entries["DB_PASSWORD"].type, "secret")
        self.assertEqual(entries["SESSION_TOKEN"].default, "")
        self.assertEqual(entries["GREETING"].default, "hello world")

    def test_hash_starts_comment_only_after_whitespace_or_equals(self) -> None:
        entries = parse_env_example("X=a#b\nY=#comment only\n")
        self.assertEqual(entries[0].default, "a#b")
        self.assertEqual(entries[1].default, "")

    def test_double_quote_escapes(self) -> None:
        (entry,) = parse_env_example('MSG="say \\"hi\\"\\nbye" # type: str')
        self.assertEqual(entry.default, 'say "hi"\nbye')

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOEQUALS": "expected KEY=value",
            "1BAD=x": "invalid key",
            "A=1\nA=2": "duplicate key",
            "A=1 # type: float": "unknown type",
            'A="open': "unterminated",
            'A="x" junk': "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_errors_never_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_KEY="hunter2')
        self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "")

    def test_optional_key_may_be_missing(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_entries(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertIn("PORT is required but missing", report.format())

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, UNDOCUMENTED="visible")
        report = check_env_contract(EXAMPLE, candidate)
        (finding,) = report.findings
        self.assertEqual((finding.kind, finding.key), (EXTRA, "UNDOCUMENTED"))
        self.assertIn("'visible'", finding.message)

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", SITE_URL="not a url", DB_PASSWORD="")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key, f.expected) for f in report.findings],
            [
                (TYPE_MISMATCH, "DB_PASSWORD", "secret"),
                (TYPE_MISMATCH, "DEBUG", "bool"),
                (TYPE_MISMATCH, "PORT", "int"),
                (TYPE_MISMATCH, "SITE_URL", "url"),
            ],
        )
        self.assertIn("PORT expected int, got 'eighty'", report.format())

    def test_accepted_type_values(self) -> None:
        example = "N=0 # type: int\nB=0 # type: bool\nU=x # type: url"
        for n, b, u in [("-5", "YES", "postgres://db:5432/app"), ("+7", "off", "http://localhost")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(example, {"N": n, "B": b, "U": u}).ok)

    def test_findings_are_sorted_and_deterministic(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "AAA": "2", "DB_PASSWORD": "hunter2", "SITE_URL": "https://a.b"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.kind, f.key) for f in first.findings],
            [
                (MISSING, "APP_NAME"),
                (MISSING, "GREETING"),
                (MISSING, "SESSION_TOKEN"),
                (EXTRA, "AAA"),
                (EXTRA, "ZED"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "PRIVATE_KEY_PEM", "AUTH_HEADER"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ["PORT", "MONKEY", "KEYBOARD_LAYOUT", "AUTHOR"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_secret_annotated_value_is_masked_on_type_mismatch(self) -> None:
        raw = " hunter2 "
        report = check_env_contract("OPAQUE=x # type: secret\nPIN=0 # type: int", {"OPAQUE": raw, "PIN": "abc"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(TYPE_MISMATCH, "OPAQUE"), (TYPE_MISMATCH, "PIN")])
        self.assertEqual(report.findings[0].message, f"OPAQUE expected secret, got {MASK}")
        self.assertIn("'abc'", report.findings[1].message)
        self.assertNotIn("hunter2", report.format())
        self.assertNotIn("hunter2", repr(report))

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "hunter2"
        report = check_env_contract("API_KEY_ID=1 # type: int", {"API_KEY_ID": raw})
        (finding,) = report.findings
        self.assertEqual(finding.kind, TYPE_MISMATCH)
        self.assertIn(MASK, finding.message)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_sensitive_extra_key_value_is_masked(self) -> None:
        raw = "tok_" + "abcd" * 5
        report = check_env_contract(EXAMPLE, dict(VALID, STRIPE_TOKEN=raw))
        (finding,) = report.findings
        self.assertEqual((finding.kind, finding.key), (EXTRA, "STRIPE_TOKEN"))
        self.assertIn(MASK, finding.message)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_valid_secrets_never_appear_in_output(self) -> None:
        candidate = dict(VALID, PORT="bad", EXTRA_NAME="ok")
        report = check_env_contract(EXAMPLE, candidate)
        output = report.format() + repr(report)
        for key in ("DB_PASSWORD", "SESSION_TOKEN"):
            self.assertNotIn(candidate[key], output)


if __name__ == "__main__":
    unittest.main()
