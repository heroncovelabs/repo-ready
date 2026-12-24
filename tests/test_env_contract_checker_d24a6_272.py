import os
import unittest

from repo_ready.env_contract_checker_d24a6_272 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
PORT=8080              # type: int
DEBUG=false            # type: bool, optional
export API_URL="https://api.example.invalid/v1"  # type: url
API_TOKEN=             # type: secret
DB_PASSWORD='changeme'
GREETING="hello # not a comment"
LOG_LEVEL=info
"""

VALID_ENV = {
    "PORT": "9000",
    "DEBUG": "true",
    "API_URL": "https://api.example.invalid/v2",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hi",
    "LOG_LEVEL": "debug",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "API_URL", "API_TOKEN", "DB_PASSWORD", "GREETING", "LOG_LEVEL"],
        )

    def test_type_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertIsNone(specs["LOG_LEVEL"].type)

    def test_values_quotes_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["API_URL"].default, "https://api.example.invalid/v1")
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertEqual(specs["DB_PASSWORD"].default, "changeme")
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(specs["LOG_LEVEL"].default, "info")

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=\'raw \\n\'\n')
        self.assertEqual(specs["A"].default, 'say "hi"\n')
        self.assertEqual(specs["B"].default, "raw \\n")

    def test_hash_starts_comment_only_at_value_start_or_after_space(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: secret\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "a#b")
        self.assertEqual(specs["TAG"].type, "secret")

    def test_required_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["DEBUG"].required)

    def test_line_numbers(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].line, 2)
        self.assertEqual(specs["LOG_LEVEL"].line, 8)

    def test_blank_and_comment_lines_ignored(self) -> None:
        self.assertEqual(parse_env_example("\n# KEY=1\n   \n  # x\n"), {})

    def test_malformed_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nNOT AN ASSIGNMENT\n")
        with self.assertRaises(ValueError):
            parse_env_example("1BAD=1\n")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("A=1 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "after quoted value"):
            parse_env_example('A="x" y\n')

    def test_spec_repr_hides_default(self) -> None:
        specs = parse_env_example("API_TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(specs["API_TOKEN"]))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_accepts_parsed_specs(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(check_env_contract(specs, VALID_ENV), [])

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["LOG_LEVEL"]
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("missing", "LOG_LEVEL"), ("missing", "PORT")],
        )

    def test_extra_undocumented_key(self) -> None:
        env = dict(VALID_ENV, EXTRA_FLAG="1")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            findings,
            [
                EnvFinding(
                    "undocumented",
                    "EXTRA_FLAG",
                    "EXTRA_FLAG: key is not documented in .env.example",
                )
            ],
        )

    def test_type_errors(self) -> None:
        env = dict(
            VALID_ENV,
            PORT="80a",
            DEBUG="maybe",
            API_URL="not a url",
            API_TOKEN="",
        )
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "API_TOKEN"),
                ("type_mismatch", "API_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        messages = {f.key: f.message for f in findings}
        self.assertEqual(messages["PORT"], "PORT: expected int, got '80a'")
        self.assertEqual(messages["DEBUG"], "DEBUG: expected bool, got 'maybe'")
        self.assertEqual(messages["API_URL"], "API_URL: expected url, got 'not a url'")

    def test_accepted_type_values(self) -> None:
        contract = "N=1 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for n, b, u in [("-5", "ON", "postgres://db:5432/app"), ("+0", "No", "http://h")]:
            self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": u}), [])
        for bad_url in ["example.invalid", "http://", "://host", "http://[::1"]:
            findings = check_env_contract(contract, {"N": "1", "B": "1", "U": bad_url})
            self.assertEqual([f.key for f in findings], ["U"], bad_url)

    def test_findings_are_sorted_and_deterministic(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([f.key for f in first], sorted(f.key for f in first))

    def test_works_with_os_environ_style_mapping(self) -> None:
        findings = check_env_contract("PATH=/usr/bin\n", {"PATH": os.defpath})
        self.assertEqual(findings, [])


class MaskingTest(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        findings = check_env_contract("SESSION=x # type: secret\n", {"SESSION": ""})
        self.assertEqual(findings[0].message, f"SESSION: expected secret, got {MASK}")
        self.assertEqual(check_env_contract("SESSION=x # type: secret\n", {"SESSION": "hunter2"}), [])

    def test_sensitive_named_value_is_masked_on_type_error(self) -> None:
        raw = "hunter2-not-an-int"
        findings = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(len(findings), 1)
        self.assertIn(MASK, findings[0].message)
        self.assertNotIn(raw, findings[0].message)
        self.assertNotIn(raw, format_findings(findings))

    def test_undocumented_secret_value_never_appears(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        env = dict(VALID_ENV, AWS_ACCESS_KEY_ID=raw, STRAY="visible?")
        findings = check_env_contract(EXAMPLE, env)
        report = format_findings(findings) + repr(findings)
        self.assertIn("AWS_ACCESS_KEY_ID", report)
        self.assertNotIn(raw, report)
        self.assertNotIn("visible?", report)

    def test_no_raw_secret_in_full_report(self) -> None:
        secrets = {
            "API_TOKEN": "hunter2",
            "DB_PASSWORD": "hunter3",
            "API_URL": "hunter4",
        }
        contract = EXAMPLE + "SIGNING_KEY=1 # type: int\n"
        env = dict(VALID_ENV, **secrets, SIGNING_KEY="hunter5", PRIVATE_KEY="hunter6")
        report = format_findings(check_env_contract(contract, env))
        for raw in ("hunter2", "hunter3", "hunter5", "hunter6"):
            self.assertNotIn(raw, report)
        # API_URL is neither secret-annotated nor sensitive-named, so it is shown.
        self.assertIn("'hunter4'", report)

    def test_format_findings_lines(self) -> None:
        findings = check_env_contract("A=1 # type: int\nB=1\n", {"A": "x", "C": "y"})
        self.assertEqual(
            format_findings(findings),
            "type_mismatch: A: expected int, got 'x'\n"
            "missing: B: required key is missing\n"
            "undocumented: C: key is not documented in .env.example",
        )

    def test_is_sensitive_name(self) -> None:
        for name in ["API_KEY", "github_token", "DB_PASSWORD", "CLIENT_SECRET", "AUTH"]:
            self.assertTrue(is_sensitive_name(name), name)
        for name in ["PORT", "KEYBOARD_LAYOUT", "DEBUG", "API_URL"]:
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
