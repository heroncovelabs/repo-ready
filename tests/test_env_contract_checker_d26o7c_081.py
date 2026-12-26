import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from repo_ready.env_contract_checker_d26o7c_081 import (
    EnvContractParseError,
    check_env_contract,
    load_env_example,
    parse_env_example,
    validate_env,
)

class TestParseEnvExample(unittest.TestCase):
    def test_comments_quotes_and_annotations(self) -> None:
        contract = parse_env_example(
            "\ufeff# Example configuration\r\n"
            "\r\n"
            'export PORT = "8080" # type: int\r\n'
            "ENABLED='yes' # type: BOOL # accepted forms are documented\r\n"
            'ENDPOINT="https://example.org/#part" # type: url\r\n'
            "OPAQUE='abc # type: int' # type: secret\r\n"
            "LABEL='  keep  spaces  ' # ordinary comment\r\n"
            'ESCAPED="first\\nsecond \\"word\\"" \r\n'
            "SINGLE='it\\'s \\n literal'\r\n"
            "FRAGMENT=page#section # ordinary comment\r\n"
            "EMPTY= # ordinary comment\r\n"
        )
        self.assertEqual(
            {key: spec.value_type for key, spec in contract.items()},
            {
                "PORT": "int",
                "ENABLED": "bool",
                "ENDPOINT": "url",
                "OPAQUE": "secret",
                "LABEL": "str",
                "ESCAPED": "str",
                "SINGLE": "str",
                "FRAGMENT": "str",
                "EMPTY": "str",
            },
        )
        self.assertEqual(contract["PORT"].example_value, "8080")
        self.assertEqual(contract["ENDPOINT"].example_value, "https://example.org/#part")
        self.assertEqual(contract["OPAQUE"].example_value, "abc # type: int")
        self.assertEqual(contract["LABEL"].example_value, "  keep  spaces  ")
        self.assertEqual(contract["ESCAPED"].example_value, 'first\nsecond "word"')
        self.assertEqual(contract["SINGLE"].example_value, "it's \\n literal")
        self.assertEqual(contract["FRAGMENT"].example_value, "page#section")
        self.assertEqual(contract["EMPTY"].example_value, "")

    def test_load_example_from_path(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".env.example"
            path.write_text("COUNT=2 # type: int\n", encoding="utf-8-sig")
            contract = load_env_example(path)
            self.assertEqual(contract["COUNT"].value_type, "int")
            self.assertEqual(validate_env(contract, {"COUNT": "3"}), [])

    def test_malformed_input_reports_only_line_and_reason(self) -> None:
        examples = (
            ("OPAQUE='do-not-echo # type: secret", "malformed quoted value"),
            ("OPAQUE=do-not-echo # type: nonsense", "invalid type annotation"),
            ("INVALID NAME=do-not-echo", "expected NAME=value"),
            ("API_TOKEN=do-not-echo\nAPI_TOKEN=also-private", "duplicate variable"),
            ('OPAQUE="do-not-echo" trailing text', "malformed quoted value"),
        )
        for text, reason in examples:
            with self.subTest(reason=reason):
                with self.assertRaises(EnvContractParseError) as caught:
                    parse_env_example("# heading\n" + text)
                line = 3 if reason == "duplicate variable" else 2
                self.assertEqual(str(caught.exception), f"line {line}: {reason}")

class TestValidateEnv(unittest.TestCase):
    def test_valid_config_uses_runtime_values_not_example_defaults(self) -> None:
        example = (
            "PORT=8000 # type: int\n"
            "DEBUG=false # type: bool\n"
            'SERVICE_URL="https://example.org/" # type: url\n'
            "SESSION=placeholder # type: secret\n"
            "LABEL=example\n"
        )
        candidate = {
            "PORT": "+9000",
            "DEBUG": "ON",
            "SERVICE_URL": "redis://cache.example.org:6379/0",
            "SESSION": "runtime-only",
            "LABEL": "",
        }
        self.assertEqual(check_env_contract(example, candidate), [])
        self.assertEqual(check_env_contract("# empty contract\n", {}), [])

    def test_missing_and_extra_keys_are_reported_in_key_order(self) -> None:
        contract = parse_env_example("Z_REQUIRED=default\nA_REQUIRED=\n")
        candidate = {"Y_EXTRA": "unused", "B_EXTRA": "unused"}
        issues = validate_env(contract, candidate)
        self.assertEqual(
            [(issue.key, issue.code) for issue in issues],
            [
                ("A_REQUIRED", "missing"),
                ("B_EXTRA", "extra"),
                ("Y_EXTRA", "extra"),
                ("Z_REQUIRED", "missing"),
            ],
        )
        self.assertEqual(issues, validate_env(contract, dict(reversed(list(candidate.items())))))

    def test_type_mismatches_name_the_expected_type_without_echoing_values(self) -> None:
        example = (
            "WORKERS=1 # type: int\n"
            "RUN=false # type: bool\n"
            "SERVICE_URL=https://example.org # type: url\n"
            "OPAQUE=example-only # type: secret\n"
        )
        issues = check_env_contract(
            example,
            {
                "WORKERS": "one-point-five",
                "RUN": "occasionally",
                "SERVICE_URL": "//relative-host/path",
                "OPAQUE": " \t ",
            },
        )
        self.assertEqual(
            [(issue.key, issue.code, issue.expected_type) for issue in issues],
            [
                ("OPAQUE", "type_mismatch", "secret"),
                ("RUN", "type_mismatch", "bool"),
                ("SERVICE_URL", "type_mismatch", "url"),
                ("WORKERS", "type_mismatch", "int"),
            ],
        )
        rendered = "\n".join(map(str, issues))
        self.assertIn("OPAQUE: expected secret (value: ***)", rendered)
        for value in ("example-only", "one-point-five", "occasionally", "//relative-host/path"):
            self.assertNotIn(value, rendered)

    def test_integer_boolean_and_url_validation(self) -> None:
        cases = (
            ("int", ("0", "-12", "+7"), ("", "1.2", "1_000", " 7", "１２")),
            ("bool", ("True", "no", "OFF", "1", "0"), ("", "2", "sometimes")),
            (
                "url",
                ("https://example.org/path#fragment", "http://[::1]:8000/"),
                ("example.org", "https:///missing", "https://example.org:70000",
                 "https://[::1", "https://exa mple.org", "https://example.org/\n"),
            ),
        )
        for value_type, valid, invalid in cases:
            contract = parse_env_example(f"VALUE= # type: {value_type}")
            for value in valid:
                with self.subTest(value_type=value_type, value=value):
                    self.assertEqual(validate_env(contract, {"VALUE": value}), [])
            for value in invalid:
                with self.subTest(value_type=value_type, value=value):
                    issues = validate_env(contract, {"VALUE": value})
                    self.assertEqual([issue.code for issue in issues], ["type_mismatch"])

    def test_secrets_stay_out_of_structured_and_rendered_diagnostics(self) -> None:
        contract = parse_env_example(
            "SESSION=example-private-session # type: secret\n"
            "API_TOKEN=example-private-token # type: int\n"
            "DB_PASSWORD=example-private-password\n"
        )
        issues = validate_env(
            contract,
            {
                "SESSION": "runtime-private-session",
                "API_TOKEN": "runtime-private-token",
                "clientSecret": "runtime-private-extra",
            },
        )
        self.assertEqual(
            [(issue.key, issue.code, issue.masked) for issue in issues],
            [
                ("API_TOKEN", "type_mismatch", True),
                ("DB_PASSWORD", "missing", False),
                ("clientSecret", "extra", True),
            ],
        )
        self.assertEqual(sum("***" in issue.message for issue in issues), 2)
        diagnostic = repr((contract, issues, [asdict(issue) for issue in issues]))
        diagnostic += "\n".join(map(str, issues))
        self.assertNotIn("example-private", diagnostic)
        self.assertNotIn("runtime-private", diagnostic)

    def test_invalid_runtime_name_is_not_echoed(self) -> None:
        issues = check_env_contract("", {"TOKEN=pasted-private-data": "unused"})
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, "extra")
        self.assertIsNone(issues[0].key)
        self.assertNotIn("pasted-private-data", repr(issues) + str(issues[0]))

if __name__ == "__main__":
    unittest.main()
