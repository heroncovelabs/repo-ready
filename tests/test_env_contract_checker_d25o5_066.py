import unittest
from unittest import mock

from repo_ready.env_contract_checker_d25o5_066 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # not a comment"
PORT=8080  # type: int
DEBUG='false' # type: bool
DATABASE_URL=postgres://localhost/db # type: url
SESSION_SIGNER=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # type: str, optional

"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}

    def test_keys_in_file_order_skip_comments_and_blanks(self) -> None:
        keys = [entry.key for entry in parse_env_example(EXAMPLE)]
        self.assertEqual(
            keys,
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_quoted_values_keep_hash_and_strip_quotes(self) -> None:
        self.assertEqual(self.entries["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(self.entries["DEBUG"].default, "false")

    def test_unquoted_value_ends_at_comment(self) -> None:
        self.assertEqual(self.entries["PORT"].default, "8080")
        self.assertEqual(self.entries["DB_PASSWORD"].default, "")

    def test_type_annotations(self) -> None:
        types = {key: entry.type for key, entry in self.entries.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SESSION_SIGNER": "secret",
                "DB_PASSWORD": "str",
                "LOG_LEVEL": "str",
            },
        )

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.entries["LOG_LEVEL"].required)
        self.assertTrue(self.entries["PORT"].required)
        self.assertEqual(self.entries["PORT"].line, 3)

    def test_url_with_hash_fragment_is_kept(self) -> None:
        (entry,) = parse_env_example("HOME_URL=https://x.test/#top # type: url")
        self.assertEqual(entry.default, "https://x.test/#top")
        self.assertEqual(entry.type, "url")

    def test_default_is_not_in_repr(self) -> None:
        (entry,) = parse_env_example("SESSION_SIGNER=hunter2 # type: secret")
        self.assertNotIn("hunter2", repr(entry))

    def test_malformed_lines_raise_without_echoing_value(self) -> None:
        cases = [
            "NO_EQUALS_SIGN",
            "1BAD=value",
            'QUOTED="hunter2',
            "QUOTED='hunter2' trailing",
            "PORT=1 # type: float",
            "A=1\nA=2",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.entries, VALID), [])
        self.assertEqual(format_report([]), "")

    def test_optional_key_may_be_present(self) -> None:
        self.assertEqual(check_env_contract(self.entries, {**VALID, "LOG_LEVEL": "debug"}), [])

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "APP_NAME")}
        findings = check_env_contract(self.entries, candidate)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        findings = check_env_contract(self.entries, {**VALID, "ZETA": "1", "ALPHA": "plain"})
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertIn("'plain'", findings[0].message)

    def test_extra_keys_can_be_ignored(self) -> None:
        self.assertEqual(check_env_contract(self.entries, {**VALID, "PATH": "/bin"}, report_extra=False), [])

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
            "SESSION_SIGNER": "",
        }
        findings = check_env_contract(self.entries, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
            ],
        )
        by_key = {f.key: f.message for f in findings}
        self.assertEqual(by_key["PORT"], "PORT: expected int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        entries = [EnvEntry("N", "int"), EnvEntry("B", "bool"), EnvEntry("U", "url")]
        for n, b, u in [("-3", "TRUE", "redis://cache:6379"), ("+7", "off", "http://h")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(entries, {"N": n, "B": b, "U": u}), [])

    def test_findings_sorted_by_kind_then_key_regardless_of_order(self) -> None:
        candidate = {"ZZ": "1", **{k: v for k, v in VALID.items() if k != "DEBUG"}, "PORT": "x"}
        first = check_env_contract(self.entries, candidate)
        second = check_env_contract(tuple(reversed(self.entries)), dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual([f.kind for f in first], [MISSING, EXTRA, TYPE_MISMATCH])

    def test_defaults_to_os_environ(self) -> None:
        with mock.patch.dict("os.environ", {"ONLY_KEY": "5"}, clear=True):
            findings = check_env_contract([EnvEntry("ONLY_KEY", "int")])
        self.assertEqual(findings, [])

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract([EnvEntry("PORT", "int")], {"PORT": 80})


class SecretMaskingTests(unittest.TestCase):
    RAW = "hunter2-raw-value"

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OAUTH_CLIENT"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked_on_type_mismatch(self) -> None:
        # A secret-typed key with a non-sensitive name still gets masked.
        entries = parse_env_example("SIGNING_SEED=x # type: secret\nSIGNING_PORT=1 # type: int")
        findings = check_env_contract(entries, {"SIGNING_SEED": "", "SIGNING_PORT": "abc"})
        self.assertEqual(
            format_report(findings),
            "type_mismatch: SIGNING_PORT: expected int, got 'abc'\n"
            f"type_mismatch: SIGNING_SEED: expected secret, got {MASK}",
        )

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        entries = parse_env_example("SERVICE_TOKEN=0 # type: int")
        findings = check_env_contract(entries, {"SERVICE_TOKEN": self.RAW})
        self.assertEqual(findings[0].message, f"SERVICE_TOKEN: expected int, got {MASK}")
        self.assertNotIn(self.RAW, format_report(findings))

    def test_secret_typed_url_mismatch_is_masked(self) -> None:
        entries = [EnvEntry("UPSTREAM", "secret"), EnvEntry("BROKER", "url")]
        findings = check_env_contract(entries, {"UPSTREAM": self.RAW, "BROKER": "nope"})
        self.assertEqual([f.key for f in findings], ["BROKER"])
        self.assertNotIn(self.RAW, format_report(findings))

    def test_extra_sensitive_key_value_is_masked(self) -> None:
        findings = check_env_contract([], {"STRIPE_API_KEY": self.RAW, "REGION": "eu"})
        report = format_report(findings)
        self.assertNotIn(self.RAW, report)
        self.assertIn(f"STRIPE_API_KEY: undocumented key (value {MASK})", report)
        self.assertIn("REGION: undocumented key (value 'eu')", report)

    def test_no_raw_value_anywhere_in_full_report(self) -> None:
        entries = parse_env_example(EXAMPLE)
        candidate = {
            "PORT": "eighty",
            "SESSION_SIGNER": "",
            "DB_PASSWORD": self.RAW,
            "EXTRA_SECRET": self.RAW,
        }
        findings = check_env_contract(entries, candidate)
        for finding in findings:
            self.assertNotIn(self.RAW, finding.message)
            self.assertNotIn(self.RAW, repr(finding))


if __name__ == "__main__":
    unittest.main()
