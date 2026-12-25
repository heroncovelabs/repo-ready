import unittest

from repo_ready.env_contract_checker_d25o5_181 import (
    MASK,
    ContractFinding,
    EnvVarSpec,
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
SITE_URL='https://example.com/#top'  # type: url
DB_PASSWORD=changeme  # type: secret
API_TOKEN=
SIGNING=xyz  # type: secret
LOG_LEVEL=info # optional

# trailing comment
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "True",
    "SITE_URL": "https://prod.example.com",
    "DB_PASSWORD": "hunter2",
    "API_TOKEN": "tok-hunter2",
    "SIGNING": "s3cr3t-value",
}


class ParseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "DB_PASSWORD", "API_TOKEN", "SIGNING", "LOG_LEVEL"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["SITE_URL"], "url")
        self.assertEqual(types["DB_PASSWORD"], "secret")

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["SITE_URL"].default, "https://example.com/#top")
        self.assertEqual(self.specs["PORT"].default, "8000")
        self.assertEqual(self.specs["API_TOKEN"].default, "")
        self.assertEqual(self.specs["LOG_LEVEL"].default, "info")

    def test_unquoted_hash_only_starts_comment_after_whitespace(self) -> None:
        specs = parse_env_example("LINK=http://x/#frag  # type: url\nEMPTY= # optional\n")
        self.assertEqual(specs["LINK"].default, "http://x/#frag")
        self.assertEqual(specs["LINK"].type, "url")
        self.assertEqual(specs["EMPTY"].default, "")
        self.assertFalse(specs["EMPTY"].required)

    def test_required_and_optional(self) -> None:
        self.assertTrue(self.specs["APP_NAME"].required)
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertFalse(parse_env_example("N=1  # type: int, optional\n")["N"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_invalid_inputs_raise(self) -> None:
        for text in (
            "NOVALUE\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            'A="open\n',
            'A="x" trailing\n',
            "A=1  # type: float\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_default_hidden_from_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["DB_PASSWORD"]))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_findings([]), "OK")

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [("APP_NAME", "missing"), ("PORT", "missing")],
        )

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZED="1", ALPHA="2")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [("ALPHA", "extra"), ("ZED", "extra")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="not a url", SIGNING="  ")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [
                ("DEBUG", "type_mismatch"),
                ("PORT", "type_mismatch"),
                ("SIGNING", "type_mismatch"),
                ("SITE_URL", "type_mismatch"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", str(findings[1]))

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-42", "B": "off", "U": "postgres://db:5432/app"},
            {"N": "+7", "B": "YES", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_findings_are_deterministic(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "DEBUG": "nope"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_TOKEN", "AWS_SECRET_ACCESS_KEY", "stripe_api_key"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "   "
        specs = {"SIGNING": EnvVarSpec("SIGNING", type="secret")}
        findings = check_env_contract(specs, {"SIGNING": raw})
        self.assertEqual(str(findings[0]), f"type_mismatch: SIGNING: expected secret, got {MASK}")
        self.assertNotIn(repr(raw), format_findings(findings) + repr(findings))

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("API_KEY=  # type: int\nDB_PASSWORD_URL=  # type: url\n")
        env = {"API_KEY": raw, "DB_PASSWORD_URL": raw, "EXTRA_PASSWORD": raw}
        findings = check_env_contract(specs, env)
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [
                ("API_KEY", "type_mismatch"),
                ("DB_PASSWORD_URL", "type_mismatch"),
                ("EXTRA_PASSWORD", "extra"),
            ],
        )
        self.assertEqual(str(findings[0]), f"type_mismatch: API_KEY: expected int, got {MASK}")
        self.assertNotIn(raw, format_findings(findings) + repr(findings))

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("SERVICE_URL=  # type: url\n")
        findings = check_env_contract(specs, {"SERVICE_URL": "nope"})
        self.assertEqual(str(findings[0]), "type_mismatch: SERVICE_URL: expected url, got 'nope'")

    def test_values_never_in_missing_or_extra_messages(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(f"DB_PASSWORD={raw}  # type: secret\n")
        findings = check_env_contract(specs, {"OTHER_TOKEN": raw})
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [("DB_PASSWORD", "missing"), ("OTHER_TOKEN", "extra")],
        )
        self.assertNotIn(raw, format_findings(findings))
        self.assertNotIn(raw, repr(findings) + repr(specs))

    def test_finding_str(self) -> None:
        finding = ContractFinding("PORT", "missing", "required int variable is not set")
        self.assertEqual(str(finding), "missing: PORT: required int variable is not set")


if __name__ == "__main__":
    unittest.main()
