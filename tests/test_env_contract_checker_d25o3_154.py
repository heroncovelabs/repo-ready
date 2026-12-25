import unittest

from repo_ready.env_contract_checker_d25o3_154 import (
    MASK,
    ContractIssue,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_key,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # not a comment"
PORT=8080  # type: int
DEBUG=false # type: bool, optional
SITE_URL='https://example.com'  # type: url
SESSION_SIGNING=changeme  # type: secret
DB_PASSWORD=
GREETING=hello world # free-form text

"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "True",
    "SITE_URL": "https://example.org/path",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hi",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SIGNING", "DB_PASSWORD", "GREETING"],
        )

    def test_quoted_values_and_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo # not a comment")
        self.assertEqual(self.specs["SITE_URL"].example, "https://example.com")
        self.assertEqual(self.specs["GREETING"].example, "hello world")
        self.assertEqual(self.specs["DB_PASSWORD"].example, "")

    def test_escapes_in_double_quotes_only(self) -> None:
        specs = parse_env_example('A="say \\"hi\\""\nB=\'C:\\\\dir\'\n')
        self.assertEqual(specs["A"].example, 'say "hi"')
        self.assertEqual(specs["B"].example, "C:\\\\dir")

    def test_type_annotations(self) -> None:
        types = {key: spec.type for key, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "SITE_URL": "url",
                "SESSION_SIGNING": "secret",
                "DB_PASSWORD": "str",
                "GREETING": "str",
            },
        )

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_spec_records_line(self) -> None:
        self.assertEqual(self.specs["PORT"], EnvVarSpec("PORT", "8080", "int", True, 3))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5  # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_lines_rejected_without_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: expected KEY=VALUE"):
            parse_env_example("not an entry\n")
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))
        with self.assertRaisesRegex(ValueError, "unexpected text after quoted value"):
            parse_env_example('A="x" y\n')


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "APP_NAME")}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            report.issues,
            (
                ContractIssue("missing", "APP_NAME", "required key 'APP_NAME' is missing"),
                ContractIssue("missing", "PORT", "required key 'PORT' is missing"),
            ),
        )

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "ZETA": "1", "ALPHA": "2"})
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("extra", "ALPHA"), ("extra", "ZETA")])
        self.assertIn("not documented in .env.example", report.issues[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {**VALID, "PORT": "eighty", "DEBUG": "maybe", "SITE_URL": "example.com"}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [issue.message for issue in report.issues],
            [
                "key 'DEBUG' expected bool, got 'maybe'",
                "key 'PORT' expected int, got 'eighty'",
                "key 'SITE_URL' expected url, got 'example.com'",
            ],
        )

    def test_type_checks_accept_valid_forms(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for candidate in ({"N": "-42", "B": "off", "U": "postgres://db:5432/app"},
                          {"N": " 7 ", "B": "YES", "U": "http://localhost"}):
            self.assertTrue(check_env_contract(specs, candidate).ok, candidate)

    def test_deterministic_ordering(self) -> None:
        candidate = {"EXTRA": "1", "PORT": "x", **{k: v for k, v in VALID.items() if k not in ("PORT", "GREETING")}}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual([i.kind for i in first.issues], ["missing", "extra", "type_mismatch"])
        self.assertEqual(
            first.format().splitlines(),
            [
                "missing: required key 'GREETING' is missing",
                "extra: key 'EXTRA' is not documented in .env.example",
                "type_mismatch: key 'PORT' expected int, got 'x'",
            ],
        )


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH", "PRIVATE_PEM"):
            self.assertTrue(is_sensitive_key(key), key)
        for key in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DEBUG"):
            self.assertFalse(is_sensitive_key(key), key)

    def test_secret_annotated_value_masked(self) -> None:
        specs = parse_env_example("SIGNING=x  # type: secret\nPORT=1  # type: int\n")
        self.assertTrue(specs["SIGNING"].sensitive)
        report = check_env_contract(specs, {"SIGNING": "", "PORT": "1"})
        self.assertEqual(report.format(), f"type_mismatch: key 'SIGNING' expected secret, got {MASK}")

    def test_sensitive_named_value_never_appears(self) -> None:
        raw = "hunter2-" + "s3cr3t"
        specs = parse_env_example("API_TOKEN=0  # type: int\nDB_PASSWORD=0  # type: url\n")
        report = check_env_contract(specs, {"API_TOKEN": raw, "DB_PASSWORD": raw})
        self.assertEqual(len(report.issues), 2)
        output = report.format() + repr(report)
        self.assertNotIn(raw, output)
        self.assertEqual(output.count(MASK), 4)

    def test_extra_key_values_not_reported(self) -> None:
        raw = "hunter2"
        report = check_env_contract({}, {"UNDOCUMENTED_SECRET": raw, "OTHER": raw})
        self.assertNotIn(raw, report.format() + repr(report))
