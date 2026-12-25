import textwrap
import unittest

from repo_ready.env_contract_checker_d25o4_142 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    checkEnvContract,
    isSensitiveName,
    maskValue,
    parseEnvExample,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="demo app"  # the display name

    export PORT=8080  # type: int
    DEBUG=false # type: bool, optional
    DATABASE_URL='postgres://localhost/db'  # type: url
    SESSION_SIGNING=changeme  # type: secret
    DB_PASSWORD=example
    GREETING=hello#world
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hi",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_values_types_and_required_flags(self) -> None:
        specs = {spec.name: spec for spec in parseEnvExample(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNING", "DB_PASSWORD", "GREETING"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo app", None, True, 2))
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "8080", "int", True, 4))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNING"].type, "secret")
        self.assertEqual(specs["GREETING"].example, "hello#world")

    def test_quoted_values_keep_hashes_and_escapes(self) -> None:
        specs = parseEnvExample('A="x # not a comment"  # type: url\nB="say \\"hi\\""\nC=\'#lit\'\nD=\n')
        self.assertEqual([spec.example for spec in specs], ["x # not a comment", 'say "hi"', "#lit", ""])
        self.assertEqual(specs[0].type, "url")

    def test_type_annotation_is_case_insensitive(self) -> None:
        (spec,) = parseEnvExample("RETRIES=3 # Type: INT\n")
        self.assertEqual(spec.type, "int")

    def test_rejects_malformed_input_without_leaking_values(self) -> None:
        cases = {
            "NO_EQUALS hunter2": "expected KEY=value",
            "1BAD=hunter2": "expected KEY=value",
            "A=1\nA=2": "duplicate key",
            'A="hunter2': "unterminated",
            "A='hunter2": "unterminated",
            'A="x" hunter2': "unexpected text",
            "A=hunter2 # type: float": "unknown type",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, expected) as ctx:
                    parseEnvExample(text)
                self.assertNotIn("hunter2", str(ctx.exception))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = checkEnvContract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract satisfied")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertTrue(checkEnvContract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(checkEnvContract(parseEnvExample(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = checkEnvContract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        report = checkEnvContract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", SESSION_SIGNING="")
        report = checkEnvContract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNING"),
            ],
        )
        messages = {f.key: f.message for f in report.findings}
        self.assertIn("expects type int, got 'eighty'", messages["PORT"])
        self.assertIn("expects type bool, got 'maybe'", messages["DEBUG"])

    def test_accepted_type_spellings(self) -> None:
        for port in ("0", "-1", "+42", " 7 "):
            with self.subTest(port=port):
                self.assertTrue(checkEnvContract(EXAMPLE, dict(VALID, PORT=port)).ok)
        for flag in ("TRUE", "no", "1", "Off"):
            with self.subTest(flag=flag):
                self.assertTrue(checkEnvContract(EXAMPLE, dict(VALID, DEBUG=flag)).ok)
        for url in ("https://example.com", "http://localhost:8000/x"):
            with self.subTest(url=url):
                self.assertTrue(checkEnvContract(EXAMPLE, dict(VALID, DATABASE_URL=url)).ok)

    def test_findings_are_sorted_and_deterministic(self) -> None:
        candidate = {"EXTRA_B": "1", "PORT": "x", "EXTRA_A": "2"}
        first = checkEnvContract(EXAMPLE, candidate)
        second = checkEnvContract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [f.kind for f in first.findings],
            [MISSING] * 5 + [EXTRA, EXTRA, TYPE_MISMATCH],
        )

    def test_non_string_candidate_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvContract(EXAMPLE, dict(VALID, PORT=8080))


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "apikey", "GITHUB_TOKEN", "CLIENT_SECRET", "KEY", "SMTP_PWD"):
            with self.subTest(name=name):
                self.assertTrue(isSensitiveName(name))
        for name in ("PORT", "MONKEY_COUNT", "AUTHOR", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(isSensitiveName(name))

    def test_mask_value(self) -> None:
        self.assertEqual(maskValue("hunter2", True), MASK)
        self.assertEqual(maskValue("plain", False), "'plain'")

    def test_secret_annotated_value_is_masked(self) -> None:
        example = "SIGNING=x  # type: secret\nPORT=1 # type: int\n"
        report = checkEnvContract(example, {"SIGNING": "", "PORT": "1"})
        (finding,) = report.findings
        self.assertIn(MASK, finding.message)
        self.assertNotIn("''", finding.message)

    def test_sensitive_named_typed_value_is_masked(self) -> None:
        raw = "sk-" + "live" * 4
        example = "API_TOKEN=x  # type: int\nAUTH_URL=x # type: url\n"
        report = checkEnvContract(example, {"API_TOKEN": raw, "AUTH_URL": raw})
        self.assertEqual(len(report.findings), 2)
        for finding in report.findings:
            self.assertIn(MASK, finding.message)
            self.assertNotIn(raw, finding.message)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_raw_values_never_appear_in_any_diagnostic(self) -> None:
        raw = "hunter2"
        candidate = dict(VALID, DB_PASSWORD=raw, SESSION_SIGNING=raw, EXTRA_SECRET=raw, PORT="nope")
        del candidate["APP_NAME"]
        report = checkEnvContract(EXAMPLE, candidate)
        self.assertEqual({f.kind for f in report.findings}, {MISSING, EXTRA, TYPE_MISMATCH})
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))


if __name__ == "__main__":
    unittest.main()
