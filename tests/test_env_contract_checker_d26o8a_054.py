import unittest

from repo_ready.env_contract_checker_d26o8a_054 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleError,
    EnvSpec,
    check_env_contract,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo # not a comment"
PORT=8080            # type: int
DEBUG=false          # type: bool optional
SERVICE_URL='https://example.test/api'  # type: url
SESSION_KEY=         # type: secret
DB_PASSWORD=changeme
TIMEOUT=30 # seconds, type: int
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "SERVICE_URL": "http://localhost:8000",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "hunter2",
    "TIMEOUT": "15",
}


class TestParse(unittest.TestCase):
    def test_parses_values_types_and_required(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SESSION_KEY", "DB_PASSWORD", "TIMEOUT"],
        )
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", "string", True, "demo # not a comment", 2))
        self.assertEqual(specs["PORT"], EnvSpec("PORT", "int", True, "8080", 3))
        self.assertEqual(specs["DEBUG"], EnvSpec("DEBUG", "bool", False, "false", 4))
        self.assertEqual(specs["SERVICE_URL"].default, "https://example.test/api")
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual(specs["SESSION_KEY"].type, "secret")
        self.assertEqual(specs["SESSION_KEY"].default, "")
        self.assertEqual(specs["DB_PASSWORD"].type, "string")
        self.assertEqual(specs["TIMEOUT"].type, "int")

    def test_secret_property(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertTrue(specs["SESSION_KEY"].secret)
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_double_quote_escapes(self) -> None:
        (spec,) = parse_env_example('GREETING="say \\"hi\\" \\\\ bye"  # type: string')
        self.assertEqual(spec.default, 'say "hi" \\ bye')

    def test_hash_without_space_is_part_of_unquoted_value(self) -> None:
        (spec,) = parse_env_example("COLOR=#fff")
        self.assertEqual(spec.default, "#fff")

    def test_blank_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example("\n# just a comment\n   \n"), ())

    def test_errors_cite_line_not_content(self) -> None:
        cases = {
            "A=1\nnot a pair hunter2": "line 2",
            "A=1\nA=2": "line 2: duplicate key A",
            "A=1 # type: float": "line 1: unknown type 'float'",
            'A="hunter2': "line 1: unterminated",
            'A="x" hunter2': "line 1: unexpected text",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(MISSING_KEY, "PORT")])

    def test_missing_optional_key_is_allowed(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_extra_undocumented_key(self) -> None:
        candidate = dict(VALID, EXTRA_FLAG="1")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(EXTRA_KEY, "EXTRA_FLAG")])

    def test_type_errors(self) -> None:
        cases = {
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SERVICE_URL": "not-a-url",
            "TIMEOUT": "1.5",
        }
        for key, bad in cases.items():
            with self.subTest(key=key):
                report = check_env_contract(EXAMPLE, dict(VALID, **{key: bad}))
                (finding,) = report.findings
                self.assertEqual((finding.kind, finding.key), (TYPE_MISMATCH, key))
                self.assertIn(repr(bad), finding.message)

    def test_type_accepts_valid_variants(self) -> None:
        for value in ("-3", "+7", "0"):
            self.assertTrue(check_env_contract("N=1 # type: int", {"N": value}).ok)
        for value in ("yes", "No", "on", "OFF", "1", "0"):
            self.assertTrue(check_env_contract("B=1 # type: bool", {"B": value}).ok)

    def test_findings_sorted_deterministically(self) -> None:
        candidate = dict(VALID, ZED="1", ALPHA="2", PORT="x")
        del candidate["TIMEOUT"]
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (MISSING_KEY, "APP_NAME"),
                (MISSING_KEY, "TIMEOUT"),
                (TYPE_MISMATCH, "PORT"),
                (EXTRA_KEY, "ALPHA"),
                (EXTRA_KEY, "ZED"),
            ],
        )
        self.assertEqual(report, check_env_contract(EXAMPLE, dict(reversed(candidate.items()))))


class TestMasking(unittest.TestCase):
    def test_empty_secret_is_masked_type_error(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, SESSION_KEY=""))
        (finding,) = report.findings
        self.assertEqual(finding.kind, TYPE_MISMATCH)
        self.assertEqual(finding.message, f"expected secret, got {MASK}")

    def test_sensitive_name_masks_type_error(self) -> None:
        raw = "sk_" + "live" + "_hunter2"
        report = check_env_contract("API_TOKEN_TTL=60 # type: int", {"API_TOKEN_TTL": raw})
        (finding,) = report.findings
        self.assertIn(MASK, finding.message)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_extra_key_values_never_rendered(self) -> None:
        raw = "hunter2-extra"
        report = check_env_contract(EXAMPLE, dict(VALID, GITHUB_TOKEN=raw, NOTE=raw))
        self.assertEqual({f.key for f in report.findings}, {"GITHUB_TOKEN", "NOTE"})
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_no_raw_secret_in_any_output(self) -> None:
        raw = "hunter2"
        candidate = {
            "PORT": "x",
            "SESSION_KEY": "",
            "DB_PASSWORD": raw,
            "STRIPE_SECRET": raw,
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_is_sensitive(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "APIKEY", "GH_TOKEN", "AWS_SECRET", "OAUTH_CLIENT"):
            self.assertTrue(is_sensitive(name), name)
        for name in ("PORT", "DEBUG", "SERVICE_URL"):
            self.assertFalse(is_sensitive(name), name)


if __name__ == "__main__":
    unittest.main()
