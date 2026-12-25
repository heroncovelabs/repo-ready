import unittest

from repo_ready.env_contract_checker_d24e1_324 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
PORT=8080  # type: int
DEBUG=false # type: bool
export API_URL="https://api.example.com/v1#frag"  # type: url
SESSION_SIGNER='changeme'  # type: secret
DB_PASSWORD=  # type: str
GREETING="hello \\"world\\""
LOG_LEVEL=info  # type: str, optional
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "true",
    "API_URL": "https://api.internal:8443/",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hi",
}


class TestParse(unittest.TestCase):
    def test_parses_types_quotes_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "API_URL", "SESSION_SIGNER", "DB_PASSWORD", "GREETING", "LOG_LEVEL"],
        )
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, "8080", 2))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].default, "https://api.example.com/v1#frag")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].default, "changeme")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].default, "")
        self.assertEqual(specs["GREETING"].default, 'hello "world"')
        self.assertEqual(specs["GREETING"].type, "str")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_unquoted_hash_starts_comment_only_at_value_start_or_after_space(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "a#b")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("PATTERN='a\\n#b'  # type: str\n")
        self.assertEqual(specs["PATTERN"].default, "a\\n#b")

    def test_malformed_input_raises(self) -> None:
        cases = {
            "NOEQUALS\n": "line 1: expected KEY=VALUE",
            "1BAD=x\n": "expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key A",
            "A=1 # type: float\n": "unknown type 'float'",
            'A="open\n': "unterminated",
            'A="x" junk\n': "unexpected text",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_default_is_hidden_from_repr(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2 # type: secret\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_key_may_be_absent_or_empty(self) -> None:
        specs = parse_env_example("RETRIES= # type: int, optional\n")
        self.assertTrue(check_env_contract(specs, {}).ok)
        self.assertTrue(check_env_contract(specs, {"RETRIES": ""}).ok)
        self.assertFalse(check_env_contract(specs, {"RETRIES": "many"}).ok)

    def test_missing_and_extra_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["DEBUG"]
        candidate["UNDOCUMENTED"] = "x"
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [("missing", "DEBUG"), ("missing", "PORT"), ("extra", "UNDOCUMENTED")],
        )
        self.assertFalse(report.ok)

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", API_URL="not a url")
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [str(d) for d in report.diagnostics],
            [
                "type: API_URL expected url, got 'not a url'",
                "type: DEBUG expected bool, got 'maybe'",
                "type: PORT expected int, got 'eighty'",
            ],
        )

    def test_type_acceptance(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for value in ("0", "-12", "+7"):
            self.assertTrue(check_env_contract(specs, {"N": value, "B": "on", "U": "redis://h:6379"}).ok)
        for value in ("YES", "Off", "1", "False"):
            self.assertTrue(check_env_contract(specs, {"N": "1", "B": value, "U": "http://h"}).ok)
        for value in ("http://", "example.com", "://host"):
            report = check_env_contract(specs, {"N": "1", "B": "no", "U": value})
            self.assertEqual([d.key for d in report.diagnostics], ["U"])

    def test_empty_required_secret_is_type_error(self) -> None:
        report = check_env_contract(self.specs, dict(VALID, SESSION_SIGNER=""))
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [("type", "SESSION_SIGNER")])

    def test_non_string_value_raises(self) -> None:
        with self.assertRaisesRegex(TypeError, "PORT must be str, not int"):
            check_env_contract(self.specs, dict(VALID, PORT=8080))

    def test_output_is_deterministic(self) -> None:
        candidate = {"Z_EXTRA": "1", "A_EXTRA": "2", "PORT": "x"}
        first = check_env_contract(self.specs, candidate).format()
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items())))).format()
        self.assertEqual(first, second)


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY", "KEYBOARD_LAYOUT", "TOKENIZER"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "sk-" + "abcd" * 6
        specs = parse_env_example("SIGNING_SEED=x # type: secret\n")
        report = check_env_contract(specs, {"SIGNING_SEED": raw, "OTHER": raw})
        self.assertTrue(check_env_contract(specs, {"SIGNING_SEED": raw}).ok)
        self.assertNotIn(raw, report.format())

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD=1 # type: int\nAUTH_URL=x # type: url\n")
        report = check_env_contract(specs, {"DB_PASSWORD": raw, "AUTH_URL": raw})
        output = report.format() + repr(report)
        self.assertNotIn(raw, output)
        self.assertEqual(
            [d.message for d in report.diagnostics],
            [f"AUTH_URL expected url, got {MASK}", f"DB_PASSWORD expected int, got {MASK}"],
        )

    def test_extra_and_missing_diagnostics_never_include_values(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("NEEDED=1\n")
        report = check_env_contract(specs, {"STRAY_VALUE": raw, "MY_TOKEN": raw})
        self.assertEqual(len(report.diagnostics), 3)
        self.assertNotIn(raw, report.format() + repr(report))


if __name__ == "__main__":
    unittest.main()
