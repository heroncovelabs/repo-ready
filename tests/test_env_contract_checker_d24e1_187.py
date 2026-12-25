import unittest

from repo_ready.env_contract_checker_d24e1_187 import (
    MASK,
    EnvFinding,
    EnvSpec,
    check_env_contract,
    format_findings,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # plain string
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_SIGNER=changeme # type: secret
API_TOKEN=placeholder
LOG_LEVEL=info # optional

"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "80",
    "DEBUG": "TRUE",
    "DATABASE_URL": "https://db.example.com/x",
    "SESSION_SIGNER": "hunter2",
    "API_TOKEN": "hunter3",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_types_and_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_SIGNER",
                "API_TOKEN",
                "LOG_LEVEL",
            ],
        )
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["API_TOKEN"].type, "str")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_quoted_values_keep_hash_and_escapes(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment" # type: str\n'
            "B='raw \\n value'\n"
            'C="line\\nnext \\"q\\""\n'
            "D=color#fff\n"
            "E=\n"
        )
        self.assertEqual(specs["A"].default, "x # not a comment")
        self.assertEqual(specs["B"].default, "raw \\n value")
        self.assertEqual(specs["C"].default, 'line\nnext "q"')
        self.assertEqual(specs["D"].default, "color#fff")
        self.assertEqual(specs["E"].default, "")

    def test_type_annotation_is_case_insensitive(self) -> None:
        specs = parse_env_example("N=1 # TYPE: Int\n")
        self.assertEqual(specs["N"].type, "int")

    def test_rejects_malformed_input(self) -> None:
        for text, fragment in [
            ("NOT AN ASSIGNMENT\n", "line 1"),
            ("A=1\nA=2\n", "duplicate key A"),
            ("A=1 # type: float\n", "unknown type"),
            ('A="open\n', "unterminated"),
            ('A="x" trailing\n', "unexpected text"),
            ("1A=x\n", "expected KEY=value"),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])
        self.assertEqual(format_findings([]), "env contract OK")

    def test_optional_key_may_be_present(self) -> None:
        candidate = dict(VALID, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["API_TOKEN"]
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            [
                EnvFinding("missing_key", "API_TOKEN", "API_TOKEN: required key is missing"),
                EnvFinding("missing_key", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA_PASSWORD="hunter2")
        findings = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(f.code, f.key) for f in findings],
            [("undocumented_key", "ALPHA_PASSWORD"), ("undocumented_key", "ZETA")],
        )
        self.assertNotIn("hunter2", format_findings(findings))

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="localhost:5432",
            SESSION_SIGNER="",
        )
        findings = check_env_contract(self.specs, candidate)
        self.assertEqual(
            findings,
            [
                EnvFinding("type_mismatch", "DATABASE_URL", "DATABASE_URL: expected url, got 'localhost:5432'"),
                EnvFinding("type_mismatch", "DEBUG", "DEBUG: expected bool, got 'maybe'"),
                EnvFinding("type_mismatch", "PORT", "PORT: expected int, got 'eighty'"),
                EnvFinding("type_mismatch", "SESSION_SIGNER", f"SESSION_SIGNER: expected secret, got {MASK}"),
            ],
        )

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\n")
        for value in ("-3", "+7", "0"):
            self.assertEqual(check_env_contract(specs, {"N": value, "B": "on"}), [])
        for value in ("yes", "No", "1", "OFF"):
            self.assertEqual(check_env_contract(specs, {"N": "1", "B": value}), [])

    def test_non_string_value_is_rejected_without_leaking(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_env_contract(self.specs, dict(VALID, PORT=8080))
        self.assertNotIn("8080", str(ctx.exception))

    def test_output_is_deterministic(self) -> None:
        candidate = {"ZZ": "1", "PORT": "x", "AA": "2"}
        reversed_candidate = dict(reversed(list(candidate.items())))
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            check_env_contract(self.specs, reversed_candidate),
        )


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("API_KEY", "DB_PASSWORD", "GITHUB_TOKEN", "client_secret", "AUTH"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive(key))
        for key in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "DEBUG"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive(key))

    def test_raw_sensitive_values_never_appear(self) -> None:
        specs = parse_env_example(
            "SIGNER=x # type: secret\n"
            "DB_PASSWORD=x # type: int\n"
            "API_KEY=x # type: url\n"
            "PORT=1 # type: int\n"
        )
        raw_secret = "sk-" + "abc123" * 3
        candidate = {
            "SIGNER": "",
            "DB_PASSWORD": raw_secret,
            "API_KEY": "hunter2-not-a-url",
            "PORT": "nope",
        }
        findings = check_env_contract(specs, candidate)
        report = format_findings(findings)
        self.assertEqual(len(findings), 4)
        for raw in (raw_secret, "hunter2-not-a-url"):
            self.assertNotIn(raw, report)
            for finding in findings:
                self.assertNotIn(raw, repr(finding))
        self.assertIn(f"DB_PASSWORD: expected int, got {MASK}", report)
        self.assertIn(f"API_KEY: expected url, got {MASK}", report)
        self.assertIn("PORT: expected int, got 'nope'", report)

    def test_report_format(self) -> None:
        findings = [EnvFinding("missing_key", "PORT", "PORT: required key is missing")]
        self.assertEqual(format_findings(findings), "missing_key: PORT: required key is missing")


if __name__ == "__main__":
    unittest.main()
