import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d26o8b_030 import (
    MASK,
    EnvExampleError,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost/app'  # type: url
SIGNING_MATERIAL=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # optional
GREETING="hello # not a comment"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hi",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SIGNING_MATERIAL",
                "DB_PASSWORD",
                "LOG_LEVEL",
                "GREETING",
            ],
        )
        self.assertEqual(
            specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo", "str", True, 2)
        )
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(specs["SIGNING_MATERIAL"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="x\\"y\\n"\nB=\'x\\ny\'\n')
        self.assertEqual(specs["A"].default, 'x"y\n')
        self.assertEqual(specs["B"].default, "x\\ny")

    def test_leading_hash_is_comment_but_embedded_hash_is_value(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "a#b")

    def test_type_and_optional_combined(self) -> None:
        spec = parse_env_example("WORKERS=4 # type: INT, optional\n")["WORKERS"]
        self.assertEqual((spec.type, spec.required), ("int", False))

    def test_rejects_malformed_lines(self) -> None:
        for text in (
            "NO_EQUALS\n",
            "1BAD=x\n",
            'OPEN="unterminated\n',
            '"A"=x\n',
            'Q="x" trailing\n',
            "T=1 # type: float\n",
            "D=1\nD=2\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError):
                    parse_env_example(text)

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertIn("line 1", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("PORT=1 # type: int\n", encoding="utf-8")
            self.assertEqual(load_env_example(path)["PORT"].type, "int")


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        diagnostics = check_env_contract(self.specs, VALID)
        self.assertEqual(diagnostics, [])
        self.assertEqual(format_report(diagnostics), "env contract OK")

    def test_optional_key_may_be_present(self) -> None:
        candidate = {**VALID, "LOG_LEVEL": "x"}
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [("missing", "APP_NAME"), ("missing", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = {**VALID, "ZETA": "1", "ALPHA": "2"}
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key, d.value) for d in diagnostics],
            [("extra", "ALPHA", "'2'"), ("extra", "ZETA", "'1'")],
        )

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
            "SIGNING_MATERIAL": "",
        }
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_MATERIAL"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", str(diagnostics[2]))

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example(
            "N=0 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        )
        for candidate in (
            {"N": "-12", "B": "TRUE", "U": "https://example.com/path"},
            {"N": "+3", "B": "off", "U": "redis://cache:6379/0"},
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(check_env_contract(specs, candidate), [])

    def test_ordering_is_deterministic(self) -> None:
        specs = parse_env_example("B=1 # type: int\nA=1\n")
        diagnostics = check_env_contract(specs, {"C": "x", "B": "y"})
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [("missing", "A"), ("type_mismatch", "B"), ("extra", "C")],
        )
        reversed_input = check_env_contract(specs, {"B": "y", "C": "x"})
        self.assertEqual(diagnostics, reversed_input)

    def test_non_string_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {**VALID, "PORT": 8080})


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in (
            "DB_PASSWORD",
            "API_KEY",
            "githubToken",
            "AWS_SECRET_ACCESS_KEY",
            "SESSION_SALT",
            "apikey",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "MONKEY_COUNT", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        raw = "s3cr3t-" + "value"
        specs = parse_env_example(
            "SIGNING_MATERIAL=x # type: secret\nPIN_CODE=1 # type: int\n"
        )
        candidate = {"SIGNING_MATERIAL": "", "PIN_CODE": raw}
        diagnostics = check_env_contract(specs, candidate)
        report = format_report(diagnostics)
        self.assertEqual([d.key for d in diagnostics], ["PIN_CODE", "SIGNING_MATERIAL"])
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(diagnostics))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD=1 # type: int\n")
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": raw})
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertIn(MASK, str(diagnostics[0]))
        self.assertNotIn(raw, format_report(diagnostics))
        self.assertNotIn(raw, repr(diagnostics))

    def test_sensitive_extra_keys_are_masked(self) -> None:
        raw = "tok-" + "abc" * 6
        candidate = {"GITHUB_TOKEN": raw, "SERVICE_API_KEY": raw}
        diagnostics = check_env_contract({}, candidate)
        self.assertEqual([d.value for d in diagnostics], [MASK, MASK])
        self.assertNotIn(raw, format_report(diagnostics))
        self.assertNotIn(raw, repr(diagnostics))

    def test_url_passwords_are_redacted(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("CACHE_URL=x # type: int\n")
        candidate = {
            "CACHE_URL": "redis://user:" + raw + "@cache:6379",
            "MIRROR": "https://u:" + raw + "@m",
        }
        diagnostics = check_env_contract(specs, candidate)
        report = format_report(diagnostics)
        self.assertNotIn(raw, report)
        self.assertIn("redis://user:" + MASK + "@cache:6379", report)
        self.assertIn("https://u:" + MASK + "@m", report)


if __name__ == "__main__":
    unittest.main()
