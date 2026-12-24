import unittest

from repo_ready.env_contract_checker_d24e1_072 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost/app' # type: url
SESSION_SIGNING=changeme # type: secret
API_TOKEN=
LOG_LEVEL=info # type: str, optional
GREETING="say \\"hi\\" # not a comment"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_SIGNING": "hunter2",
    "API_TOKEN": "hunter3",
    "GREETING": "hello",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_SIGNING",
                "API_TOKEN",
                "LOG_LEVEL",
                "GREETING",
            ],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo", 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(specs["SESSION_SIGNING"].type, "secret")
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(specs["GREETING"].type, "str")

    def test_inline_comment_needs_leading_whitespace(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "a#b")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("RAW='a\\nb' # type: str\n")
        self.assertEqual(specs["RAW"].default, "a\\nb")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_raise(self) -> None:
        for text in ("NOT A PAIR\n", 'NAME="open\n', "NAME='x' trailing\n", "A=1\nA=2\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_spec_repr_hides_default(self) -> None:
        specs = parse_env_example("DB_PASSWORD=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(specs))
        self.assertTrue(specs["DB_PASSWORD"].sensitive)


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["API_TOKEN"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("missing", "API_TOKEN"), ("missing", "PORT")],
        )
        self.assertIn("PORT is required but not set", report.format())

    def test_optional_key_may_be_absent(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertNotIn("LOG_LEVEL", [d.key for d in report.diagnostics])

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, UNDOCUMENTED="1", ZETA="2")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("extra", "UNDOCUMENTED"), ("extra", "ZETA")],
        )
        self.assertTrue(check_env_contract(EXAMPLE, candidate, allow_extra=True).ok)

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            SESSION_SIGNING="",
        )
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_SIGNING"),
            ],
        )
        messages = {d.key: d.message for d in report.diagnostics}
        self.assertEqual(messages["PORT"], "PORT expected int, got 'eighty'")
        self.assertEqual(messages["DEBUG"], "DEBUG expected bool, got 'maybe'")

    def test_valid_type_variants(self) -> None:
        contract = "N=1 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for n, b in (("-3", "TRUE"), ("+7", "off"), ("0", "1")):
            with self.subTest(n=n, b=b):
                report = check_env_contract(contract, {"N": n, "B": b, "U": "redis://cache:6379"})
                self.assertTrue(report.ok)

    def test_diagnostics_are_deterministic(self) -> None:
        candidate = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("OPAQUE_BLOB=x # type: secret\n")
        self.assertFalse(is_sensitive_name("OPAQUE_BLOB"))
        self.assertTrue(specs["OPAQUE_BLOB"].sensitive)
        report = check_env_contract(specs, {"OPAQUE_BLOB": ""})
        self.assertEqual(report.diagnostics[0].message, f"OPAQUE_BLOB expected secret, got {MASK}")

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "hunter2"
        report = check_env_contract(
            "DB_PASSWORD=1 # type: int\nAPI_KEY=1 # type: int\nGITHUB_TOKEN=x # type: url\n",
            {"DB_PASSWORD": raw, "API_KEY": raw, "GITHUB_TOKEN": raw},
        )
        self.assertEqual(len(report.diagnostics), 3)
        output = report.format() + repr(report)
        self.assertNotIn(raw, output)
        self.assertEqual(output.count(MASK), 6)

    def test_extra_sensitive_key_never_shows_value(self) -> None:
        raw = "hunter2"
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "1", "AWS_SECRET": raw})
        self.assertEqual([(d.code, d.key) for d in report.diagnostics], [("extra", "AWS_SECRET")])
        self.assertNotIn(raw, report.format() + repr(report))

    def test_is_sensitive_name(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "SESSION_SECRET", "GITHUB_TOKEN", "AUTH", "APIKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL", "MONKEY"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
