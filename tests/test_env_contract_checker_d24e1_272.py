import unittest

from repo_ready.env_contract_checker_d24e1_272 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the service name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db'  # type: url
SESSION_SIGNING=changeme  # type: secret
DB_PASSWORD=
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_types_and_defaults_in_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNING", "DB_PASSWORD"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "str", True, 2, "demo app"))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(entries["SESSION_SIGNING"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].default, "")

    def test_quoted_values_keep_hashes_and_unescape(self) -> None:
        entries = parse_env_example(
            'A="x # not a comment" # type: str\n'
            "B='literal \\n # kept'\n"
            'C="say \\"hi\\"\\nbye"\n'
            "D=value#nospace\n"
        )
        self.assertEqual(entries["A"].default, "x # not a comment")
        self.assertEqual(entries["B"].default, "literal \\n # kept")
        self.assertEqual(entries["C"].default, 'say "hi"\nbye')
        self.assertEqual(entries["D"].default, "value#nospace")

    def test_ignores_comments_and_blank_lines(self) -> None:
        entries = parse_env_example("\n# PORT=1\n   # comment\n\nHOST=localhost\n")
        self.assertEqual(list(entries), ["HOST"])

    def test_rejects_malformed_input_without_leaking_values(self) -> None:
        cases = {
            "not a pair\n": "line 1: expected KEY=value",
            "1BAD=x\n": "line 1: expected KEY=value",
            "A=1\nA=2\n": "line 2: duplicate key A",
            'TOKEN="hunter2\n': "line 1: unterminated quoted value for TOKEN",
            "TOKEN='hunter2\n": "line 1: unterminated quoted value for TOKEN",
            'TOKEN="hunter2" trailing\n': "line 1: unexpected text after quoted value for TOKEN",
            "A=1 # type: float\n": "line 1: unknown type 'float' for A",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as raised:
                    parse_env_example(text)
                self.assertEqual(str(raised.exception), message)
                self.assertNotIn("hunter2", str(raised.exception))

    def test_entry_repr_hides_default(self) -> None:
        entry = parse_env_example("SIGNING=hunter2 # type: secret\n")["SIGNING"]
        self.assertNotIn("hunter2", repr(entry))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(EXAMPLE, env),
            [
                EnvFinding(MISSING, "APP_NAME", "APP_NAME: required key is missing"),
                EnvFinding(MISSING, "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys_never_show_values(self) -> None:
        env = dict(VALID_ENV, ZZZ="visible", GITHUB_TOKEN="hunter2")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            findings,
            [
                EnvFinding(EXTRA, "GITHUB_TOKEN", "GITHUB_TOKEN: key is not documented in .env.example"),
                EnvFinding(EXTRA, "ZZZ", "ZZZ: key is not documented in .env.example"),
            ],
        )
        self.assertNotIn("hunter2", format_findings(findings))

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost/db", APP_NAME="")
        self.assertEqual(
            check_env_contract(EXAMPLE, env),
            [
                EnvFinding(TYPE_MISMATCH, "DATABASE_URL", "DATABASE_URL: expected url, got 'localhost/db'"),
                EnvFinding(TYPE_MISMATCH, "DEBUG", "DEBUG: expected bool, got 'maybe'"),
                EnvFinding(TYPE_MISMATCH, "PORT", "PORT: expected int, got 'eighty'"),
            ],
        )

    def test_type_values_accepted(self) -> None:
        example = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for env in (
            {"N": "-42", "B": "YES", "U": "redis://cache:6379/0"},
            {"N": " 7 ", "B": "off", "U": "http://example.com"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(example, env), [])

    def test_findings_are_sorted_deterministically(self) -> None:
        env = {"PORT": "x", "EXTRA_B": "1", "EXTRA_A": "1"}
        kinds = [(f.kind, f.key) for f in check_env_contract(EXAMPLE, env)]
        self.assertEqual(
            kinds,
            [
                (MISSING, "APP_NAME"),
                (MISSING, "DATABASE_URL"),
                (MISSING, "DB_PASSWORD"),
                (MISSING, "SESSION_SIGNING"),
                (EXTRA, "EXTRA_A"),
                (EXTRA, "EXTRA_B"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(EXAMPLE, reversed_env), check_env_contract(EXAMPLE, env))


class MaskingTest(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        findings = check_env_contract("SIGNING=x # type: secret\n", {"SIGNING": ""})
        self.assertEqual(
            findings, [EnvFinding(TYPE_MISMATCH, "SIGNING", f"SIGNING: expected secret, got {MASK}")]
        )

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "sk_" + "live" + "_hunter2"
        example = "API_TOKEN=x # type: url\nDB_PASSWORD=x # type: int\n"
        findings = check_env_contract(example, {"API_TOKEN": raw, "DB_PASSWORD": "hunter2"})
        output = format_findings(findings)
        self.assertEqual(
            output,
            f"type_mismatch: API_TOKEN: expected url, got {MASK}\n"
            f"type_mismatch: DB_PASSWORD: expected int, got {MASK}",
        )
        self.assertNotIn(raw, output)
        self.assertNotIn("hunter2", output)
        for finding in findings:
            self.assertNotIn("hunter2", repr(finding))

    def test_is_sensitive_name(self) -> None:
        for key in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH", "PRIVATE_KEY"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_name(key))
        for key in ("PORT", "MONKEY", "TOKENIZER_MODEL", "DATABASE_URL"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_name(key))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "abc"), "'abc'")
        self.assertEqual(mask_value("PORT", "abc", secret=True), MASK)
        self.assertEqual(mask_value("API_KEY", "hunter2"), MASK)


if __name__ == "__main__":
    unittest.main()
