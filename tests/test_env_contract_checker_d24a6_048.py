import textwrap
import unittest

from repo_ready.env_contract_checker_d24a6_048 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    EnvIssue,
    check_env_contract,
    format_issues,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="demo app # not a comment"
    export PORT=8000  # type: int
    DEBUG=false # type: bool
    DATABASE_URL='postgres://localhost/db' # type: url
    SESSION_KEY= # type: secret
    DB_PASSWORD=changeme
    LOG_LEVEL=info # optional

    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"].default, "demo app # not a comment")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "int", True, 3, "8000"))
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SESSION_KEY"].type, "secret")
        self.assertEqual(entries["SESSION_KEY"].default, "")
        self.assertTrue(entries["DB_PASSWORD"].required)
        self.assertFalse(entries["LOG_LEVEL"].required)

    def test_double_quote_escapes_and_unquoted_hash(self) -> None:
        entries = parse_env_example('A="say \\"hi\\"" # type: str\nB=a#b\n')
        self.assertEqual(entries["A"].default, 'say "hi"')
        self.assertEqual(entries["B"].default, "a#b")

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # TYPE: INT")["N"].type, "int")
        self.assertEqual(parse_env_example("N=1 # type:bool")["N"].type, "bool")

    def test_rejects_malformed_lines(self) -> None:
        cases = {
            "NO_EQUALS": "expected KEY=VALUE",
            "1BAD=x": "invalid key",
            "A=1\nA=2": "duplicate key",
            'A="open': "unterminated double-quoted",
            "A='open": "unterminated single-quoted",
            'A="x" trailing': "unexpected text",
            "A=1 # type: float": "unknown type",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_example_value_not_in_repr(self) -> None:
        entry = parse_env_example("SESSION_KEY=hunter2 # type: secret")["SESSION_KEY"]
        self.assertNotIn("hunter2", repr(entry))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_issues(self) -> None:
        self.assertEqual(check_env_contract(self.contract, VALID), [])
        self.assertEqual(format_issues([]), "ok")

    def test_optional_key_may_be_set(self) -> None:
        self.assertEqual(check_env_contract(self.contract, {**VALID, "LOG_LEVEL": "debug"}), [])

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "DEBUG")}
        issues = check_env_contract(self.contract, candidate)
        self.assertEqual([(i.kind, i.key) for i in issues], [(MISSING, "DEBUG"), (MISSING, "PORT")])
        self.assertIn("line 3", issues[1].message)

    def test_extra_undocumented_keys(self) -> None:
        issues = check_env_contract(self.contract, {**VALID, "ZETA": "1", "ALPHA": "2"})
        self.assertEqual([(i.kind, i.key) for i in issues], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
            "SESSION_KEY": "",
        }
        issues = check_env_contract(self.contract, candidate)
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_KEY"),
            ],
        )
        self.assertIn("'eighty'", issues[2].message)
        self.assertIn("integer", issues[2].message)

    def test_accepted_type_spellings(self) -> None:
        contract = parse_env_example("N=0 # type: int\nB=no # type: bool")
        for n, b in (("-5", "YES"), ("+3", "off"), ("42", "0")):
            with self.subTest(n=n, b=b):
                self.assertEqual(check_env_contract(contract, {"N": n, "B": b}), [])

    def test_issues_are_sorted_by_kind_then_key(self) -> None:
        candidate = {"EXTRA_KEY": "x", **VALID, "PORT": "x"}
        del candidate["DEBUG"]
        issues = check_env_contract(self.contract, candidate)
        self.assertEqual([i.kind for i in issues], [MISSING, EXTRA, TYPE_MISMATCH])
        self.assertEqual(issues, check_env_contract(self.contract, dict(reversed(candidate.items()))))

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.contract, {"PORT": 8080})


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        contract = parse_env_example("SIGNING=x # type: secret\nPORT=1 # type: int")
        self.assertEqual(check_env_contract(contract, {"SIGNING": raw, "PORT": "1"}), [])
        # A secret-annotated entry stays masked even when its value fails validation.
        self.assertTrue(contract["SIGNING"].sensitive)
        issues = check_env_contract(contract, {"SIGNING": "", "PORT": "1"})
        self.assertEqual(
            [i.message for i in issues],
            [f"SIGNING={MASK} has invalid type secret: expected a non-empty secret"],
        )

    def test_sensitive_named_int_value_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        contract = {"API_TOKEN": EnvEntry("API_TOKEN", "int")}
        issues = check_env_contract(contract, {"API_TOKEN": raw})
        self.assertEqual([(i.kind, i.key) for i in issues], [(TYPE_MISMATCH, "API_TOKEN")])
        self.assertIn(MASK, issues[0].message)
        self.assertNotIn(raw, format_issues(issues))
        self.assertNotIn(raw, repr(issues))

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "hunter2"
        contract = parse_env_example("DB_PASSWORD=x # type: int\nPORT=1 # type: int")
        issues = check_env_contract(contract, {"DB_PASSWORD": raw, "PORT": "abc"})
        rendered = format_issues(issues)
        self.assertNotIn(raw, rendered)
        self.assertIn(f"DB_PASSWORD={MASK}", rendered)
        self.assertIn("PORT='abc'", rendered)

    def test_extra_and_missing_never_include_values(self) -> None:
        raw = "hunter2"
        contract = parse_env_example("SESSION_KEY=hunter2 # type: secret")
        issues = check_env_contract(contract, {"STRAY_TOKEN": raw, "NOTES": raw})
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [(MISSING, "SESSION_KEY"), (EXTRA, "NOTES"), (EXTRA, "STRAY_TOKEN")],
        )
        self.assertNotIn(raw, format_issues(issues))
        self.assertNotIn(raw, repr(issues))

    def test_issue_dataclass_holds_no_value(self) -> None:
        self.assertEqual(set(EnvIssue.__dataclass_fields__), {"kind", "key", "message"})


if __name__ == "__main__":
    unittest.main()
