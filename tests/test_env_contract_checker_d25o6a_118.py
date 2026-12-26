import unittest

from repo_ready.env_contract_checker_d25o6a_118 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost/app' # type: url
SESSION_KEY= # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
GREETING="hello # not a comment"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.internal:5432/app",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "swordfish",
    "GREETING": "hi",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_KEY",
                "DB_PASSWORD",
                "LOG_LEVEL",
                "GREETING",
            ],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo", "str", True, 2))
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].default, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SESSION_KEY"].default, "")
        self.assertEqual(entries["SESSION_KEY"].type, "secret")
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertEqual(entries["GREETING"].default, "hello # not a comment")

    def test_double_quote_escapes_and_hash_inside_unquoted_value(self) -> None:
        entries = parse_env_example('A="say \\"hi\\"\\n"\nB=abc#def\n')
        self.assertEqual(entries["A"].default, 'say "hi"\n')
        self.assertEqual(entries["B"].default, "abc#def")

    def test_sensitivity(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertTrue(entries["SESSION_KEY"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)
        for name in ("GITHUB_TOKEN", "api_key", "AWS_ACCESS_KEY_ID", "CLIENT_SECRET"):
            self.assertTrue(is_sensitive_name(name), name)
        self.assertFalse(is_sensitive_name("PORT"))

    def test_invalid_input_raises(self) -> None:
        cases = [
            "NOT_AN_ASSIGNMENT",
            "1BAD=x",
            "A=1\nA=2",
            "A='unterminated",
            'A="unterminated',
            "A='x' trailing",
            "A=1 # type: float",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.entries, VALID), [])
        self.assertEqual(format_diagnostics([]), "")

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(self.entries, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_optional_key_may_be_absent_or_present(self) -> None:
        self.assertEqual(check_env_contract(self.entries, {**VALID, "LOG_LEVEL": "debug"}), [])

    def test_extra_undocumented_keys(self) -> None:
        diagnostics = check_env_contract(self.entries, {**VALID, "ZETA": "1", "ALPHA": "2"})
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertIn("'2'", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
            "SESSION_KEY": "",
        }
        diagnostics = check_env_contract(self.entries, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_KEY"),
            ],
        )
        self.assertIn("expects type int, got 'eighty'", diagnostics[2].message)

    def test_accepted_type_spellings(self) -> None:
        for port in ("0", "-1", "+42"):
            for flag in ("TRUE", "no", "On", "0"):
                candidate = {**VALID, "PORT": port, "DEBUG": flag}
                self.assertEqual(check_env_contract(self.entries, candidate), [], (port, flag))

    def test_diagnostics_are_sorted_by_kind_then_key(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "APP_NAME"}
        candidate.update({"PORT": "x", "EXTRA_ONE": "1"})
        kinds = [d.kind for d in check_env_contract(self.entries, candidate)]
        self.assertEqual(kinds, [MISSING, EXTRA, TYPE_MISMATCH])

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.entries, {**VALID, "PORT": 8080})


class TestMasking(unittest.TestCase):
    def test_sensitive_named_values_never_appear_in_diagnostics(self) -> None:
        entries = parse_env_example("API_TOKEN=x # type: int\nPORT=1 # type: int\n")
        token = "tok-" + "abcd" * 4
        extra_secret = "sk-" + "wxyz" * 4
        candidate = {"API_TOKEN": token, "PORT": "1", "STRIPE_SECRET": extra_secret}
        diagnostics = check_env_contract(entries, candidate)
        report = format_diagnostics(diagnostics)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(EXTRA, "STRIPE_SECRET"), (TYPE_MISMATCH, "API_TOKEN")],
        )
        for raw in (token, extra_secret):
            self.assertNotIn(raw, report)
            for diagnostic in diagnostics:
                self.assertNotIn(raw, repr(diagnostic))
        self.assertEqual(report.count(MASK), 2)

    def test_secret_annotated_values_are_masked(self) -> None:
        entries = {
            "WEBHOOK": EnvEntry("WEBHOOK", "", "secret"),
            "CALLBACK": EnvEntry("CALLBACK", "", "url"),
        }
        diagnostics = check_env_contract(entries, {"WEBHOOK": "", "CALLBACK": "plain-value"})
        messages = {d.key: d.message for d in diagnostics}
        self.assertTrue(messages["WEBHOOK"].endswith(MASK))
        self.assertIn("'plain-value'", messages["CALLBACK"])

    def test_secret_annotation_masks_even_with_neutral_name(self) -> None:
        entry = EnvEntry("WEBHOOK", "", "secret")
        self.assertTrue(entry.sensitive)
        self.assertFalse(EnvEntry("WEBHOOK", "", "url").sensitive)


if __name__ == "__main__":
    unittest.main()
