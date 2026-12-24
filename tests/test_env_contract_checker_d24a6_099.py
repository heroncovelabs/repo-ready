import unittest

from repo_ready.env_contract_checker_d24a6_099 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8000  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_KEY=  # type: secret
GREETING="hello # not a comment"
LOG_LEVEL=info # type: str, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "DATABASE_URL": "https://example.com/db",
    "SIGNING_KEY": "hunter2",
    "GREETING": "hi",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "GREETING", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8000")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SIGNING_KEY"].default, "")
        self.assertEqual(entries["SIGNING_KEY"].type, "secret")
        self.assertEqual(entries["GREETING"].default, "hello # not a comment")
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertEqual(entries["LOG_LEVEL"].default, "info")

    def test_unquoted_hash_without_space_is_value(self) -> None:
        (entry,) = parse_env_example("COLOR=#fff\n")
        self.assertEqual(entry.default, "#fff")

    def test_rejects_malformed_line_without_echoing_it(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example("OK=1\nhunter2\n")
        self.assertIn("line 2", str(caught.exception))
        self.assertNotIn("hunter2", str(caught.exception))

    def test_rejects_duplicate_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_env_example("A=1\nA=2\n")

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("A=1 # type: float\n")

    def test_rejects_unterminated_quote(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "PORT")])

    def test_missing_optional_key_is_allowed(self) -> None:
        self.assertNotIn("LOG_LEVEL", [d.key for d in check_env_contract(EXAMPLE, VALID)])

    def test_extra_undocumented_key(self) -> None:
        candidate = {**VALID, "UNUSED": "value-1"}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "UNUSED")])
        self.assertIn("'value-1'", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
            "SIGNING_KEY": "",
        }
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        self.assertIn("expects int, got 'eighty'", diagnostics[2].message)

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "ALPHA": "2"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        kinds = [d.kind for d in first]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))


class TestMasking(unittest.TestCase):
    def test_entry_sensitivity(self) -> None:
        plain, secret, named = parse_env_example("PORT=1\nVALUE= # type: secret\nAPI_KEY=\n")
        self.assertFalse(plain.sensitive)
        self.assertTrue(secret.sensitive)
        self.assertTrue(named.sensitive)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertIn(MASK, diagnostics[0].message)
        self.assertNotIn(raw, format_report(diagnostics))

    def test_secret_typed_value_with_plain_name_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract("PLAIN=1 # type: secret\n", {"PLAIN": raw})
        self.assertEqual(diagnostics, [])
        diagnostics = check_env_contract("PLAIN=1 # type: secret\n", {"PLAIN": ""})
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertIn(MASK, diagnostics[0].message)

    def test_extra_sensitive_key_value_is_masked(self) -> None:
        raw = "ghp_" + "x1" * 18
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "GITHUB_TOKEN": raw})
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "GITHUB_TOKEN")])
        report = format_report(diagnostics)
        self.assertIn(MASK, report)
        self.assertNotIn(raw, report)

    def test_no_raw_sensitive_value_in_full_report(self) -> None:
        raws = {"DB_PASSWORD": "pw-" + "123", "SESSION_SECRET": "s3" + "cr3t", "AUTH_HEADER": "Bearer x"}
        example = "DB_PASSWORD=0 # type: int\nSESSION_SECRET=0 # type: url\n"
        report = format_report(check_env_contract(example, raws))
        self.assertEqual(report.count(MASK), 3)
        for raw in raws.values():
            self.assertNotIn(raw, report)

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "PRIVATE_KEY_PEM", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "DATABASE_URL", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)


class TestFormat(unittest.TestCase):
    def test_format_report(self) -> None:
        diagnostics = check_env_contract("PORT=1 # type: int\n", {})
        self.assertEqual(format_report(diagnostics), "missing: required key 'PORT' is not set")
        self.assertEqual(format_report([]), "")


if __name__ == "__main__":
    unittest.main()
