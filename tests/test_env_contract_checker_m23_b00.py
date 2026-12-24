import unittest

from repo_ready import env_contract_checker_m23_b00
from repo_ready.env_contract_checker_m23_b00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleEntry,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="Repo Ready"  # shown in the UI
PORT=8000  # type: int
DEBUG='false'  # type: bool, optional
DATABASE_URL=postgres://localhost:5432/app # type: url
SESSION_SIGNING=changeme  # type: secret
API_KEY=
"""

VALID = {
    "APP_NAME": "Repo Ready",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_SIGNING": "hunter2",
    "API_KEY": "hunter3",
}


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in env_contract_checker_m23_b00.__all__:
            self.assertTrue(hasattr(env_contract_checker_m23_b00, name), name)


class TestParse(unittest.TestCase):
    def test_entries_types_and_defaults(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries), ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNING", "API_KEY"]
        )
        self.assertEqual(entries["APP_NAME"].default, "Repo Ready")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].line, 3)
        self.assertEqual(entries["DEBUG"].default, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertTrue(entries["PORT"].required)
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SESSION_SIGNING"].type, "secret")
        self.assertEqual(entries["API_KEY"].default, "")

    def test_quoted_values_keep_hashes_and_escapes(self) -> None:
        entries = parse_env_example(
            'A="x # not a comment"\nB=\'lit\\n\'\nC="line\\nbreak \\"q\\""\nD=a#b\n'
        )
        values = {entry.key: entry.default for entry in entries}
        self.assertEqual(values, {"A": "x # not a comment", "B": "lit\\n", "C": 'line\nbreak "q"', "D": "a#b"})

    def test_comment_only_and_blank_lines_are_ignored(self) -> None:
        self.assertEqual(parse_env_example("# just a comment\n\n   \n  # indented\n"), ())

    def test_malformed_input_raises(self) -> None:
        for text in ("NOT_AN_ENTRY", "1BAD=x", 'A="open', "A='open", 'A="x" trailing', "A=1\nA=2", "A=1 # type: float"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('TOKEN="hunter2')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_entry_repr_hides_default(self) -> None:
        entry = EnvExampleEntry("DB_PASSWORD", default="hunter2")
        self.assertNotIn("hunter2", repr(entry))


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.to_text(), "env contract satisfied")

    def test_optional_key_may_be_missing(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_entries(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "API_KEY")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(MISSING_KEY, "API_KEY"), (MISSING_KEY, "PORT")])
        self.assertEqual(report.findings[1].line, 3)
        self.assertEqual(report.findings[1].expected_type, "int")

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZETA": "1", "ALPHA": "2"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])
        self.assertEqual(report.findings[0].line, 0)

    def test_type_mismatches(self) -> None:
        bad = {**VALID, "PORT": "eighty", "DEBUG": "maybe", "DATABASE_URL": "localhost", "SESSION_SIGNING": ""}
        report = check_env_contract(EXAMPLE, bad)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNING"),
            ],
        )
        port = report.findings[2]
        self.assertEqual(port.expected_type, "int")
        self.assertEqual(port.value, "'eighty'")
        self.assertIn("'eighty'", port.message)

    def test_valid_typed_values(self) -> None:
        text = "N=0 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for candidate in (
            {"N": "-42", "B": "YES", "U": "http://example.com"},
            {"N": "+7", "B": "0", "U": "redis://cache:6379/0"},
        ):
            with self.subTest(candidate=candidate):
                self.assertTrue(check_env_contract(text, candidate).ok)

    def test_findings_ordered_by_kind_then_key(self) -> None:
        candidate = {"PORT": "x", "EXTRA": "1", **{k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING_KEY, "APP_NAME"), (EXTRA_KEY, "EXTRA"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertEqual(report.findings, check_env_contract(EXAMPLE, dict(reversed(candidate.items()))).findings)

    def test_non_string_candidate_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "GITHUBTOKEN", "CLIENT_SECRET", "AUTH", "PRIVATE_PEM", "AWS_CREDENTIALS"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "MONKEY", "KEYBOARD_LAYOUT", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", sensitive=True), MASK)
        self.assertEqual(mask_value("plain", sensitive=False), "'plain'")
        self.assertTrue(mask_value("x" * 100, sensitive=False).endswith("..."))

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        text = "SESSION_SIGNING=x # type: secret\nPLAIN_SECRETISH=1 # type: int\n"
        report = check_env_contract(text, {"SESSION_SIGNING": "", "PLAIN_SECRETISH": raw})
        self.assertEqual(len(report.findings), 2)
        for finding in report.findings:
            self.assertNotIn(raw, repr(finding))
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn(raw, report.to_text())

    def test_sensitive_named_value_is_masked_in_all_output(self) -> None:
        raw = "hunter2-not-a-number"
        text = "DB_PASSWORD=1 # type: int\nAPI_KEY=x # type: url\n"
        report = check_env_contract(text, {"DB_PASSWORD": raw, "API_KEY": raw, "SERVICE_TOKEN": raw})
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(EXTRA_KEY, "SERVICE_TOKEN"), (TYPE_MISMATCH, "API_KEY"), (TYPE_MISMATCH, "DB_PASSWORD")],
        )
        for finding in report.findings:
            self.assertNotIn(raw, finding.message)
            self.assertNotIn(raw, repr(finding))
        self.assertEqual(report.findings[1].value, MASK)
        self.assertIn(MASK, report.findings[2].message)
        self.assertNotIn(raw, report.to_text())
        self.assertNotIn(raw, repr(report))

    def test_extra_keys_never_echo_values(self) -> None:
        report = check_env_contract("", {"HARMLESS": "visible-but-unreported"})
        self.assertNotIn("visible-but-unreported", report.to_text())


if __name__ == "__main__":
    unittest.main()
