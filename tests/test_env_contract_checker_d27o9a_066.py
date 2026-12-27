import unittest

from repo_ready.env_contract_checker_d27o9a_066 import (
    EXTRA_KEY,
    MASK,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    ContractReport,
    EnvEntry,
    check_env_contract,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)
from pathlib import Path
import tempfile

TEMPLATE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
DEBUG=false # type: bool
export APP_NAME="Repo Ready"
API_TOKEN= # type: secret
"""

VALID = {
    "DATABASE_URL": "postgres://localhost:5432/app",
    "PORT": "9000",
    "DEBUG": "yes",
    "APP_NAME": "Repo Ready",
    "API_TOKEN": "tok-123",
}


def kinds(report: ContractReport) -> list[str]:
    return [d.kind for d in report.diagnostics]


class TestParse(unittest.TestCase):
    def test_entries_and_types(self) -> None:
        entries, diagnostics = parse_env_example(TEMPLATE)
        self.assertEqual(diagnostics, ())
        self.assertEqual(
            [(e.name, e.value, e.declared_type, e.line) for e in entries],
            [
                ("DATABASE_URL", "postgres://localhost:5432/app", "url", 2),
                ("PORT", "8000", "int", 3),
                ("DEBUG", "false", "bool", 4),
                ("APP_NAME", "Repo Ready", "str", 5),
                ("API_TOKEN", "", "secret", 6),
            ],
        )

    def test_quoted_value_keeps_hash_and_bom_is_ignored(self) -> None:
        entries, _ = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A='x # y'\n")
        self.assertEqual(entries[0].value, "x # y")

    def test_unknown_annotation_is_error_and_defaults_to_str(self) -> None:
        entries, diagnostics = parse_env_example("A=1 # type: float\n")
        self.assertEqual(entries[0].declared_type, "str")
        self.assertEqual([(d.kind, d.severity, d.line) for d in diagnostics], [("unknown_annotation", "error", 1)])

    def test_malformed_and_duplicate_lines(self) -> None:
        _, diagnostics = parse_env_example("nonsense\nA=1\nA=2\nQ=\"open\n")
        self.assertEqual(
            [(d.kind, d.variable, d.line) for d in diagnostics],
            [("malformed_line", "", 1), ("duplicate_key", "A", 3), ("malformed_line", "", 4)],
        )

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseFile(unittest.TestCase):
    def test_reads_path_and_matches_text_parse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(TEMPLATE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(TEMPLATE))
            self.assertEqual(parse_env_example_file(str(path)), parse_env_example(TEMPLATE))

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(Path(tmp) / "absent.env")

    def test_non_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        report = check_env_contract(TEMPLATE, VALID)
        self.assertEqual(report.diagnostics, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.documented, 5)

    def test_empty_template_and_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.documented, 0)
        self.assertTrue(report.ok)

    def test_integer_boundaries(self) -> None:
        for value in ["0", "-1", "+7", "007"]:
            with self.subTest(value=value):
                self.assertTrue(check_env_contract("N=1 # type: int\n", {"N": value}).ok)
        for value in ["1.0", "", " 1", "1e3", "x"]:
            with self.subTest(value=value):
                if value == "":
                    self.assertEqual(kinds(check_env_contract("N=1 # type: int\n", {"N": value})), [MISSING_REQUIRED])
                else:
                    self.assertEqual(kinds(check_env_contract("N=1 # type: int\n", {"N": value})), [TYPE_MISMATCH])

    def test_bool_and_url_values(self) -> None:
        self.assertTrue(check_env_contract("B=x # type: bool\n", {"B": "OFF"}).ok)
        self.assertEqual(kinds(check_env_contract("B=x # type: bool\n", {"B": "maybe"})), [TYPE_MISMATCH])
        self.assertTrue(check_env_contract("U=x # type: url\n", {"U": "https://a.b/c"}).ok)
        self.assertEqual(kinds(check_env_contract("U=x # type: url\n", {"U": "localhost:80"})), [TYPE_MISMATCH])


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        diagnostic = report.diagnostics[0]
        self.assertEqual((diagnostic.variable, diagnostic.severity, diagnostic.line), ("PORT", "error", 3))
        self.assertFalse(report.ok)

    def test_empty_value_counts_as_missing(self) -> None:
        report = check_env_contract("A=1\n", {"A": ""})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])

    def test_extra_undocumented_key_is_warning(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "ZED": "z", "BETA": "b"})
        self.assertEqual([(d.kind, d.variable, d.severity) for d in report.diagnostics],
                         [(EXTRA_KEY, "BETA", "warning"), (EXTRA_KEY, "ZED", "warning")])
        self.assertTrue(report.ok)

    def test_diagnostics_are_sorted_by_kind(self) -> None:
        report = check_env_contract("A=1 # type: int\nB=2\n", {"A": "x", "Z": "1"})
        self.assertEqual(kinds(report), [MISSING_REQUIRED, TYPE_MISMATCH, EXTRA_KEY])

    def test_candidate_must_be_string_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]


class TestSecretMasking(unittest.TestCase):
    def test_secret_type_mismatch_is_not_reported(self) -> None:
        report = check_env_contract("S=x # type: secret\n", {"S": "anything"})
        self.assertEqual(report.diagnostics, ())

    def test_sensitive_name_extra_value_is_masked(self) -> None:
        raw = "raw-" + "value-42"
        report = check_env_contract("A=1\n", {"A": "1", "DB_PASSWORD": raw})
        self.assertEqual(len(report.diagnostics), 1)
        diagnostic = report.diagnostics[0]
        self.assertEqual(diagnostic.value, MASK)
        self.assertNotIn(raw, repr(report))
        self.assertNotIn(raw, diagnostic.message)

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        raw = "bad" + "-token-value"
        report = check_env_contract("API_KEY=x # type: url\n", {"API_KEY": raw})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.diagnostics[0].value, MASK)
        self.assertNotIn(raw, repr(report))

    def test_non_sensitive_value_is_shown(self) -> None:
        report = check_env_contract("A=1 # type: int\n", {"A": "oops"})
        self.assertEqual(report.diagnostics[0].value, "oops")

    def test_mask_value_helper(self) -> None:
        self.assertIsNone(mask_value("PORT", None))
        self.assertEqual(mask_value("PORT", "80"), "80")
        self.assertEqual(mask_value("MY_SECRET", "x"), MASK)
        self.assertEqual(mask_value("PLAIN", "x", "secret"), MASK)

    def test_entry_repr_hides_secret(self) -> None:
        entry = EnvEntry("API_TOKEN", "abc", "str", 1)
        self.assertNotIn("abc", repr(entry))
        self.assertIn("abc", repr(EnvEntry("NAME", "abc", "str", 1)))


if __name__ == "__main__":
    unittest.main()
