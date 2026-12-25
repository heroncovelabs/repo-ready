import os
import pathlib
import tempfile
import unittest

from repo_ready.env_contract_checker_d25o5_142 import (
    ANNOTATION_TYPES,
    DUPLICATE_KEY,
    EXTRA_UNDOCUMENTED,
    INVALID_ANNOTATION,
    MALFORMED_LINE,
    MASK,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    ContractReport,
    check_env_contract,
    check_env_example_file,
    is_sensitive,
    mask_value,
    parse_env_example,
    render_report,
)

TEMPLATE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT="8000"  # type: int
export DEBUG=false # type: bool
API_TOKEN="abc # def"  # type: secret
APP_NAME=Repo Ready
"""

GOOD_ENV = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "8080",
    "DEBUG": "yes",
    "API_TOKEN": "s3cr3t-value",
    "APP_NAME": "Repo Ready",
}


def kinds(report: ContractReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestParsing(unittest.TestCase):
    def test_annotation_types_constant(self) -> None:
        self.assertEqual(ANNOTATION_TYPES, ("int", "bool", "url", "secret"))

    def test_entries_and_types(self) -> None:
        entries, findings = parse_env_example(TEMPLATE)
        self.assertEqual(findings, ())
        self.assertEqual(
            [(e.name, e.value, e.line, e.var_type) for e in entries],
            [
                ("DATABASE_URL", "postgres://localhost:5432/app", 2, "url"),
                ("PORT", "8000", 3, "int"),
                ("DEBUG", "false", 4, "bool"),
                ("API_TOKEN", "abc # def", 5, "secret"),
                ("APP_NAME", "Repo Ready", 6, "str"),
            ],
        )

    def test_bom_and_crlf_tolerated(self) -> None:
        entries, findings = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual(findings, ())
        self.assertEqual([e.name for e in entries], ["A", "B"])

    def test_unquoted_hash_without_space_is_value(self) -> None:
        entries, _ = parse_env_example("A=x#y\n")
        self.assertEqual(entries[0].value, "x#y")

    def test_malformed_lines(self) -> None:
        text = "not an assignment\n1BAD=x\nQUOTE=\"open\nTRAIL='a' b\nOK=1\n"
        entries, findings = parse_env_example(text)
        self.assertEqual([f.kind for f in findings], [MALFORMED_LINE] * 4)
        self.assertEqual([f.line for f in findings], [1, 2, 3, 4])
        self.assertEqual([e.name for e in entries], ["OK"])

    def test_unknown_annotation_is_error_and_defaults_to_str(self) -> None:
        entries, findings = parse_env_example("A=1 # type: float\n")
        self.assertEqual([f.kind for f in findings], [INVALID_ANNOTATION])
        self.assertEqual(findings[0].severity, "error")
        self.assertEqual(entries[0].var_type, "str")

    def test_plain_comment_is_not_an_annotation(self) -> None:
        entries, findings = parse_env_example("A=1 # just a note\n")
        self.assertEqual(findings, ())
        self.assertEqual(entries[0].var_type, "str")

    def test_duplicate_key_first_wins(self) -> None:
        entries, findings = parse_env_example("PORT=80 # type: int\nPORT=abc\n")
        self.assertEqual([f.kind for f in findings], [DUPLICATE_KEY])
        self.assertEqual(findings[0].line, 2)
        self.assertEqual(entries[0].line, 1)

    def test_empty_template(self) -> None:
        self.assertEqual(parse_env_example(""), ((), ()))

    def test_template_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")


class TestValidConfig(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(TEMPLATE, GOOD_ENV)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.documented, 5)
        self.assertEqual(report.errors, 0)
        self.assertEqual(report.warnings, 0)

    def test_extra_keys_are_warnings_only(self) -> None:
        report = check_env_contract(TEMPLATE, {**GOOD_ENV, "EXTRA_FLAG": "1"})
        self.assertEqual(kinds(report), [EXTRA_UNDOCUMENTED])
        self.assertEqual(report.findings[0].name, "EXTRA_FLAG")
        self.assertEqual(report.findings[0].severity, "warning")
        self.assertTrue(report.ok)
        self.assertEqual(report.warnings, 1)

    def test_empty_template_and_environ(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.documented, 0)

    def test_integer_boundaries(self) -> None:
        for value in ["0", "-1", "+7", "007"]:
            with self.subTest(value=value):
                self.assertEqual(check_env_contract("N=1 # type: int\n", {"N": value}).findings, ())
        for value in ["1.0", " 1", "1e3", "-", ""]:
            with self.subTest(value=value):
                report = check_env_contract("N=1 # type: int\n", {"N": value})
                self.assertIn(kinds(report)[0], {TYPE_MISMATCH, MISSING_REQUIRED})

    def test_bool_accepted_spellings(self) -> None:
        for value in ["true", "FALSE", "1", "0", "yes", "No", "on", "OFF"]:
            with self.subTest(value=value):
                self.assertEqual(check_env_contract("B=x # type: bool\n", {"B": value}).findings, ())

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertEqual(check_env_contract("U=x # type: url\n", {"U": "http://a.b"}).findings, ())
        report = check_env_contract("U=x # type: url\n", {"U": "localhost:5432"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        report = check_env_contract("A=1\nB=2\n", {"A": "1"})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        self.assertEqual(report.findings[0].name, "B")
        self.assertEqual(report.findings[0].line, 2)
        self.assertEqual(report.findings[0].severity, "error")
        self.assertFalse(report.ok)
        self.assertEqual(report.errors, 1)

    def test_empty_value_counts_as_missing(self) -> None:
        report = check_env_contract("A=1\n", {"A": ""})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])

    def test_findings_sorted_by_kind_then_name(self) -> None:
        report = check_env_contract("B=1\nA=x # type: int\nbad line\n", {"Z": "1", "A": "q"})
        self.assertEqual(
            [(f.kind, f.name) for f in report.findings],
            [
                (MALFORMED_LINE, ""),
                (MISSING_REQUIRED, "B"),
                (TYPE_MISMATCH, "A"),
                (EXTRA_UNDOCUMENTED, "Z"),
            ],
        )

    def test_environ_must_be_mapping_of_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "1"})  # type: ignore[dict-item]

    def test_report_is_frozen(self) -> None:
        report = check_env_contract("", {})
        with self.assertRaises(AttributeError):
            report.documented = 3  # type: ignore[misc]


class TestTypeErrors(unittest.TestCase):
    def test_type_mismatch_reports_line_and_name(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "eighty"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        finding = report.findings[0]
        self.assertEqual((finding.name, finding.line, finding.severity), ("PORT", 1, "error"))
        self.assertIn("'eighty'", finding.message)

    def test_mismatch_on_plain_string_shows_value(self) -> None:
        report = check_env_contract("NOTE=x # type: url\n", {"NOTE": "plain"})
        self.assertIn("'plain'", report.findings[0].message)


class TestMasking(unittest.TestCase):
    def test_secret_annotation_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("ANYTHING", "secret"))
        self.assertFalse(is_sensitive("ANYTHING", "str"))

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_token", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID", "PASSWD", "AUTH_HEADER"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        self.assertFalse(is_sensitive("PORT"))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "80", "int"), "'80'")
        self.assertEqual(mask_value("PASS_NOTE", "x", "secret"), MASK)

    def test_secret_type_mismatch_never_echoes_value(self) -> None:
        raw = "hunter2-raw"
        report = check_env_contract("DB_TOKEN=x # type: url\n", {"DB_TOKEN": raw})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn(raw, report.findings[0].message)

    def test_secret_annotated_value_never_appears_in_render(self) -> None:
        raw = "pw-very-private-9"
        report = check_env_contract("CRED=x # type: secret\nPORT=1 # type: int\n", {"CRED": raw, "PORT": "bad"})
        text = render_report(report)
        self.assertNotIn(raw, text)
        self.assertIn("PORT", text)

    def test_extra_sensitive_key_name_not_echoed(self) -> None:
        raw = "extra-raw-value"
        report = check_env_contract("", {"SERVICE_SECRET": raw})
        self.assertEqual(kinds(report), [EXTRA_UNDOCUMENTED])
        self.assertNotIn(raw, render_report(report))


class TestRender(unittest.TestCase):
    def test_render_clean_report(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1"})
        self.assertEqual(render_report(report), "1 documented, 0 error(s), 0 warning(s)\n")

    def test_render_lines(self) -> None:
        report = check_env_contract("A=1\nB=2\n", {"A": "1", "Z": "9"})
        self.assertEqual(
            render_report(report),
            "error: missing_required: B (line 2): B is documented in .env.example but unset or empty\n"
            "warning: extra_undocumented: Z (line 0): Z is set at runtime but not documented in .env.example\n"
            "2 documented, 1 error(s), 1 warning(s)\n",
        )


class TestFilePath(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, ".env.example")
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(TEMPLATE)

    def test_reads_template_from_path(self) -> None:
        report = check_env_example_file(self.path, GOOD_ENV)
        self.assertEqual(report, check_env_contract(TEMPLATE, GOOD_ENV))
        self.assertTrue(report.ok)

    def test_accepts_path_like_object(self) -> None:
        report = check_env_example_file(pathlib.Path(self.path), {})
        self.assertEqual(report.documented, 5)
        self.assertEqual(kinds(report), [MISSING_REQUIRED] * 5)

    def test_missing_file_raises_os_error(self) -> None:
        with self.assertRaises(OSError):
            check_env_example_file(os.path.join(self._tmp.name, "absent"), {})

    def test_wrong_path_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_env_example_file(42, {})  # type: ignore[arg-type]
