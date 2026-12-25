import unittest

from repo_ready.env_contract_checker_d25o6a_018 import (
    ANNOTATION_TYPES,
    EXTRA_UNDOCUMENTED,
    MASK,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    ContractReport,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)
import os
import tempfile

EXAMPLE = """\
# Service configuration
APP_NAME="Repo Ready"  # shown in UI
PORT=8000 # type: int
DEBUG=false # type: bool
DATABASE_URL=postgres://db.local/app # type: url
API_TOKEN=abc123 # type: secret
export REGION=eu-west-1
"""

GOOD = {
    "APP_NAME": "Repo Ready",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://example.com/x",
    "API_TOKEN": "live-token-xyz",
    "REGION": "us-east-1",
}


def kinds(report: ContractReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestParsing(unittest.TestCase):
    def test_parses_names_values_annotations_and_lines(self) -> None:
        variables = parse_env_example(EXAMPLE)
        self.assertEqual(list(variables), ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "REGION"])
        self.assertEqual(variables["APP_NAME"].value, "Repo Ready")
        self.assertIsNone(variables["APP_NAME"].annotation)
        self.assertEqual(variables["PORT"].annotation, "int")
        self.assertEqual(variables["PORT"].value, "8000")
        self.assertEqual(variables["PORT"].line, 3)
        self.assertEqual(variables["DEBUG"].annotation, "bool")
        self.assertEqual(variables["DATABASE_URL"].annotation, "url")
        self.assertEqual(variables["API_TOKEN"].annotation, "secret")
        self.assertTrue(variables["API_TOKEN"].secret)
        self.assertEqual(variables["REGION"].line, 7)

    def test_sensitive_name_is_secret_without_annotation(self) -> None:
        variables = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertTrue(variables["DB_PASSWORD"].secret)
        self.assertIsNone(variables["DB_PASSWORD"].annotation)

    def test_plain_variable_is_not_secret(self) -> None:
        self.assertFalse(parse_env_example("HOST=localhost\n")["HOST"].secret)

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), {})
        self.assertEqual(parse_env_example("# nothing\n\n   \n"), {})

    def test_single_quoted_value_keeps_hash(self) -> None:
        variables = parse_env_example("NOTE='a # b'\n")
        self.assertEqual(variables["NOTE"].value, "a # b")

    def test_quoted_value_with_annotation_comment(self) -> None:
        variables = parse_env_example('PORT="80" # type: int\n')
        self.assertEqual(variables["PORT"].value, "80")
        self.assertEqual(variables["PORT"].annotation, "int")

    def test_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_env_example("PORT=80#x\n")["PORT"].value, "80#x")

    def test_empty_value_is_allowed(self) -> None:
        self.assertEqual(parse_env_example("EMPTY=\n")["EMPTY"].value, "")

    def test_annotation_types_constant(self) -> None:
        self.assertEqual(ANNOTATION_TYPES, ("int", "bool", "url", "secret"))

    def test_unknown_annotation_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_line_rejected_with_line_number(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("OK=1\nnot an assignment\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example('A="open\n')

    def test_text_after_quoted_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A='x' y\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1\nA=2\n")

    def test_non_string_template_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseFile(unittest.TestCase):
    def test_reads_and_parses_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=8000 # type: int\nAPI_KEY=abc\n")
            variables = parse_env_example_file(path)
        self.assertEqual(list(variables), ["PORT", "API_KEY"])
        self.assertEqual(variables["PORT"].annotation, "int")
        self.assertTrue(variables["API_KEY"].secret)

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(tmp, "absent.env"))

    def test_malformed_file_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("bad line\n")
            with self.assertRaises(ValueError):
                parse_env_example_file(path)


class TestValidConfig(unittest.TestCase):
    def test_good_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.missing_required, ())
        self.assertEqual(report.extra_undocumented, ())

    def test_empty_template_and_candidate_is_ok(self) -> None:
        report = check_env_contract("", {})
        self.assertTrue(report.ok)

    def test_plain_string_accepts_anything_non_empty(self) -> None:
        report = check_env_contract("NAME=x\n", {"NAME": "anything at all #!"})
        self.assertTrue(report.ok)

    def test_int_accepts_signed(self) -> None:
        report = check_env_contract("N=0 # type: int\n", {"N": "-12"})
        self.assertTrue(report.ok)

    def test_bool_accepts_case_insensitive_words(self) -> None:
        report = check_env_contract("B=x # type: bool\n", {"B": "OFF"})
        self.assertTrue(report.ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        candidate = {k: v for k, v in GOOD.items() if k != "PORT"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(report.missing_required, ("PORT",))
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        self.assertEqual(report.findings[0].variable, "PORT")
        self.assertEqual(report.findings[0].shown, "")

    def test_empty_value_counts_as_missing(self) -> None:
        candidate = dict(GOOD, REGION="")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.missing_required, ("REGION",))

    def test_all_missing(self) -> None:
        report = check_env_contract("A=1\nB=2\n", {})
        self.assertEqual(report.missing_required, ("A", "B"))
        self.assertEqual(kinds(report), [MISSING_REQUIRED, MISSING_REQUIRED])

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "ZED": "z", "BETA": "b"})
        self.assertEqual(report.extra_undocumented, ("BETA", "ZED"))
        self.assertEqual(kinds(report), [EXTRA_UNDOCUMENTED, EXTRA_UNDOCUMENTED])
        self.assertFalse(report.ok)

    def test_extra_secret_value_is_not_shown(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "STRAY_TOKEN": "leak-me-123"})
        self.assertEqual(report.extra_undocumented, ("STRAY_TOKEN",))
        self.assertNotIn("leak-me-123", repr(report))

    def test_findings_sorted_by_kind_then_name(self) -> None:
        report = check_env_contract("B=x\nA=x # type: int\n", {"A": "no", "Z": "1"})
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [(MISSING_REQUIRED, "B"), (EXTRA_UNDOCUMENTED, "Z"), (TYPE_MISMATCH, "A")],
        )


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "4.2"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.findings[0].shown, "4.2")
        self.assertFalse(report.ok)

    def test_bool_mismatch(self) -> None:
        report = check_env_contract("DEBUG=0 # type: bool\n", {"DEBUG": "maybe"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])

    def test_url_mismatch(self) -> None:
        report = check_env_contract("URL=http://x # type: url\n", {"URL": "localhost:5432"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])

    def test_url_requires_scheme_and_host(self) -> None:
        report = check_env_contract("URL=http://x # type: url\n", {"URL": "https:///path"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])

    def test_secret_type_mismatch_is_masked(self) -> None:
        report = check_env_contract("N=1 # type: int\n", {"N": "pw-very-secret"})
        self.assertEqual(report.findings[0].shown, "pw-very-secret")

    def test_secret_annotated_type_never_shows_value(self) -> None:
        report = check_env_contract("K=x # type: secret\n", {"K": "sekrit"})
        self.assertTrue(report.ok)

    def test_mismatch_on_sensitive_name_is_masked(self) -> None:
        report = check_env_contract("API_KEY=1 # type: int\n", {"API_KEY": "raw-value-zz"})
        finding = report.findings[0]
        self.assertEqual(finding.kind, TYPE_MISMATCH)
        self.assertEqual(finding.shown, MASK)
        self.assertNotIn("raw-value-zz", finding.message)

    def test_non_string_candidate_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_non_mapping_candidate_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]


class TestSecretMasking(unittest.TestCase):
    SECRET_CONFIG = "API_TOKEN=placeholder # type: secret\nDB_PASSWORD=placeholder\nSESSION_KEY=1 # type: int\n"

    def test_no_raw_secret_in_report(self) -> None:
        candidate = {
            "API_TOKEN": "tok-ABC-111",
            "DB_PASSWORD": "pw-DEF-222",
            "SESSION_KEY": "bad-GHI-333",
            "EXTRA_SECRET": "ext-JKL-444",
        }
        report = check_env_contract(self.SECRET_CONFIG, candidate)
        rendered = repr(report)
        for raw in ("tok-ABC-111", "pw-DEF-222", "bad-GHI-333", "ext-JKL-444"):
            self.assertNotIn(raw, rendered)
        mismatch = [f for f in report.findings if f.kind == TYPE_MISMATCH]
        self.assertEqual([f.variable for f in mismatch], ["SESSION_KEY"])
        self.assertEqual(mismatch[0].shown, MASK)

    def test_mismatch_on_secret_annotated_value_shows_mask(self) -> None:
        report = check_env_contract("TOK=x # type: secret\nN=1 # type: int\n", {"TOK": "a", "N": "zz"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.findings[0].shown, "zz")

    def test_mask_value_helpers(self) -> None:
        self.assertEqual(mask_value("API_KEY", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "80"), "80")
        self.assertEqual(mask_value("PORT", "80", secret=True), MASK)

    def test_sensitive_name_detection(self) -> None:
        self.assertTrue(is_sensitive_name("db_password"))
        self.assertTrue(is_sensitive_name("GITHUB_TOKEN"))
        self.assertTrue(is_sensitive_name("PRIVATE_URL"))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_report_type(self) -> None:
        self.assertIsInstance(check_env_contract("", {}), ContractReport)


if __name__ == "__main__":
    unittest.main()
