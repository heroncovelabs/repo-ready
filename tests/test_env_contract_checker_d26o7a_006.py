import os
import pathlib
import tempfile
import unittest

from repo_ready import env_contract_checker_d26o7a_006 as checker
from repo_ready.env_contract_checker_d26o7a_006 import (
    KINDS,
    MASK,
    ContractReport,
    check_env_contract,
    check_env_contract_file,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    read_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app # type: url
PORT=8000 # type: int
DEBUG=false # type: bool
API_TOKEN=changeme # type: secret
SESSION_KEY=abc123
"""

GOOD = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "8080",
    "DEBUG": "yes",
    "API_TOKEN": "tok-live-9f8e7d",
    "SESSION_KEY": "s3cr3t-session",
}


def kinds(report: ContractReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_kinds_are_unique(self) -> None:
        self.assertEqual(KINDS, ("missing_required", "extra_undocumented", "type_mismatch", "malformed_line"))

    def test_mask_constant(self) -> None:
        self.assertEqual(MASK, "***")


class TestParsing(unittest.TestCase):
    def test_comments_blank_lines_and_export_are_handled(self) -> None:
        entries, findings = parse_env_example("# note\n\nexport PORT=80\n")
        self.assertEqual(findings, ())
        self.assertEqual(entries["PORT"].value, "80")
        self.assertEqual(entries["PORT"].line, 3)

    def test_quoted_value_keeps_hash_and_inline_comment_is_dropped(self) -> None:
        entries, _ = parse_env_example("A='x # y'\nB=\"z\" # trailing\nC=1 # type: int\n")
        self.assertEqual(entries["A"].value, "x # y")
        self.assertEqual(entries["B"].value, "z")
        self.assertEqual(entries["C"].value, "1")
        self.assertEqual(entries["C"].annotation, "int")

    def test_annotations_are_normalised(self) -> None:
        entries, findings = parse_env_example(
            "A=1 # type: int\nB=x # type: bool\nC=u # type: url\nD=s # type: secret\nE=plain\n"
        )
        self.assertEqual(findings, ())
        self.assertEqual([entries[k].annotation for k in "ABCDE"], ["int", "bool", "url", "secret", None])

    def test_unknown_annotation_is_malformed(self) -> None:
        entries, findings = parse_env_example("A=1 # type: float\n")
        self.assertEqual(entries, {})
        self.assertEqual([f.kind for f in findings], ["malformed_line"])
        self.assertEqual(findings[0].line, 1)

    def test_malformed_lines(self) -> None:
        text = "not an assignment\n1BAD=x\nQUOTE=\"open\nTRAIL='a' b\nOK=1\n"
        entries, findings = parse_env_example(text)
        self.assertEqual([f.line for f in findings], [1, 2, 3, 4])
        self.assertEqual({f.kind for f in findings}, {"malformed_line"})
        self.assertEqual(set(entries), {"OK"})

    def test_first_definition_wins(self) -> None:
        entries, _ = parse_env_example("PORT=80\nPORT=90\n")
        self.assertEqual(entries["PORT"].value, "80")
        self.assertEqual(entries["PORT"].line, 1)

    def test_bom_and_crlf_are_tolerated(self) -> None:
        entries, findings = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual(findings, ())
        self.assertEqual(set(entries), {"A", "B"})

    def test_empty_text(self) -> None:
        self.assertEqual(parse_env_example(""), ({}, ()))

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")

    def test_secret_flag_from_annotation_and_name(self) -> None:
        entries, _ = parse_env_example("PLAIN=1 # type: secret\nDB_PASSWORD=x\nPORT=80\n")
        self.assertTrue(entries["PLAIN"].secret)
        self.assertTrue(entries["DB_PASSWORD"].secret)
        self.assertFalse(entries["PORT"].secret)


class TestSensitiveNames(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["API_TOKEN", "db_password", "CLIENT_SECRET", "AWS_API_KEY", "PRIVATE_KEY", "DB_PASSWD", "MY_CREDENTIAL"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_non_sensitive_names(self) -> None:
        for name in ["PORT", "DATABASE_URL", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2"), MASK)
        self.assertEqual(mask_value(""), MASK)
        self.assertEqual(mask_value(None), "")


class TestValidConfigs(unittest.TestCase):
    def test_valid_candidate_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, GOOD)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.checked), (5, 5))

    def test_empty_template_and_empty_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.checked), (0, 0))

    def test_empty_value_is_not_type_checked(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": ""})
        self.assertEqual(report.findings, ())

    def test_untyped_key_accepts_any_value(self) -> None:
        report = check_env_contract("NAME=x\n", {"NAME": "anything at all"})
        self.assertTrue(report.ok)

    def test_deterministic(self) -> None:
        first = check_env_contract(EXAMPLE, {"PORT": "x", "EXTRA": "1"}).to_dict()
        second = check_env_contract(EXAMPLE, dict(reversed(list({"PORT": "x", "EXTRA": "1"}.items())))).to_dict()
        self.assertEqual(first, second)


class TestMissingAndExtraKeys(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        candidate = {k: v for k, v in GOOD.items() if k != "PORT"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(kinds(report), ["missing_required"])
        finding = report.findings[0]
        self.assertEqual((finding.variable, finding.line), ("PORT", 3))
        self.assertIsNone(finding.value)
        self.assertFalse(report.ok)
        self.assertEqual(report.checked, 4)

    def test_all_keys_missing(self) -> None:
        report = check_env_contract(EXAMPLE, {})
        self.assertEqual(kinds(report), ["missing_required"] * 5)
        self.assertEqual(report.checked, 0)

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract(EXAMPLE, {**GOOD, "EXTRA_FLAG": "on"})
        self.assertEqual(kinds(report), ["extra_undocumented"])
        finding = report.findings[0]
        self.assertEqual((finding.variable, finding.line), ("EXTRA_FLAG", 0))
        self.assertIsNone(finding.value)

    def test_extra_secret_like_key_value_is_not_shown(self) -> None:
        report = check_env_contract("", {"ROGUE_TOKEN": "leak-me-123"})
        self.assertEqual(kinds(report), ["extra_undocumented"])
        self.assertNotIn("leak-me-123", str(report.to_dict()))

    def test_findings_sorted_by_kind_then_variable(self) -> None:
        template = "B=1\nA=1 # type: int\nbad line\n"
        report = check_env_contract(template, {"A": "x", "Z": "1"})
        # Order follows KINDS: missing, extra, type mismatch, malformed.
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [
                ("missing_required", "B"),
                ("extra_undocumented", "Z"),
                ("type_mismatch", "A"),
                ("malformed_line", ""),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def test_bad_int(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "4.2"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual(report.findings[0].message, "PORT is not a valid int")
        self.assertEqual(report.findings[0].value, "4.2")
        self.assertEqual(report.findings[0].line, 1)

    def test_bad_bool(self) -> None:
        report = check_env_contract("DEBUG=false # type: bool\n", {"DEBUG": "maybe"})
        self.assertEqual(kinds(report), ["type_mismatch"])

    def test_bad_url(self) -> None:
        report = check_env_contract("URL=x # type: url\n", {"URL": "localhost:8000"})
        self.assertEqual(kinds(report), ["type_mismatch"])

    def test_valid_types_accepted(self) -> None:
        template = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        report = check_env_contract(template, {"N": "-42", "B": "Off", "U": "http://h.io"})
        self.assertEqual(report.findings, ())

    def test_boundary_integer_forms(self) -> None:
        template = "N=1 # type: int\n"
        self.assertTrue(check_env_contract(template, {"N": "+7"}).ok)
        self.assertFalse(check_env_contract(template, {"N": " 7"}).ok)
        self.assertFalse(check_env_contract(template, {"N": "7e2"}).ok)

    def test_url_without_host_is_rejected(self) -> None:
        self.assertFalse(check_env_contract("U=x # type: url\n", {"U": "https://"}).ok)
        self.assertFalse(check_env_contract("U=x # type: url\n", {"U": "://host"}).ok)

    def test_mismatch_and_missing_both_reported(self) -> None:
        report = check_env_contract("A=1 # type: int\nB=1 # type: int\n", {"A": "z"})
        self.assertEqual(kinds(report), ["missing_required", "type_mismatch"])
        self.assertEqual(report.checked, 1)


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_is_never_type_checked_or_shown(self) -> None:
        report = check_env_contract("TOKEN_NAME=x # type: secret\n", {"TOKEN_NAME": "raw-secret-value"})
        self.assertEqual(report.findings, ())

    def test_sensitive_name_with_int_type_is_masked(self) -> None:
        report = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": "hunter2"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn("hunter2", str(report.to_dict()))

    def test_plain_type_mismatch_value_is_shown(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "oops"})
        self.assertEqual(report.findings[0].value, "oops")

    def test_secret_value_never_appears_in_any_output(self) -> None:
        secret = "s3cr3t-raw-value-XYZ"
        template = (
            "API_TOKEN=changeme # type: secret\n"
            "PASSWORD=x # type: int\n"
            "PORT=80 # type: int\n"
        )
        candidate = {"API_TOKEN": secret, "PASSWORD": secret, "PORT": "9", "EXTRA_SECRET": secret}
        report = check_env_contract(template, candidate)
        self.assertNotIn(secret, repr(report))
        self.assertNotIn(secret, str(report.to_dict()))
        for finding in report.findings:
            self.assertNotIn(secret, finding.message)

    def test_secret_template_value_not_echoed_when_malformed(self) -> None:
        entries, findings = parse_env_example('API_KEY="pasted-secret\n')
        self.assertEqual(entries, {})
        self.assertNotIn("pasted-secret", findings[0].message)

    def test_to_dict_shape(self) -> None:
        report = check_env_contract(EXAMPLE, {"PORT": "x"})
        data = report.to_dict()
        self.assertEqual(set(data), {"ok", "documented", "checked", "findings"})
        self.assertFalse(data["ok"])
        self.assertEqual(data["documented"], 5)
        self.assertEqual(data["checked"], 1)


class TestFilePaths(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name: str, text: str) -> str:
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_read_env_example_returns_file_text(self) -> None:
        path = self.write(".env.example", "PORT=80 # type: int\n")
        self.assertEqual(read_env_example(path), "PORT=80 # type: int\n")

    def test_read_env_example_accepts_pathlib_path(self) -> None:
        path = pathlib.Path(self.write(".env.example", "A=1\n"))
        self.assertEqual(read_env_example(path), "A=1\n")

    def test_check_file_valid_and_invalid(self) -> None:
        path = self.write(".env.example", "PORT=80 # type: int\nTOKEN=x # type: secret\n")
        self.assertTrue(check_env_contract_file(path, {"PORT": "81", "TOKEN": "v"}).ok)
        report = check_env_contract_file(path, {"PORT": "eighty", "TOKEN": "raw-value-1"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertNotIn("raw-value-1", str(report.to_dict()))

    def test_empty_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            read_env_example("")
        with self.assertRaises(ValueError):
            check_env_contract_file("", {})

    def test_non_path_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            read_env_example(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract_file(42, {})  # type: ignore[arg-type]

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            read_env_example(os.path.join(self.tmp.name, "absent.env"))


class TestInputErrors(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_candidate_keys_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]

    def test_template_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
