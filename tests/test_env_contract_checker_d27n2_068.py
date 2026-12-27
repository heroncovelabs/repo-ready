import unittest

import tempfile
from pathlib import Path

from repo_ready.env_contract_checker_d27n2_068 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Runtime settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://db.local/app" # type: url
API_TOKEN=changeme # type: secret
OPTIONAL_HOST=
"""


def kinds(result):
    return [f.kind for f in result.findings]


class TestParse(unittest.TestCase):
    def test_parses_entries_in_order(self) -> None:
        entries = parse_env_example(TEMPLATE)
        self.assertEqual(
            [(e.name, e.type, e.required, e.value, e.line) for e in entries],
            [
                ("APP_NAME", "str", True, "demo", 2),
                ("PORT", "int", True, "8080", 3),
                ("DEBUG", "bool", True, "false", 4),
                ("DATABASE_URL", "url", True, "postgres://db.local/app", 5),
                ("API_TOKEN", "secret", True, "changeme", 6),
                ("OPTIONAL_HOST", "str", False, "", 7),
            ],
        )

    def test_comments_blank_lines_and_export_prefix(self) -> None:
        entries = parse_env_example("\n# c\n\nexport PORT=1 # type: int\n")
        self.assertEqual([(e.name, e.type, e.value) for e in entries], [("PORT", "int", "1")])

    def test_single_quoted_value_keeps_hash(self) -> None:
        (entry,) = parse_env_example("GREETING='a # b' # type: str\n")
        self.assertEqual(entry.value, "a # b")

    def test_unquoted_value_stops_at_inline_comment(self) -> None:
        (entry,) = parse_env_example("NAME=value # just a note\n")
        self.assertEqual(entry.value, "value")
        self.assertEqual(entry.type, "str")

    def test_annotation_is_case_insensitive(self) -> None:
        (entry,) = parse_env_example("PORT=1 # TYPE: INT\n")
        self.assertEqual(entry.type, "int")

    def test_first_definition_wins(self) -> None:
        entries = parse_env_example("A=1 # type: int\nA=oops\n")
        self.assertEqual([(e.name, e.value, e.line) for e in entries], [("A", "1", 1)])

    def test_bom_is_stripped(self) -> None:
        (entry,) = parse_env_example("\ufeffA=1\n")
        self.assertEqual(entry.name, "A")

    def test_empty_template(self) -> None:
        self.assertEqual(parse_env_example(""), ())

    def test_malformed_line_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "line 1"):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example('A="x" trailing\n')

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unknown type annotation 'float'"):
            parse_env_example("A=1 # type: float\n")

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example(None)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_fully_valid_config_is_ok(self) -> None:
        result = check_env_contract(
            TEMPLATE,
            {
                "APP_NAME": "demo",
                "PORT": "8080",
                "DEBUG": "yes",
                "DATABASE_URL": "https://db.example.com/x",
                "API_TOKEN": "s3cret",
                "OPTIONAL_HOST": "",
            },
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, ())
        self.assertEqual(result.errors, 0)
        self.assertEqual(result.warnings, 0)
        self.assertEqual(result.documented, 6)
        self.assertEqual(result.checked, 6)

    def test_optional_key_may_be_absent(self) -> None:
        result = check_env_contract("A=\n", {})
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, ())

    def test_empty_template_and_empty_candidate(self) -> None:
        result = check_env_contract("", {})
        self.assertTrue(result.ok)
        self.assertEqual(result.documented, 0)
        self.assertEqual(result.checked, 0)

    def test_int_boundaries(self) -> None:
        for good in ("0", "-1", "+7", "00042"):
            with self.subTest(value=good):
                self.assertTrue(check_env_contract("N=1 # type: int\n", {"N": good}).ok)
        for bad in ("1.5", "1e3", " 1", "x"):
            with self.subTest(value=bad):
                result = check_env_contract("N=1 # type: int\n", {"N": bad})
                self.assertEqual(kinds(result), [TYPE_MISMATCH])

    def test_bool_words(self) -> None:
        for good in ("true", "FALSE", "1", "0", "yes", "No", "on", "OFF"):
            with self.subTest(value=good):
                self.assertTrue(check_env_contract("B=x # type: bool\n", {"B": good}).ok)
        result = check_env_contract("B=x # type: bool\n", {"B": "maybe"})
        self.assertEqual(kinds(result), [TYPE_MISMATCH])

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertTrue(check_env_contract("U=x # type: url\n", {"U": "http://a.b"}).ok)
        for bad in ("example.com", "http://", "://x"):
            with self.subTest(value=bad):
                result = check_env_contract("U=x # type: url\n", {"U": bad})
                self.assertEqual(kinds(result), [TYPE_MISMATCH])


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key_is_error(self) -> None:
        result = check_env_contract("A=1 # type: int\nB=x\n", {"A": "2"})
        self.assertFalse(result.ok)
        self.assertEqual(kinds(result), [MISSING])
        finding = result.findings[0]
        self.assertEqual((finding.variable, finding.line, finding.severity), ("B", 2, "error"))
        self.assertIsNone(finding.value)
        self.assertEqual(result.errors, 1)

    def test_missing_secret_reported_without_value(self) -> None:
        result = check_env_contract("API_TOKEN=abc123\n", {})
        self.assertEqual(kinds(result), [MISSING])
        self.assertNotIn("abc123", repr(result))

    def test_extra_key_is_warning_and_keeps_ok(self) -> None:
        result = check_env_contract("A=1 # type: int\n", {"A": "1", "ZED": "hi"})
        self.assertTrue(result.ok)
        self.assertEqual(kinds(result), [EXTRA])
        finding = result.findings[0]
        self.assertEqual((finding.variable, finding.line, finding.severity), ("ZED", 0, "warning"))
        self.assertEqual(finding.value, "hi")
        self.assertEqual(result.warnings, 1)

    def test_extra_keys_are_sorted(self) -> None:
        result = check_env_contract("", {"ZED": "1", "ALPHA": "2"})
        self.assertEqual([f.variable for f in result.findings], ["ALPHA", "ZED"])

    def test_findings_ordered_by_kind_then_name(self) -> None:
        template = "B=x\nA=x\nN=1 # type: int\n"
        result = check_env_contract(template, {"N": "bad", "EXTRA_ONE": "v"})
        self.assertEqual(
            [(f.kind, f.variable) for f in result.findings],
            [
                (MISSING, "A"),
                (MISSING, "B"),
                (TYPE_MISMATCH, "N"),
                (EXTRA, "EXTRA_ONE"),
            ],
        )

    def test_empty_string_for_required_key_is_checked(self) -> None:
        result = check_env_contract("N=1 # type: int\n", {"N": ""})
        self.assertEqual(kinds(result), [TYPE_MISMATCH])

    def test_empty_string_for_optional_typed_key_is_allowed(self) -> None:
        result = check_env_contract("N= # type: int\n", {"N": ""})
        self.assertTrue(result.ok)


class TestTypeErrors(unittest.TestCase):
    def test_type_mismatch_is_error_with_line(self) -> None:
        result = check_env_contract("\nPORT=80 # type: int\n", {"PORT": "eighty"})
        (finding,) = result.findings
        self.assertEqual(finding.kind, TYPE_MISMATCH)
        self.assertEqual((finding.severity, finding.line), ("error", 2))
        self.assertEqual(finding.message, "PORT is not a valid int")
        self.assertEqual(finding.value, "eighty")
        self.assertFalse(result.ok)

    def test_type_mismatch_message_does_not_quote_template_value(self) -> None:
        result = check_env_contract("PORT=80 # type: int\n", {"PORT": "bad"})
        self.assertNotIn("80", result.findings[0].message)


class TestSecretMasking(unittest.TestCase):
    RAW = "hunter2-do-not-leak"

    def test_secret_annotated_valid_value_produces_no_finding(self) -> None:
        result = check_env_contract("KEY=x # type: secret\n", {"KEY": self.RAW})
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, ())

    def test_url_mismatch_on_plain_name_is_shown_and_secret_is_masked(self) -> None:
        result = check_env_contract("N=1 # type: url\nTOKEN=x # type: url\n", {"N": "nope", "TOKEN": self.RAW})
        by_name = {f.variable: f.value for f in result.findings}
        self.assertEqual(by_name["N"], "nope")
        self.assertEqual(by_name["TOKEN"], MASK)
        self.assertNotIn(self.RAW, repr(result))

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        result = check_env_contract("DB_PASSWORD=x # type: url\n", {"DB_PASSWORD": self.RAW})
        (finding,) = result.findings
        self.assertEqual(finding.value, MASK)
        self.assertNotIn(self.RAW, repr(result.to_dict()))

    def test_secret_annotation_masks_non_sensitive_name(self) -> None:
        result = check_env_contract("CRED=x # type: secret\nPORT=1 # type: int\n", {"CRED": self.RAW, "PORT": "p"})
        by_name = {f.variable: f.value for f in result.findings}
        self.assertEqual(by_name["PORT"], "p")
        self.assertNotIn(self.RAW, repr(result))
        self.assertEqual(
            check_env_contract("CRED=x # type: secret\n", {"CRED": self.RAW}).findings,
            (),
        )

    def test_sensitive_extra_key_is_masked(self) -> None:
        result = check_env_contract("", {"GITHUB_TOKEN": self.RAW, "LOG_LEVEL": "debug"})
        by_name = {f.variable: f.value for f in result.findings}
        self.assertEqual(by_name["GITHUB_TOKEN"], MASK)
        self.assertEqual(by_name["LOG_LEVEL"], "debug")
        self.assertNotIn(self.RAW, repr(result.to_dict()))

    def test_to_dict_contains_no_raw_secret(self) -> None:
        template = "API_KEY=x # type: int\nSECRET_NAME=y # type: secret\n"
        result = check_env_contract(template, {"API_KEY": self.RAW, "SECRET_NAME": self.RAW})
        dumped = repr(result.to_dict())
        self.assertNotIn(self.RAW, dumped)
        self.assertIn(MASK, dumped)
        self.assertFalse(result.to_dict()["ok"])
        self.assertEqual(result.to_dict()["errors"], 1)
        self.assertEqual(result.to_dict()["documented"], 2)

    def test_mask_value_helper(self) -> None:
        self.assertEqual(mask_value("PORT", "8080", False), "8080")
        self.assertEqual(mask_value("PORT", "8080", True), MASK)
        self.assertEqual(mask_value("DB_PASSWORD", "pw", False), MASK)

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_TOKEN", "db_password", "Client_Secret", "PRIVATE_KEY", "AWS_CREDENTIAL", "APIKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_entry_property(self) -> None:
        entries = parse_env_example("A=1 # type: secret\nDB_PASSWORD=x\nPORT=1 # type: int\n")
        self.assertEqual([e.sensitive for e in entries], [True, True, False])


class TestLoadEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_loads_entries_from_file_path(self) -> None:
        path = self.root / ".env.example"
        path.write_text("PORT=8080 # type: int\nAPI_TOKEN=x # type: secret\n", encoding="utf-8")
        entries = load_env_example(str(path))
        self.assertEqual([(e.name, e.type) for e in entries], [("PORT", "int"), ("API_TOKEN", "secret")])

    def test_accepts_path_object(self) -> None:
        path = self.root / "example.env"
        path.write_text("A=\n", encoding="utf-8")
        (entry,) = load_env_example(path)
        self.assertEqual((entry.name, entry.required), ("A", False))

    def test_missing_file_raises(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "cannot read template file"):
            load_env_example(self.root / "absent.env")

    def test_non_utf8_file_raises(self) -> None:
        path = self.root / "bad.env"
        path.write_bytes(b"A=\xff\xfe\n")
        with self.assertRaises(EnvContractError):
            load_env_example(path)

    def test_malformed_file_raises(self) -> None:
        path = self.root / "malformed.env"
        path.write_text("not valid\n", encoding="utf-8")
        with self.assertRaises(EnvContractError):
            load_env_example(path)


class TestAwkwardCases(unittest.TestCase):
    def test_empty_required_secret_is_checked_not_missing(self) -> None:
        result = check_env_contract("TOKEN=abc # type: secret\nPORT=1 # type: int\n", {"TOKEN": "", "PORT": "1"})
        self.assertEqual(result.findings, ())
        self.assertTrue(result.ok)

    def test_last_documented_key_missing_is_reported(self) -> None:
        result = check_env_contract("A=1\nB=2 # type: int\nZ=3 # type: bool\n", {"A": "x", "B": "2"})
        self.assertEqual([(f.kind, f.variable, f.line) for f in result.findings], [(MISSING, "Z", 3)])

    def test_extra_key_and_type_error_on_same_run(self) -> None:
        result = check_env_contract("N=1 # type: int\n", {"N": "x", "NEW_ONE": "y"})
        self.assertEqual(
            [(f.kind, f.variable) for f in result.findings],
            [(TYPE_MISMATCH, "N"), (EXTRA, "NEW_ONE")],
        )
        self.assertFalse(result.ok)


class TestCandidateValidation(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "mapping"):
            check_env_contract("A=1\n", ["A=1"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "must be a string"):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_candidate_names_must_be_identifiers(self) -> None:
        for bad in ("1BAD", "has-dash", ""):
            with self.subTest(name=bad), self.assertRaises(EnvContractError):
                check_env_contract("", {bad: "x"})

    def test_candidate_name_must_be_string(self) -> None:
        with self.assertRaises(EnvContractError):
            check_env_contract("", {3: "x"})  # type: ignore[dict-item]

    def test_checked_counts_candidate_keys(self) -> None:
        self.assertEqual(check_env_contract("", {"A": "1", "B": "2"}).checked, 2)


if __name__ == "__main__":
    unittest.main()
