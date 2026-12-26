import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.env_contract_checker_d25o6a_154 import (
    ANNOTATION_TYPES,
    ISSUE_KINDS,
    MASK,
    ContractCheckResult,
    ContractIssue,
    check_env_contract,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# application settings
PORT=8080  # type: int
DEBUG=false  # type: bool
SITE=https://example.com  # type: url
API_TOKEN=placeholder  # type: secret
NAME=demo
OPT=
"""

VALID = {
    "PORT": "8080",
    "DEBUG": "yes",
    "SITE": "https://service.test/app",
    "API_TOKEN": "s3cr3t-value",
    "NAME": "demo",
}


def kinds(result: ContractCheckResult) -> list[str]:
    return [issue.kind for issue in result.issues]


class TestModuleSurface(unittest.TestCase):
    def test_issue_kinds_order(self) -> None:
        self.assertEqual(ISSUE_KINDS, ("missing_required", "extra_key", "type_mismatch"))

    def test_annotation_aliases(self) -> None:
        self.assertEqual(
            ANNOTATION_TYPES,
            {"int": "int", "integer": "int", "bool": "bool", "boolean": "bool", "url": "url", "secret": "secret"},
        )

    def test_mask_constant(self) -> None:
        self.assertEqual(MASK, "********")


class TestParsing(unittest.TestCase):
    def test_entries_in_file_order_with_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(e.name, e.value, e.annotation, e.line) for e in entries],
            [
                ("PORT", "8080", "int", 2),
                ("DEBUG", "false", "bool", 3),
                ("SITE", "https://example.com", "url", 4),
                ("API_TOKEN", "placeholder", "secret", 5),
                ("NAME", "demo", None, 6),
                ("OPT", "", None, 7),
            ],
        )

    def test_aliases_are_canonicalised(self) -> None:
        entries = parse_env_example("A=1  # type: integer\nB=x  # type: Boolean\n")
        self.assertEqual([e.annotation for e in entries], ["int", "bool"])

    def test_comments_blank_lines_and_export_prefix(self) -> None:
        entries = parse_env_example("\n# note\n   \nexport HOST=localhost\n")
        self.assertEqual([(e.name, e.value, e.line) for e in entries], [("HOST", "localhost", 4)])

    def test_quoted_values_keep_hash_and_spaces(self) -> None:
        entries = parse_env_example("A=\"x y # z\"\nB='p q'  # type: secret\n")
        self.assertEqual([(e.name, e.value, e.annotation) for e in entries], [("A", "x y # z", None), ("B", "p q", "secret")])

    def test_inline_comment_without_annotation_is_stripped(self) -> None:
        entries = parse_env_example("PORT=80 # http port\n")
        self.assertEqual(entries[0].value, "80")
        self.assertIsNone(entries[0].annotation)

    def test_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_env_example("A=80#x\n")[0].value, "80#x")

    def test_bom_is_tolerated(self) -> None:
        entries = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual([(e.name, e.value) for e in entries], [("A", "1"), ("B", "2")])

    def test_empty_text_has_no_entries(self) -> None:
        self.assertEqual(parse_env_example(""), ())

    def test_malformed_line_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("A=\"open\n")

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("A='a' b\n")

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type annotation"):
            parse_env_example("A=1  # type: list\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2 defines A again"):
            parse_env_example("A=1\nA=2\n")

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_entry_is_frozen(self) -> None:
        entry = parse_env_example("A=1\n")[0]
        with self.assertRaises(FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]


class TestParsingFile(unittest.TestCase):
    def test_reads_file_path_and_matches_text_parse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))
            self.assertEqual(parse_env_example_file(str(path)), parse_env_example(EXAMPLE))

    def test_empty_file_has_no_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("", encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), ())

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(Path(tmp) / "absent.env")

    def test_non_path_argument_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]

    def test_malformed_file_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("oops\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                parse_env_example_file(path)


class TestMasking(unittest.TestCase):
    def test_sensitive_name_is_masked(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("db_password", "abc"), MASK)
        self.assertEqual(mask_value("SIGNING_KEY", "abc"), MASK)

    def test_secret_annotation_is_masked(self) -> None:
        self.assertEqual(mask_value("PLAIN", "abc", "secret"), MASK)

    def test_plain_name_is_not_masked(self) -> None:
        self.assertEqual(mask_value("PORT", "8080"), "8080")
        self.assertEqual(mask_value("MONKEY", "banana"), "banana")

    def test_none_stays_none(self) -> None:
        self.assertIsNone(mask_value("API_TOKEN", None))

    def test_non_string_name_raises(self) -> None:
        with self.assertRaises(TypeError):
            mask_value(1, "x")  # type: ignore[arg-type]

    def test_entry_sensitive_property(self) -> None:
        entries = parse_env_example("API_TOKEN=x\nPORT=1  # type: int\n")
        self.assertEqual([e.sensitive for e in entries], [True, False])


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_has_no_issues(self) -> None:
        result = check_env_contract(EXAMPLE, VALID)
        self.assertEqual(result.issues, ())
        self.assertTrue(result.ok)
        self.assertEqual((result.checked, result.documented), (5, 6))

    def test_optional_empty_example_may_be_absent(self) -> None:
        result = check_env_contract("OPT=\n", {})
        self.assertEqual(result.issues, ())

    def test_empty_example_and_candidate(self) -> None:
        result = check_env_contract("", {})
        self.assertTrue(result.ok)
        self.assertEqual((result.checked, result.documented), (0, 0))

    def test_boolean_spellings_accepted(self) -> None:
        for value in ["true", "FALSE", "1", "0", "yes", "No", "on", "OFF"]:
            with self.subTest(value=value):
                result = check_env_contract("DEBUG=false  # type: bool\n", {"DEBUG": value})
                self.assertEqual(result.issues, ())

    def test_integer_with_sign_accepted(self) -> None:
        result = check_env_contract("N=0  # type: int\n", {"N": "-42"})
        self.assertEqual(result.issues, ())


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "API_TOKEN")}
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(kinds(result), ["missing_required", "missing_required"])
        self.assertEqual([i.variable for i in result.issues], ["API_TOKEN", "PORT"])
        self.assertIsNone(result.issues[0].masked_value)
        self.assertFalse(result.ok)

    def test_missing_message_does_not_show_example_value(self) -> None:
        result = check_env_contract("API_TOKEN=placeholder\n", {})
        self.assertEqual(
            result.issues,
            (
                ContractIssue(
                    "missing_required",
                    "API_TOKEN",
                    "API_TOKEN is required by .env.example but missing from the environment",
                ),
            ),
        )
        self.assertNotIn("placeholder", result.issues[0].message)

    def test_extra_undocumented_plain_key_shows_value(self) -> None:
        result = check_env_contract("A=1\n", {"A": "1", "LOG_LEVEL": "debug"})
        self.assertEqual(kinds(result), ["extra_key"])
        self.assertEqual(result.issues[0].variable, "LOG_LEVEL")
        self.assertEqual(result.issues[0].masked_value, "debug")

    def test_extra_sensitive_key_is_masked(self) -> None:
        result = check_env_contract("A=1\n", {"A": "1", "LEGACY_TOKEN": "tok-9f8e7d"})
        self.assertEqual(kinds(result), ["extra_key"])
        self.assertEqual(result.issues[0].masked_value, MASK)
        self.assertNotIn("tok-9f8e7d", result.issues[0].message)

    def test_extra_keys_sorted_by_name(self) -> None:
        result = check_env_contract("", {"ZED": "1", "ALPHA": "2"})
        self.assertEqual([i.variable for i in result.issues], ["ALPHA", "ZED"])


class TestTypeMismatch(unittest.TestCase):
    def test_bad_integer(self) -> None:
        result = check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"})
        self.assertEqual(kinds(result), ["type_mismatch"])
        issue = result.issues[0]
        self.assertEqual(issue.variable, "PORT")
        self.assertEqual(issue.message, "PORT must be a valid int")
        self.assertEqual(issue.masked_value, "eighty")

    def test_float_is_not_integer(self) -> None:
        result = check_env_contract("N=1  # type: int\n", {"N": "4.2"})
        self.assertEqual(kinds(result), ["type_mismatch"])

    def test_bad_boolean(self) -> None:
        result = check_env_contract(EXAMPLE, {**VALID, "DEBUG": "maybe"})
        self.assertEqual(kinds(result), ["type_mismatch"])
        self.assertEqual(result.issues[0].message, "DEBUG must be a valid bool")

    def test_bad_url_without_scheme_or_host(self) -> None:
        for value in ["example.com", "https://", "://nohost"]:
            with self.subTest(value=value):
                result = check_env_contract("SITE=x  # type: url\n", {"SITE": value})
                self.assertEqual(kinds(result), ["type_mismatch"])

    def test_empty_value_for_typed_key_is_mismatch(self) -> None:
        result = check_env_contract("PORT=1  # type: int\n", {"PORT": ""})
        self.assertEqual(kinds(result), ["type_mismatch"])

    def test_untyped_key_is_never_type_mismatch(self) -> None:
        result = check_env_contract("NAME=demo\n", {"NAME": "anything at all"})
        self.assertEqual(result.issues, ())

    def test_sensitive_mismatch_is_masked(self) -> None:
        result = check_env_contract("DB_PASSWORD=x  # type: int\n", {"DB_PASSWORD": "hunter2x"})
        self.assertEqual(kinds(result), ["type_mismatch"])
        issue = result.issues[0]
        self.assertEqual(issue.masked_value, MASK)
        self.assertNotIn("hunter2x", issue.message)
        self.assertNotIn("hunter2x", str(issue.masked_value))


class TestSecretMasking(unittest.TestCase):
    def test_no_raw_secret_in_any_issue(self) -> None:
        candidate = {
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SITE": "nope",
            "API_TOKEN": "RAW-SECRET-VALUE",
            "EXTRA_PASSWORD": "RAW-EXTRA-VALUE",
        }
        result = check_env_contract(EXAMPLE, candidate)
        rendered = repr(result.issues)
        self.assertNotIn("RAW-SECRET-VALUE", rendered)
        self.assertNotIn("RAW-EXTRA-VALUE", rendered)
        self.assertEqual(
            [i.masked_value for i in result.issues if i.variable == "EXTRA_PASSWORD"],
            [MASK],
        )

    def test_secret_annotated_value_never_type_checked_or_shown(self) -> None:
        result = check_env_contract("PLAIN=x  # type: secret\n", {"PLAIN": "shown-nowhere"})
        self.assertEqual(result.issues, ())
        result = check_env_contract("PLAIN=x  # type: secret\n", {})
        self.assertNotIn("shown-nowhere", repr(result.issues))


class TestOrderingAndErrors(unittest.TestCase):
    def test_issues_sorted_by_kind_then_variable(self) -> None:
        example = "B=1\nN=1  # type: int\nA=1\n"
        result = check_env_contract(example, {"N": "x", "ZZ": "1", "AA": "2"})
        self.assertEqual(
            [(i.kind, i.variable) for i in result.issues],
            [
                ("missing_required", "A"),
                ("missing_required", "B"),
                ("extra_key", "AA"),
                ("extra_key", "ZZ"),
                ("type_mismatch", "N"),
            ],
        )

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", [("A", "1")])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_candidate_keys_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]

    def test_malformed_example_propagates_value_error(self) -> None:
        with self.assertRaises(ValueError):
            check_env_contract("broken line\n", {})

    def test_result_is_frozen_and_ok_property(self) -> None:
        result = check_env_contract("A=1\n", {"A": "1"})
        self.assertTrue(result.ok)
        with self.assertRaises(FrozenInstanceError):
            result.checked = 9  # type: ignore[misc]
        issue = ContractIssue("extra_key", "B", "msg")
        self.assertIsNone(issue.masked_value)


if __name__ == "__main__":
    unittest.main()
