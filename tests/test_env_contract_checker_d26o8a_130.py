import os
import tempfile
import unittest

from repo_ready import env_contract_checker_d26o8a_130 as checker
from repo_ready.env_contract_checker_d26o8a_130 import (
    MASK,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
export DEBUG=false   # type: bool
APP_NAME="Repo Ready"
API_TOKEN=abc123  # type: secret
"""


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_mask_constant(self) -> None:
        self.assertEqual(MASK, "********")


class TestParsing(unittest.TestCase):
    def test_parses_entries_in_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(e.name, e.value, e.type, e.line) for e in entries],
            [
                ("DATABASE_URL", "postgres://localhost:5432/app", "url", 2),
                ("PORT", "8000", "int", 3),
                ("DEBUG", "false", "bool", 4),
                ("APP_NAME", "Repo Ready", "str", 5),
                ("API_TOKEN", "abc123", "secret", 6),
            ],
        )

    def test_quoted_hash_is_literal(self) -> None:
        entries = parse_env_example("TOKEN='abc # def'\n")
        self.assertEqual(entries[0].value, "abc # def")
        self.assertEqual(entries[0].type, "str")

    def test_hash_without_space_is_part_of_value(self) -> None:
        entries = parse_env_example("PORT=80#http\n")
        self.assertEqual(entries[0].value, "80#http")

    def test_empty_value_and_blank_text(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        entries = parse_env_example("EMPTY=\n")
        self.assertEqual((entries[0].name, entries[0].value), ("EMPTY", ""))

    def test_secret_annotation_is_parsed_as_secret(self) -> None:
        entries = parse_env_example("API_KEY=abc  # type: secret\n")
        self.assertEqual(entries[0].type, "secret")
        self.assertTrue(entries[0].sensitive)

    def test_bool_and_url_annotations_are_parsed(self) -> None:
        entries = parse_env_example("DEBUG=0  # type: bool\nHOME_URL=https://x.io  # type: url\n")
        self.assertEqual([e.type for e in entries], ["bool", "url"])

    def test_parse_file_reads_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(EXAMPLE)
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))

    def test_parse_file_missing_path_raises_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(directory, "missing.env"))

    def test_parse_file_malformed_content_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("bad line\n")
            with self.assertRaises(EnvContractError):
                parse_env_example_file(path)

    def test_unknown_annotation_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("PORT=1  # type: float\n")

    def test_malformed_lines_are_rejected(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", 'QUOTE="open\n', "TRAIL='a' b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(EnvContractError):
                    parse_env_example(text)

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("A=1\nB=2\nA=3\n")
        self.assertIn("line 3", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_non_string_template_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_error_message_does_not_echo_value(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example('SECRET_KEY="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))


class TestValidConfig(unittest.TestCase):
    def test_matching_candidate_is_ok(self) -> None:
        candidate = {
            "DATABASE_URL": "postgres://db/app",
            "PORT": "8080",
            "DEBUG": "yes",
            "APP_NAME": "anything",
            "API_TOKEN": "xyz",
        }
        result = check_env_contract(EXAMPLE, candidate)
        self.assertTrue(result.ok)
        self.assertEqual(result.missing, ())
        self.assertEqual(result.extra, ())
        self.assertEqual(result.type_errors, ())
        self.assertEqual(result.diagnostics(), ())

    def test_accepts_parsed_template(self) -> None:
        entries = parse_env_example("PORT=1 # type: int\n")
        self.assertTrue(check_env_contract(entries, {"PORT": "-5"}).ok)

    def test_empty_template_and_candidate(self) -> None:
        result = check_env_contract("", {})
        self.assertTrue(result.ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_keys_sorted(self) -> None:
        result = check_env_contract("B=1\nA=1\nC=1\n", {"C": "x"})
        self.assertEqual(result.missing, ("A", "B"))
        self.assertFalse(result.ok)

    def test_extra_keys_sorted(self) -> None:
        result = check_env_contract("A=1\n", {"A": "1", "Z": "1", "M": "1"})
        self.assertEqual(result.extra, ("M", "Z"))
        self.assertEqual(result.missing, ())
        self.assertFalse(result.ok)

    def test_diagnostics_list_missing_and_extra(self) -> None:
        result = check_env_contract("A=1\n", {"Z": "1"})
        self.assertEqual(
            result.diagnostics(),
            ("missing required variable: A", "undocumented variable: Z"),
        )

    def test_empty_candidate_reports_all_missing(self) -> None:
        result = check_env_contract("A=1\nB=2\n", {})
        self.assertEqual(result.missing, ("A", "B"))

    def test_non_mapping_candidate_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_non_string_candidate_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]


class TestTypeErrors(unittest.TestCase):
    def check(self, annotation: str, value: str) -> tuple[str, ...]:
        result = check_env_contract(f"V=x  # type: {annotation}\n", {"V": value})
        return tuple(issue.expected for issue in result.type_errors)

    def test_valid_values_per_type(self) -> None:
        cases = [
            ("int", "-42"),
            ("integer", "+7"),
            ("bool", "YES"),
            ("bool", "0"),
            ("url", "https://example.com/x"),
        ]
        for annotation, value in cases:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), ())

    def test_invalid_values_per_type(self) -> None:
        cases = [
            ("int", "4.2"),
            ("int", "eighty"),
            ("bool", "maybe"),
            ("url", "localhost"),
            ("url", "//no-scheme.example"),
        ]
        for annotation, value in cases:
            with self.subTest(annotation=annotation, value=value):
                expected = "int" if annotation == "integer" else annotation
                self.assertEqual(self.check(annotation, value), (expected,))

    def test_type_error_names_variable_and_shows_value(self) -> None:
        result = check_env_contract("PORT=1  # type: int\n", {"PORT": "eighty"})
        self.assertFalse(result.ok)
        self.assertEqual(result.type_errors[0].name, "PORT")
        self.assertEqual(result.type_errors[0].expected, "int")
        self.assertEqual(
            result.diagnostics(),
            ("PORT is not a valid int (value 'eighty')",),
        )

    def test_type_errors_sorted_by_name(self) -> None:
        template = "B=1  # type: int\nA=1  # type: bool\n"
        result = check_env_contract(template, {"A": "x", "B": "y"})
        self.assertEqual([issue.name for issue in result.type_errors], ["A", "B"])

    def test_str_and_untyped_values_are_not_checked(self) -> None:
        result = check_env_contract("A=1\nB=2  # type: str\n", {"A": "", "B": "anything"})
        self.assertTrue(result.ok)


class TestSecretMasking(unittest.TestCase):
    RAW = "s3cr3t-value"

    def test_secret_annotated_value_is_never_reported(self) -> None:
        result = check_env_contract("API_TOKEN=x  # type: secret\n", {"API_TOKEN": self.RAW})
        self.assertTrue(result.ok)
        self.assertNotIn(self.RAW, repr(result))

    def test_sensitive_named_type_error_is_masked(self) -> None:
        result = check_env_contract("DB_PASSWORD=x  # type: int\n", {"DB_PASSWORD": self.RAW})
        self.assertEqual(len(result.type_errors), 1)
        self.assertIn(MASK, result.type_errors[0].message)
        self.assertNotIn(self.RAW, "\n".join(result.diagnostics()))
        self.assertNotIn(self.RAW, repr(result))

    def test_sensitive_name_missing_and_extra_are_masked_output(self) -> None:
        result = check_env_contract("", {"SERVICE_SECRET": self.RAW})
        self.assertEqual(result.extra, ("SERVICE_SECRET",))
        self.assertNotIn(self.RAW, "\n".join(result.diagnostics()))

    def test_name_detection(self) -> None:
        for name in ["API_TOKEN", "db_password", "PRIVATE_KEY_PATH", "client_secret", "API_KEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DATABASE_URL", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", self.RAW), MASK)
        self.assertEqual(mask_value("PORT", "8000"), "8000")

    def test_non_sensitive_value_is_shown_in_diagnostic(self) -> None:
        result = check_env_contract("PORT=1  # type: int\n", {"PORT": "x"})
        self.assertIn("'x'", result.type_errors[0].message)


class TestRecords(unittest.TestCase):
    def test_entry_sensitive_flag(self) -> None:
        entries = parse_env_example("API_TOKEN=a  # type: secret\nPORT=1\n")
        self.assertTrue(entries[0].sensitive)
        self.assertFalse(entries[1].sensitive)

    def test_result_is_frozen(self) -> None:
        result = check_env_contract("A=1\n", {"A": "1"})
        with self.assertRaises(AttributeError):
            result.missing = ("X",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
