import os
import pathlib
import tempfile
import unittest

from repo_ready.env_contract_checker_d25o6a_093 import (
    MASK,
    ContractResult,
    EnvExampleEntry,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
APP_NAME="Repo Ready"  # display name
PORT=8000 # type: int
DEBUG=false # type: bool
DATABASE_URL=postgres://db.local:5432/app # type: url
API_TOKEN=example-token # type: secret
export DB_PASSWORD='placeholder # not a comment'
"""


def kinds(result: ContractResult) -> list[tuple[str, str]]:
    return [(d.kind, d.name) for d in result.diagnostics]


def valid_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "Repo Ready",
        "PORT": "9000",
        "DEBUG": "yes",
        "DATABASE_URL": "https://api.example.com/v1",
        "API_TOKEN": "tok-123",
        "DB_PASSWORD": "pw-xyz",
    }


class TestParse(unittest.TestCase):
    def test_entries_in_template_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual([e.name for e in entries], ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD"])
        self.assertEqual([e.line for e in entries], [2, 3, 4, 5, 6, 7])

    def test_quoted_and_annotation_fields(self) -> None:
        entries = {e.name: e for e in parse_env_example(EXAMPLE)}
        self.assertEqual(entries["APP_NAME"], EnvExampleEntry("APP_NAME", "Repo Ready", None, 2))
        self.assertEqual(entries["PORT"].value, "8000")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["API_TOKEN"].type, "secret")

    def test_single_quoted_hash_is_literal(self) -> None:
        entries = {e.name: e for e in parse_env_example(EXAMPLE)}
        self.assertEqual(entries["DB_PASSWORD"].value, "placeholder # not a comment")

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# nothing\n\n   \n"), ())

    def test_empty_value_is_allowed(self) -> None:
        entries = parse_env_example("EMPTY=\n")
        self.assertEqual(entries[0].value, "")
        self.assertIsNone(entries[0].type)

    def test_sensitive_property(self) -> None:
        entries = {e.name: e for e in parse_env_example(EXAMPLE)}
        self.assertTrue(entries["API_TOKEN"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)

    def test_malformed_line_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 2"):
            parse_env_example("A=1\nnot valid\n")

    def test_invalid_name_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A='x' trailing\n")

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1"):
            parse_env_example("A=1 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 2"):
            parse_env_example("A=1\nA=2\n")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseFile(unittest.TestCase):
    def test_reads_path_and_parses_like_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(EXAMPLE)
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))

    def test_accepts_path_like(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=1 # type: int\n")
            entries = parse_env_example_file(pathlib.Path(path))
            self.assertEqual([(e.name, e.type) for e in entries], [("PORT", "int")])

    def test_empty_file_gives_no_entries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            open(path, "w", encoding="utf-8").close()
            self.assertEqual(parse_env_example_file(path), ())

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(directory, "absent.env"))

    def test_non_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        result = check_env_contract(parse_env_example(EXAMPLE), valid_candidate())
        self.assertEqual(result.diagnostics, ())
        self.assertTrue(result.ok)

    def test_empty_contract_accepts_empty_candidate(self) -> None:
        result = check_env_contract((), {})
        self.assertTrue(result.ok)
        self.assertEqual(result.preview, {})

    def test_integer_boundaries(self) -> None:
        entries = parse_env_example("N=0 # type: int\n")
        for value in ["0", "-7", "+12", "007"]:
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(entries, {"N": value}).ok)

    def test_boolean_values_case_insensitive(self) -> None:
        entries = parse_env_example("B=false # type: bool\n")
        for value in ["true", "FALSE", "1", "0", "Yes", "no", "ON", "off"]:
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(entries, {"B": value}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_key_reported_sorted(self) -> None:
        entries = parse_env_example("B=1\nA=2\nC=3\n")
        result = check_env_contract(entries, {"C": "3"})
        self.assertEqual(kinds(result), [("missing", "A"), ("missing", "B")])
        self.assertFalse(result.ok)

    def test_extra_key_reported(self) -> None:
        entries = parse_env_example("A=1\n")
        result = check_env_contract(entries, {"A": "1", "ZED": "x", "BETA": "y"})
        self.assertEqual(kinds(result), [("extra", "BETA"), ("extra", "ZED")])

    def test_missing_and_extra_together_ordering(self) -> None:
        entries = parse_env_example("A=1\n")
        result = check_env_contract(entries, {"B": "2"})
        self.assertEqual(kinds(result), [("missing", "A"), ("extra", "B")])

    def test_missing_message_names_key_only(self) -> None:
        result = check_env_contract(parse_env_example("API_HOST=1\n"), {})
        self.assertIn("API_HOST", result.diagnostics[0].message)


class TestTypeErrors(unittest.TestCase):
    def test_bad_integer(self) -> None:
        entries = parse_env_example("PORT=1 # type: int\n")
        result = check_env_contract(entries, {"PORT": "4.2"})
        self.assertEqual(kinds(result), [("type_mismatch", "PORT")])

    def test_bad_boolean(self) -> None:
        entries = parse_env_example("DEBUG=0 # type: bool\n")
        self.assertEqual(kinds(check_env_contract(entries, {"DEBUG": "maybe"})), [("type_mismatch", "DEBUG")])

    def test_empty_boolean_is_mismatch(self) -> None:
        entries = parse_env_example("DEBUG=0 # type: bool\n")
        self.assertEqual(kinds(check_env_contract(entries, {"DEBUG": ""})), [("type_mismatch", "DEBUG")])

    def test_bad_url_missing_host(self) -> None:
        entries = parse_env_example("URL=http://a # type: url\n")
        self.assertEqual(kinds(check_env_contract(entries, {"URL": "localhost"})), [("type_mismatch", "URL")])
        self.assertEqual(kinds(check_env_contract(entries, {"URL": "https://"})), [("type_mismatch", "URL")])

    def test_unannotated_and_secret_accept_anything(self) -> None:
        entries = parse_env_example("PLAIN=a\nSEC=b # type: secret\n")
        self.assertTrue(check_env_contract(entries, {"PLAIN": "", "SEC": "whatever"}).ok)

    def test_type_mismatch_message_has_no_value(self) -> None:
        entries = parse_env_example("PORT=1 # type: int\n")
        result = check_env_contract(entries, {"PORT": "hunter2x"})
        self.assertNotIn("hunter2x", result.diagnostics[0].message)


class TestMasking(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        for name in ["DB_PASSWORD", "api_token", "AWS_SECRET_KEY", "API_KEY", "PRIVATE_KEY", "OAUTH_AUTH"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "APP_NAME", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("DB_PASSWORD", "pw"), MASK)
        self.assertEqual(mask_value("NOTE", "pw", "secret"), MASK)
        self.assertEqual(mask_value("PORT", "8000", "int"), "8000")

    def test_preview_masks_sensitive_and_shows_plain(self) -> None:
        result = check_env_contract(parse_env_example(EXAMPLE), valid_candidate())
        self.assertEqual(result.preview["API_TOKEN"], MASK)
        self.assertEqual(result.preview["DB_PASSWORD"], MASK)
        self.assertEqual(result.preview["PORT"], "9000")
        self.assertEqual(result.preview["APP_NAME"], "Repo Ready")

    def test_secret_annotation_masks_even_with_plain_name(self) -> None:
        entries = parse_env_example("NOTE=x # type: secret\n")
        result = check_env_contract(entries, {"NOTE": "classified-value"})
        self.assertEqual(result.preview["NOTE"], MASK)

    def test_raw_secret_never_in_diagnostics(self) -> None:
        entries = parse_env_example("API_TOKEN=x\nDB_PASSWORD=y\nPORT=1 # type: int\n")
        candidate = {"API_TOKEN": "raw-token-value", "DB_PASSWORD": "raw-pass-value", "PORT": "bad-port-value", "EXTRA_SECRET": "extra-raw-value"}
        result = check_env_contract(entries, candidate)
        rendered = repr(result.diagnostics)
        for raw in ["raw-token-value", "raw-pass-value", "bad-port-value", "extra-raw-value"]:
            with self.subTest(raw=raw):
                self.assertNotIn(raw, rendered)
        self.assertEqual(result.preview["API_TOKEN"], MASK)
        self.assertEqual(result.preview["DB_PASSWORD"], MASK)
        self.assertEqual(result.preview["EXTRA_SECRET"], MASK)
        self.assertNotIn("raw-token-value", repr(result.preview))
        self.assertNotIn("raw-pass-value", repr(result.preview))


class TestInputValidation(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract((), ["A=1"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract((), {"A": 1})  # type: ignore[dict-item]

    def test_candidate_keys_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract((), {1: "x"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
