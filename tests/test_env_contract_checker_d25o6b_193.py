import os
import pathlib
import tempfile
import unittest

from repo_ready import env_contract_checker_d25o6b_193 as checker
from repo_ready.env_contract_checker_d25o6b_193 import (
    KINDS,
    MASK,
    ContractResult,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

TEMPLATE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app # type: url
PORT=8000 # type: int
DEBUG=false # type: bool optional
export API_TOKEN="abc # def" # type: secret
APP_NAME='Repo Ready'
"""

GOOD_RUNTIME = {
    "DATABASE_URL": "postgres://db.internal/app",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_TOKEN": "s3cr3t-value",
    "APP_NAME": "Demo",
}


def kinds(result: ContractResult) -> list[str]:
    return [finding.kind for finding in result.findings]


class TestSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(len(KINDS), len(set(KINDS)))
        self.assertEqual(checker.TYPES, ("int", "bool", "url", "secret"))


class TestValidConfigs(unittest.TestCase):
    def test_matching_runtime_is_ok(self) -> None:
        result = check_env_contract(TEMPLATE, GOOD_RUNTIME)
        self.assertEqual(result.findings, ())
        self.assertTrue(result.ok)
        self.assertEqual((result.documented, result.checked), (5, 5))

    def test_optional_key_may_be_absent(self) -> None:
        runtime = {k: v for k, v in GOOD_RUNTIME.items() if k != "DEBUG"}
        result = check_env_contract(TEMPLATE, runtime)
        self.assertTrue(result.ok)
        self.assertEqual((result.documented, result.checked), (5, 4))

    def test_empty_template_and_runtime(self) -> None:
        result = check_env_contract("", {})
        self.assertEqual(result, ContractResult((), 0, 0))
        self.assertTrue(result.ok)

    def test_untyped_value_is_not_checked(self) -> None:
        result = check_env_contract("NAME=anything at all\n", {"NAME": "x y z"})
        self.assertTrue(result.ok)

    def test_bom_and_crlf_tolerated(self) -> None:
        result = check_env_contract("\N{ZERO WIDTH NO-BREAK SPACE}PORT=1 # type: int\r\n", {"PORT": "1"})
        self.assertTrue(result.ok)

    def test_duplicate_key_first_definition_wins(self) -> None:
        result = check_env_contract("PORT=1 # type: int\nPORT=abc # type: int\n", {"PORT": "2"})
        self.assertTrue(result.ok)
        self.assertEqual(result.documented, 1)


class TestParsing(unittest.TestCase):
    def test_entries_fields(self) -> None:
        entries, malformed = parse_env_example(TEMPLATE)
        self.assertEqual(malformed, ())
        self.assertEqual(entries["PORT"].value, "8000")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertFalse(entries["PORT"].optional)
        self.assertEqual(entries["PORT"].line, 3)
        self.assertTrue(entries["DEBUG"].optional)
        self.assertEqual(entries["API_TOKEN"].value, "abc # def")
        self.assertEqual(entries["APP_NAME"].value, "Repo Ready")
        self.assertIsNone(entries["APP_NAME"].type)

    def test_hash_without_space_is_part_of_value(self) -> None:
        entries, _ = parse_env_example("PORT=80#http # type: int\n")
        self.assertEqual(entries["PORT"].value, "80#http")
        self.assertEqual(entries["PORT"].type, "int")

    def test_malformed_lines(self) -> None:
        text = "not an assignment\n1BAD=x\nQUOTE=\"open\nTRAIL='a' b\nOK=1\n"
        entries, malformed = parse_env_example(text)
        self.assertEqual([f.kind for f in malformed], ["malformed_line"] * 4)
        self.assertEqual([f.line for f in malformed], [1, 2, 3, 4])
        self.assertEqual(set(entries), {"OK"})

    def test_invalid_annotations_are_malformed(self) -> None:
        for comment in ["# type: float", "# type:", "# type: int extra", "# type: int optional x"]:
            with self.subTest(comment=comment):
                _, malformed = parse_env_example(f"PORT=1 {comment}\n")
                self.assertEqual([f.kind for f in malformed], ["malformed_line"])

    def test_non_type_comment_is_ignored(self) -> None:
        entries, malformed = parse_env_example("PORT=1 # the port\n")
        self.assertEqual(malformed, ())
        self.assertIsNone(entries["PORT"].type)

    def test_parse_file_reads_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=8000 # type: int\nAPI_TOKEN=x # type: secret\n")
            entries, malformed = parse_env_example_file(path)
            self.assertEqual(malformed, ())
            self.assertEqual(set(entries), {"PORT", "API_TOKEN"})
            self.assertEqual(entries["PORT"].type, "int")
            entries_from_pathlike, _ = parse_env_example_file(pathlib.Path(path))
            self.assertEqual(entries_from_pathlike, entries)

    def test_parse_file_missing_path_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(tmp, "absent.env"))

    def test_parse_file_rejects_non_path(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]

    def test_parse_rejects_non_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_reported(self) -> None:
        runtime = {k: v for k, v in GOOD_RUNTIME.items() if k != "DATABASE_URL"}
        result = check_env_contract(TEMPLATE, runtime)
        self.assertEqual(kinds(result), ["missing_required"])
        finding = result.findings[0]
        self.assertEqual((finding.variable, finding.line, finding.shown), ("DATABASE_URL", 2, ""))
        self.assertFalse(result.ok)

    def test_missing_untyped_required_reported(self) -> None:
        result = check_env_contract("NAME=x\n", {})
        self.assertEqual(kinds(result), ["missing_required"])

    def test_extra_undocumented_reported(self) -> None:
        runtime = dict(GOOD_RUNTIME, EXTRA_FLAG="on")
        result = check_env_contract(TEMPLATE, runtime)
        self.assertEqual(kinds(result), ["extra_undocumented"])
        finding = result.findings[0]
        self.assertEqual((finding.variable, finding.line, finding.shown), ("EXTRA_FLAG", 0, "on"))

    def test_extra_sensitive_is_masked(self) -> None:
        result = check_env_contract("", {"DB_PASSWORD": "hunter2"})
        self.assertEqual(result.findings[0].shown, MASK)
        self.assertNotIn("hunter2", repr(result))

    def test_findings_sorted_by_kind_then_variable(self) -> None:
        text = "B=1 # type: int\nA=1\nN=x # type: int\nbad line\n"
        result = check_env_contract(text, {"N": "x", "Z": "1", "Q": "2"})
        self.assertEqual(
            [(f.kind, f.variable) for f in result.findings],
            [
                ("malformed_line", ""),
                ("missing_required", "A"),
                ("missing_required", "B"),
                ("type_mismatch", "N"),
                ("extra_undocumented", "Q"),
                ("extra_undocumented", "Z"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def check(self, annotation: str, value: str) -> list[str]:
        return kinds(check_env_contract(f"V=example # type: {annotation}\n", {"V": value}))

    def test_valid_values(self) -> None:
        for annotation, value in [
            ("int", "-42"),
            ("int", "+7"),
            ("bool", "YES"),
            ("bool", "0"),
            ("url", "https://example.com/x"),
            ("secret", "x"),
        ]:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), [])

    def test_invalid_values(self) -> None:
        for annotation, value in [
            ("int", "4.2"),
            ("int", ""),
            ("bool", "maybe"),
            ("url", "localhost"),
            ("url", "://nohost"),
            ("secret", ""),
        ]:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), ["type_mismatch"])

    def test_type_mismatch_fields(self) -> None:
        result = check_env_contract("PORT=8000 # type: int\n", {"PORT": "eighty"})
        finding = result.findings[0]
        self.assertEqual((finding.kind, finding.variable, finding.line), ("type_mismatch", "PORT", 1))
        self.assertEqual(finding.shown, "eighty")
        self.assertFalse(result.ok)

    def test_type_mismatch_message_does_not_echo_value(self) -> None:
        result = check_env_contract("PORT=1 # type: int\n", {"PORT": "hunter2"})
        self.assertNotIn("hunter2", result.findings[0].message)


class TestSecretMasking(unittest.TestCase):
    def test_secret_typed_value_is_masked_on_type_error(self) -> None:
        result = check_env_contract("KEY=ok # type: secret\n", {"KEY": ""})
        self.assertEqual(kinds(result), ["type_mismatch"])
        self.assertEqual(result.findings[0].shown, MASK)

    def test_sensitive_name_mismatch_is_masked(self) -> None:
        result = check_env_contract("DB_PORT=1 # type: int\n", {"DB_PORT": "x-raw"})
        self.assertEqual(result.findings[0].shown, "x-raw")
        result = check_env_contract("API_TOKEN=1 # type: int\n", {"API_TOKEN": "raw-token"})
        self.assertEqual(result.findings[0].shown, MASK)

    def test_raw_secret_never_in_any_output(self) -> None:
        secret = "Zq9-very-secret"
        text = "DB_PASSWORD=x\nAPI_KEY_SECRET=1 # type: int\nSTRIPE=ok # type: secret\n"
        runtime = {"DB_PASSWORD": "", "API_KEY_SECRET": secret, "STRIPE": "", "EXTRA_TOKEN": secret}
        result = check_env_contract(text, runtime)
        rendered = repr(result) + "".join(f.message + f.shown for f in result.findings)
        self.assertNotIn(secret, rendered)
        self.assertEqual({f.shown for f in result.findings} - {""}, {MASK})

    def test_secret_in_valid_value_not_leaked_by_findings(self) -> None:
        result = check_env_contract("TOKEN=a # type: secret\n", {"TOKEN": "tok-123"})
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, ())

    def test_is_sensitive_name(self) -> None:
        for name in ["SECRET_KEY", "github_token", "DB_PASSWORD", "DB_PASSWD", "PRIVATE_KEY", "AWS_CREDENTIAL", "API_KEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DATABASE_URL", "APP_NAME"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "8000", False), "8000")
        self.assertEqual(mask_value("PORT", "8000", True), MASK)
        self.assertEqual(mask_value("API_TOKEN", "abc", False), MASK)


class TestRuntimeInputErrors(unittest.TestCase):
    def test_runtime_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("", ["PORT=1"])  # type: ignore[arg-type]

    def test_runtime_keys_and_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("", {1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_template_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
