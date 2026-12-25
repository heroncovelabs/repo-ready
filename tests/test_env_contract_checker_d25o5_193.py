import tempfile
import unittest
from pathlib import Path

from repo_ready import env_contract_checker_d25o5_193 as checker
from repo_ready.env_contract_checker_d25o5_193 import (
    KIND_EXTRA_KEY,
    KIND_MISSING_REQUIRED,
    KIND_TYPE_MISMATCH,
    MASK,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service settings
APP_NAME=repo-ready   # plain text
PORT=8000 # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://db.local/app" # type: url
export API_TOKEN="" # type: secret
OPTIONAL_FLAG= # type: bool
"""


def kinds(result: checker.ContractResult) -> list[str]:
    return [d.kind for d in result.diagnostics]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_mask_constant(self) -> None:
        self.assertEqual(MASK, "********")


class TestParsing(unittest.TestCase):
    def test_parses_variables_in_order(self) -> None:
        variables = parse_env_example(EXAMPLE)
        self.assertEqual(
            [v.name for v in variables],
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "OPTIONAL_FLAG"],
        )

    def test_comments_quotes_and_annotations(self) -> None:
        by_name = {v.name: v for v in parse_env_example(EXAMPLE)}
        self.assertEqual(by_name["APP_NAME"].value, "repo-ready")
        self.assertIsNone(by_name["APP_NAME"].declared_type)
        self.assertEqual(by_name["PORT"].declared_type, "int")
        self.assertEqual(by_name["PORT"].value, "8000")
        self.assertEqual(by_name["DATABASE_URL"].value, "postgres://db.local/app")
        self.assertEqual(by_name["DATABASE_URL"].declared_type, "url")
        self.assertEqual(by_name["DATABASE_URL"].line, 5)
        self.assertEqual(by_name["API_TOKEN"].declared_type, "secret")
        self.assertTrue(by_name["API_TOKEN"].secret)

    def test_required_follows_non_empty_example(self) -> None:
        by_name = {v.name: v for v in parse_env_example(EXAMPLE)}
        self.assertTrue(by_name["PORT"].required)
        self.assertFalse(by_name["API_TOKEN"].required)
        self.assertFalse(by_name["OPTIONAL_FLAG"].required)

    def test_sensitive_name_is_secret_without_annotation(self) -> None:
        by_name = {v.name: v for v in parse_env_example("DB_PASSWORD=x\n")}
        self.assertTrue(by_name["DB_PASSWORD"].secret)
        self.assertIsNone(by_name["DB_PASSWORD"].declared_type)

    def test_unknown_annotation_is_ignored(self) -> None:
        (var,) = parse_env_example("MODE=fast # type: float\n")
        self.assertIsNone(var.declared_type)

    def test_hash_without_space_is_part_of_value(self) -> None:
        (var,) = parse_env_example("COLOR=#fff\n")
        self.assertEqual(var.value, "#fff")

    def test_single_quoted_value_keeps_hash(self) -> None:
        (var,) = parse_env_example("TOKEN='abc # def'\n")
        self.assertEqual(var.value, "abc # def")

    def test_empty_text(self) -> None:
        self.assertEqual(parse_env_example(""), ())

    def test_malformed_line_raises(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", 'Q="open\n', "T='a' b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1\nA=2\n")

    def test_non_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")


class TestSecretAnnotation(unittest.TestCase):
    def test_secret_annotation_marks_secret_without_type(self) -> None:
        (var,) = parse_env_example("OPAQUE=abc # type: secret\n")
        self.assertEqual(var.declared_type, "secret")
        self.assertTrue(var.secret)
        self.assertEqual(mask_value(var.name, var.value, var.secret), MASK)

    def test_secret_annotation_is_not_type_checked(self) -> None:
        result = check_env_contract("OPAQUE=abc # type: secret\n", {"OPAQUE": "anything at all"})
        self.assertTrue(result.ok)

    def test_plain_annotation_is_not_secret(self) -> None:
        (var,) = parse_env_example("PORT=1 # type: int\n")
        self.assertFalse(var.secret)


class TestLoadFromFile(unittest.TestCase):
    def test_loads_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("PORT=8000 # type: int\nTOKEN=\n", encoding="utf-8")
            variables = load_env_example(str(path))
            self.assertEqual([v.name for v in variables], ["PORT", "TOKEN"])
            self.assertEqual(variables[0].declared_type, "int")
            self.assertEqual(load_env_example(path), variables)

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_env_example(Path(tmp) / "absent.env")

    def test_empty_path_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_env_example("")

    def test_non_path_raises(self) -> None:
        with self.assertRaises(TypeError):
            load_env_example(42)  # type: ignore[arg-type]

    def test_malformed_file_content_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("not valid\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_env_example(path)


class TestSensitiveNames(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_token", "CLIENT_SECRET", "API_KEY", "PRIVATE_KEY_PATH"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_ordinary_names(self) -> None:
        for name in ["PORT", "APP_NAME", "DATABASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_non_string_name_raises(self) -> None:
        with self.assertRaises(TypeError):
            is_sensitive_name(1)  # type: ignore[arg-type]

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "8000"), "8000")
        self.assertEqual(mask_value("PORT", "8000", secret=True), MASK)
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertIsNone(mask_value("PORT", None))


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_has_no_diagnostics(self) -> None:
        candidate = {
            "APP_NAME": "svc",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "https://example.com/db",
            "API_TOKEN": "abc",
        }
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(result.diagnostics, ())
        self.assertTrue(result.ok)

    def test_empty_template_and_candidate(self) -> None:
        result = check_env_contract("", {})
        self.assertTrue(result.ok)

    def test_optional_variable_may_be_absent(self) -> None:
        result = check_env_contract("OPT=\n", {})
        self.assertTrue(result.ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        result = check_env_contract("A=1\nB=2\n", {"A": "x"})
        self.assertEqual(kinds(result), [KIND_MISSING_REQUIRED])
        self.assertEqual(result.diagnostics[0].variable, "B")
        self.assertIsNone(result.diagnostics[0].value)
        self.assertFalse(result.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        result = check_env_contract("A=1\n", {"A": ""})
        self.assertEqual(kinds(result), [KIND_MISSING_REQUIRED])

    def test_extra_undocumented_key(self) -> None:
        result = check_env_contract("A=1\n", {"A": "1", "ZED": "z"})
        self.assertEqual(kinds(result), [KIND_EXTRA_KEY])
        self.assertEqual(result.diagnostics[0].variable, "ZED")
        self.assertFalse(result.ok)

    def test_diagnostics_sorted_by_kind_then_name(self) -> None:
        result = check_env_contract("B=1\nA=1\nN=1 # type: int\n", {"N": "x", "Z": "1", "Y": "1"})
        self.assertEqual(
            [(d.kind, d.variable) for d in result.diagnostics],
            [
                (KIND_MISSING_REQUIRED, "A"),
                (KIND_MISSING_REQUIRED, "B"),
                (KIND_TYPE_MISMATCH, "N"),
                (KIND_EXTRA_KEY, "Y"),
                (KIND_EXTRA_KEY, "Z"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def check(self, template: str, value: str) -> checker.ContractResult:
        return check_env_contract(template, {"V": value})

    def test_int_accepts_signed_integers(self) -> None:
        for value in ["0", "-42", "+7"]:
            with self.subTest(value=value):
                self.assertTrue(self.check("V=1 # type: int\n", value).ok)

    def test_int_rejects_decimals_and_words(self) -> None:
        for value in ["4.2", "abc", "12x"]:
            with self.subTest(value=value):
                self.assertEqual(kinds(self.check("V=1 # type: int\n", value)), [KIND_TYPE_MISMATCH])

    def test_bool_accepts_known_words(self) -> None:
        for value in ["true", "FALSE", "1", "0", "yes", "off"]:
            with self.subTest(value=value):
                self.assertTrue(self.check("V=true # type: bool\n", value).ok)

    def test_bool_rejects_other_words(self) -> None:
        self.assertEqual(kinds(self.check("V=true # type: bool\n", "maybe")), [KIND_TYPE_MISMATCH])

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertTrue(self.check("V=http://x # type: url\n", "https://example.com/a").ok)
        for value in ["localhost", "example.com", "https://"]:
            with self.subTest(value=value):
                self.assertEqual(kinds(self.check("V=http://x # type: url\n", value)), [KIND_TYPE_MISMATCH])

    def test_untyped_value_is_not_checked(self) -> None:
        self.assertTrue(check_env_contract("V=1\n", {"V": "anything"}).ok)

    def test_empty_optional_value_is_not_checked(self) -> None:
        self.assertTrue(check_env_contract("V= # type: int\n", {"V": ""}).ok)

    def test_plain_mismatch_shows_value_and_message_omits_it(self) -> None:
        result = check_env_contract("PORT=1 # type: int\n", {"PORT": "nope"})
        (diag,) = result.diagnostics
        self.assertEqual(diag.value, "nope")
        self.assertNotIn("nope", diag.message)


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_mismatch_value_is_masked(self) -> None:
        result = check_env_contract("TOKEN=x # type: secret\nPORT=1 # type: int\n", {"TOKEN": "s3cr3t", "PORT": "nope"})
        self.assertEqual(kinds(result), [KIND_TYPE_MISMATCH])
        self.assertEqual(result.diagnostics[0].variable, "PORT")
        self.assertEqual(result.diagnostics[0].value, "nope")

    def test_sensitive_name_value_is_masked_in_extra_key_context(self) -> None:
        raw = "hunter2"
        result = check_env_contract("API_TOKEN=x\n", {"API_TOKEN": raw, "EXTRA_SECRET": raw})
        self.assertEqual(kinds(result), [KIND_EXTRA_KEY])
        self.assertNotIn(raw, repr(result))

    def test_masked_value_in_mismatch_for_sensitive_int(self) -> None:
        result = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": "hunter2"})
        (diag,) = result.diagnostics
        self.assertEqual(diag.kind, KIND_TYPE_MISMATCH)
        self.assertEqual(diag.value, MASK)
        self.assertNotIn("hunter2", repr(result))

    def test_secret_values_never_appear_in_any_output(self) -> None:
        raw = "supersecret-value"
        template = "API_KEY=x\nPORT=1 # type: int\nTOKEN=y # type: secret\n"
        candidate = {"API_KEY": raw, "PORT": "nope", "TOKEN": raw, "OTHER_TOKEN": raw}
        result = check_env_contract(template, candidate)
        self.assertEqual(kinds(result), [KIND_TYPE_MISMATCH, KIND_EXTRA_KEY])
        self.assertNotIn(raw, repr(result))
        for diag in result.diagnostics:
            self.assertNotIn(raw, diag.message)

    def test_mask_value_for_plain_value_unchanged(self) -> None:
        self.assertEqual(mask_value("APP_NAME", "svc"), "svc")


class TestInputValidation(unittest.TestCase):
    def test_template_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(b"A=1", {})  # type: ignore[arg-type]

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "1"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
