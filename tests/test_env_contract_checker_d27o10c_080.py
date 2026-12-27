import unittest

from repo_ready import env_contract_checker_d27o10c_080 as checker
from repo_ready.env_contract_checker_d27o10c_080 import (
    ANNOTATION_TYPES,
    MASK,
    EnvContractCheckResult,
    check_env_contract,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
export DEBUG=false  # type: bool
APP_NAME="Repo Ready"
API_TOKEN=placeholder  # type: secret
CACHE_TTL=60 # type: int # optional
"""

GOOD_ENV = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "9000",
    "DEBUG": "yes",
    "APP_NAME": "Repo Ready",
    "API_TOKEN": "s3cr3t-value",
    "CACHE_TTL": "30",
}


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_annotation_types(self) -> None:
        self.assertEqual(ANNOTATION_TYPES, ("int", "bool", "url", "secret"))


class TestParsing(unittest.TestCase):
    def test_variables_and_kinds(self) -> None:
        variables, malformed, duplicates = parse_env_example(TEMPLATE)
        by_name = {variable.name: variable for variable in variables}
        self.assertEqual(set(by_name), {"DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN", "CACHE_TTL"})
        self.assertEqual(by_name["DATABASE_URL"].kind, "url")
        self.assertEqual(by_name["PORT"].kind, "int")
        self.assertEqual(by_name["PORT"].value, "8000")
        self.assertEqual(by_name["DEBUG"].kind, "bool")
        self.assertEqual(by_name["APP_NAME"].kind, "str")
        self.assertEqual(by_name["API_TOKEN"].kind, "secret")
        self.assertEqual(malformed, ())
        self.assertEqual(duplicates, ())

    def test_line_numbers_are_one_based(self) -> None:
        variables, _, _ = parse_env_example(TEMPLATE)
        self.assertEqual(next(v for v in variables if v.name == "DATABASE_URL").line, 2)
        self.assertEqual(next(v for v in variables if v.name == "CACHE_TTL").line, 7)

    def test_quoted_value_keeps_hash_and_strips_quotes(self) -> None:
        variables, _, _ = parse_env_example("NOTE='a # b'\n")
        self.assertEqual(variables[0].value, "a # b")

    def test_optional_marker(self) -> None:
        variables, _, _ = parse_env_example(TEMPLATE)
        by_name = {variable.name: variable for variable in variables}
        self.assertFalse(by_name["CACHE_TTL"].required)
        self.assertTrue(by_name["PORT"].required)

    def test_annotation_combined_with_optional_marker(self) -> None:
        variables, _, _ = parse_env_example("CACHE_TTL=60 # type: int # optional\n")
        self.assertEqual(variables[0].kind, "int")
        self.assertFalse(variables[0].required)

    def test_optional_int_with_bad_value_is_type_error(self) -> None:
        result = check_env_contract("CACHE_TTL=60 # type: int # optional\n", {"CACHE_TTL": "soon"})
        self.assertEqual([error.name for error in result.type_errors], ["CACHE_TTL"])
        self.assertEqual(result.missing, ())

    def test_unknown_annotation_is_plain_string(self) -> None:
        variables, _, _ = parse_env_example("LEVEL=info  # type: enum\n")
        self.assertEqual(variables[0].kind, "str")

    def test_malformed_lines_reported(self) -> None:
        text = "not an assignment\n1BAD=x\nQUOTE=\"open\nTRAIL='a' b\nOK=1\n"
        variables, malformed, _ = parse_env_example(text)
        self.assertEqual(malformed, (1, 2, 3, 4))
        self.assertEqual([variable.name for variable in variables], ["OK"])

    def test_first_definition_wins_and_duplicates_listed(self) -> None:
        variables, _, duplicates = parse_env_example("PORT=80\nPORT=81\nHOST=a\nHOST=b\n")
        by_name = {variable.name: variable for variable in variables}
        self.assertEqual(by_name["PORT"].value, "80")
        self.assertEqual(duplicates, ("HOST", "PORT"))

    def test_bom_and_empty_template(self) -> None:
        self.assertEqual(parse_env_example("")[0], ())
        variables, _, _ = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\n")
        self.assertEqual(variables[0].name, "A")

    def test_template_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["API_TOKEN", "db_password", "CLIENT_SECRET", "PRIVATE_KEY", "PASSWD_X"]:
            with self.subTest(name=name):
                self.assertEqual(mask_value(name, "raw-value"), MASK)

    def test_plain_names_unchanged(self) -> None:
        self.assertEqual(mask_value("PORT", "8000"), "8000")

    def test_secret_annotation_is_sensitive(self) -> None:
        variables, _, _ = parse_env_example("HOOK=abc  # type: secret\n")
        self.assertTrue(variables[0].sensitive)

    def test_type_error_on_sensitive_value_is_masked(self) -> None:
        template = "DB_PASSWORD=x  # type: int\n"
        result = check_env_contract(template, {"DB_PASSWORD": "hunter-two"})
        self.assertEqual(len(result.type_errors), 1)
        self.assertEqual(result.type_errors[0].shown, MASK)
        self.assertNotIn("hunter-two", repr(result))
        self.assertTrue(all("hunter-two" not in line for line in result.diagnostics))

    def test_secret_annotated_value_never_appears_in_diagnostics(self) -> None:
        template = "API_TOKEN=x  # type: secret\nPORT=1  # type: int\n"
        result = check_env_contract(template, {"PORT": "abc", "API_TOKEN": "raw-token-123"})
        self.assertNotIn("raw-token-123", " ".join(result.diagnostics))
        self.assertNotIn("raw-token-123", repr(result))

    def test_plain_type_error_shows_value(self) -> None:
        result = check_env_contract("PORT=1  # type: int\n", {"PORT": "abc"})
        self.assertEqual(result.type_errors[0].shown, "abc")


class TestValidConfig(unittest.TestCase):
    def test_good_environment_is_ok(self) -> None:
        result = check_env_contract(TEMPLATE, GOOD_ENV)
        self.assertIsInstance(result, EnvContractCheckResult)
        self.assertEqual(result.missing, ())
        self.assertEqual(result.extra, ())
        self.assertEqual(result.type_errors, ())
        self.assertEqual(result.diagnostics, ())
        self.assertTrue(result.ok)

    def test_optional_variable_may_be_absent(self) -> None:
        env = {key: value for key, value in GOOD_ENV.items() if key != "CACHE_TTL"}
        self.assertTrue(check_env_contract(TEMPLATE, env).ok)

    def test_empty_template_and_empty_env(self) -> None:
        result = check_env_contract("", {})
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_keys_sorted(self) -> None:
        result = check_env_contract(TEMPLATE, {"PORT": "1"})
        self.assertEqual(result.missing, ("API_TOKEN", "APP_NAME", "DATABASE_URL", "DEBUG"))
        self.assertFalse(result.ok)
        self.assertIn("missing required variable APP_NAME", result.diagnostics)

    def test_empty_string_counts_as_missing(self) -> None:
        result = check_env_contract("A=1\n", {"A": ""})
        self.assertEqual(result.missing, ("A",))

    def test_extra_undocumented_keys_sorted(self) -> None:
        env = dict(GOOD_ENV, ZED="1", ALPHA="2")
        result = check_env_contract(TEMPLATE, env)
        self.assertEqual(result.extra, ("ALPHA", "ZED"))
        self.assertFalse(result.ok)
        self.assertIn("undocumented variable ZED", result.diagnostics)

    def test_extra_sensitive_key_name_is_not_echoed(self) -> None:
        result = check_env_contract("", {"NEW_SECRET": "leak-me"})
        self.assertEqual(result.extra, ("NEW_SECRET",))
        self.assertNotIn("leak-me", " ".join(result.diagnostics))

    def test_malformed_and_duplicate_lines_in_diagnostics(self) -> None:
        result = check_env_contract("oops\nA=1\nA=2\n", {"A": "1"})
        self.assertEqual(result.malformed_lines, (1,))
        self.assertEqual(result.duplicates, ("A",))
        self.assertIn("template line 1 is not a KEY=VALUE assignment", result.diagnostics)
        self.assertIn("template defines A more than once; first definition wins", result.diagnostics)


class TestTypeErrors(unittest.TestCase):
    def check(self, kind: str, value: str) -> EnvContractCheckResult:
        return check_env_contract(f"V=x  # type: {kind}\n", {"V": value})

    def test_valid_values(self) -> None:
        for kind, value in [
            ("int", "-42"),
            ("int", "+7"),
            ("bool", "YES"),
            ("bool", "0"),
            ("url", "https://example.com/x"),
            ("secret", "anything at all"),
        ]:
            with self.subTest(kind=kind, value=value):
                self.assertTrue(self.check(kind, value).ok)

    def test_invalid_values(self) -> None:
        for kind, value, reason in [
            ("int", "4.2", "not an integer"),
            ("int", "abc", "not an integer"),
            ("bool", "maybe", "not a boolean"),
            ("url", "localhost", "not a URL with a scheme and host"),
            ("url", "http://", "not a URL with a scheme and host"),
        ]:
            with self.subTest(kind=kind, value=value):
                result = self.check(kind, value)
                self.assertEqual(len(result.type_errors), 1)
                error = result.type_errors[0]
                self.assertEqual((error.name, error.kind, error.shown, error.reason), ("V", kind, value, reason))
                self.assertFalse(result.ok)

    def test_empty_value_is_missing_not_type_error(self) -> None:
        result = check_env_contract("PORT=1  # type: int\n", {"PORT": ""})
        self.assertEqual(result.type_errors, ())
        self.assertEqual(result.missing, ("PORT",))

    def test_type_errors_sorted_by_name(self) -> None:
        template = "B=1  # type: int\nA=1  # type: int\n"
        result = check_env_contract(template, {"A": "x", "B": "y"})
        self.assertEqual([error.name for error in result.type_errors], ["A", "B"])
        self.assertEqual(result.diagnostics[0], "A has value x which is not an integer (int)")


class TestInputValidation(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1", ["A=1"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1", {1: "x"})  # type: ignore[dict-item]

    def test_template_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
