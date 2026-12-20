import unittest
from dataclasses import FrozenInstanceError

from repo_ready import env_contract_validator
from repo_ready.env_contract_validator import (
    KINDS,
    TYPES,
    EnvContractFinding,
    EnvContractReport,
    validateEnvContract,
    validate_env_contract,
)

SCHEMA = {
    "DATABASE_URL": {"type": "url"},
    "PORT": {"type": "integer", "required": False, "default": 8000},
    "DEBUG": {"type": "boolean", "required": False, "default": False},
    "APP_NAME": "human readable name",
}

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app
PORT=8000
export DEBUG=false

APP_NAME="Repo Ready"  # shown in the UI
"""


def kinds(report: EnvContractReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in env_contract_validator.__all__:
            self.assertTrue(hasattr(env_contract_validator, name), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(validate_env_contract, validateEnvContract)

    def test_constants(self) -> None:
        self.assertEqual(len(KINDS), len(set(KINDS)))
        self.assertEqual(TYPES, ("string", "integer", "number", "boolean", "url"))


class TestHappyPath(unittest.TestCase):
    def test_matching_contract_has_no_findings(self) -> None:
        report = validateEnvContract(SCHEMA, EXAMPLE)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        summary = report.summary
        self.assertEqual(
            (summary.declared, summary.required, summary.documented, summary.errors, summary.warnings),
            (4, 2, 4, 0, 0),
        )

    def test_iterable_schema_is_equivalent(self) -> None:
        schema = [{"name": name, **(spec if isinstance(spec, dict) else {})} for name, spec in SCHEMA.items()]
        self.assertEqual(validateEnvContract(schema, EXAMPLE), validateEnvContract(SCHEMA, EXAMPLE))

    def test_empty_values_are_not_type_checked(self) -> None:
        report = validateEnvContract({"PORT": {"type": "integer"}}, "PORT=\n")
        self.assertEqual(report.findings, ())

    def test_empty_schema_and_template(self) -> None:
        report = validateEnvContract({}, "")
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)

    def test_bom_and_crlf_are_tolerated(self) -> None:
        report = validateEnvContract({"A": {}}, "\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\n")
        self.assertEqual(report.findings, ())

    def test_single_quoted_value_keeps_hash(self) -> None:
        report = validateEnvContract({"TOKEN": {}}, "TOKEN='abc # def'\n")
        self.assertEqual(report.findings, ())

    def test_deterministic(self) -> None:
        self.assertEqual(validateEnvContract(SCHEMA, EXAMPLE), validateEnvContract(dict(reversed(SCHEMA.items())), EXAMPLE))


class TestParity(unittest.TestCase):
    def test_required_missing_is_error(self) -> None:
        report = validateEnvContract({"API_KEY": {}}, "")
        self.assertEqual(
            report.findings,
            (
                EnvContractFinding(
                    "missing_from_example", "error", "API_KEY", 0, "API_KEY is declared but not documented in .env.example"
                ),
            ),
        )
        self.assertFalse(report.ok)

    def test_optional_missing_is_warning(self) -> None:
        report = validateEnvContract({"LOG_LEVEL": {"required": False}}, "")
        self.assertEqual([f.severity for f in report.findings], ["warning"])
        self.assertTrue(report.ok)

    def test_undeclared_variable(self) -> None:
        report = validateEnvContract({}, "\nEXTRA=1\n")
        finding = report.findings[0]
        self.assertEqual((finding.kind, finding.severity, finding.variable, finding.line), ("undeclared_variable", "warning", "EXTRA", 2))
        self.assertEqual(report.summary.documented, 1)

    def test_duplicate_key_first_wins(self) -> None:
        report = validateEnvContract({"PORT": {"type": "integer"}}, "PORT=80\nPORT=abc\n")
        self.assertEqual(kinds(report), ["duplicate_key"])
        self.assertEqual(report.findings[0].line, 2)
        self.assertIn("line 1 wins", report.findings[0].message)


class TestTypesAndDefaults(unittest.TestCase):
    def check(self, var_type: str, value: str) -> list[str]:
        return kinds(validateEnvContract({"V": {"type": var_type}}, f"V={value}\n"))

    def test_valid_values(self) -> None:
        for var_type, value in [
            ("integer", "-42"),
            ("number", "3.5e2"),
            ("number", ".5"),
            ("boolean", "YES"),
            ("boolean", "0"),
            ("url", "https://example.com/x"),
            ("string", "anything goes"),
        ]:
            with self.subTest(var_type=var_type, value=value):
                self.assertEqual(self.check(var_type, value), [])

    def test_invalid_values(self) -> None:
        for var_type, value in [
            ("integer", "4.2"),
            ("number", "abc"),
            ("boolean", "maybe"),
            ("url", "localhost"),
        ]:
            with self.subTest(var_type=var_type, value=value):
                self.assertEqual(self.check(var_type, value), ["type_mismatch"])

    def test_type_mismatch_does_not_echo_value(self) -> None:
        secret = "hunter" + "2"
        report = validateEnvContract({"PORT": {"type": "integer"}}, f"PORT={secret}\n")
        self.assertEqual(report.findings[0].line, 1)
        self.assertNotIn(secret, report.findings[0].message)

    def test_invalid_default(self) -> None:
        report = validateEnvContract({"PORT": {"type": "integer", "required": False, "default": "eighty"}}, "PORT=\n")
        self.assertEqual(kinds(report), ["invalid_default"])
        self.assertEqual(report.findings[0].severity, "error")

    def test_boolean_default_for_integer_is_invalid(self) -> None:
        report = validateEnvContract({"N": {"type": "integer", "required": False, "default": True}}, "N=\n")
        self.assertEqual(kinds(report), ["invalid_default"])

    def test_default_mismatch(self) -> None:
        report = validateEnvContract({"PORT": {"type": "integer", "required": False, "default": 8000}}, "PORT=9000\n")
        self.assertEqual(kinds(report), ["default_mismatch"])
        self.assertTrue(report.ok)

    def test_required_with_default(self) -> None:
        report = validateEnvContract({"PORT": {"default": "80"}}, "PORT=80\n")
        self.assertEqual(kinds(report), ["required_with_default"])
        self.assertEqual(report.summary.warnings, 1)


class TestTemplateParsing(unittest.TestCase):
    def test_malformed_lines(self) -> None:
        text = "not an assignment\n1BAD=x\nQUOTE=\"open\nTRAIL='a' b\nOK=1\n"
        report = validateEnvContract({"OK": {}}, text)
        self.assertEqual(kinds(report), ["malformed_line"] * 4)
        self.assertEqual([f.line for f in report.findings], [1, 2, 3, 4])
        self.assertEqual({f.variable for f in report.findings}, {""})
        self.assertEqual(report.summary.errors, 4)

    def test_inline_comment_stripped_from_unquoted_value(self) -> None:
        report = validateEnvContract({"PORT": {"type": "integer"}}, "PORT=80 # http\n")
        self.assertEqual(report.findings, ())

    def test_hash_without_space_is_part_of_value(self) -> None:
        report = validateEnvContract({"PORT": {"type": "integer"}}, "PORT=80#http\n")
        self.assertEqual(kinds(report), ["type_mismatch"])

    def test_findings_sorted_by_kind_then_variable(self) -> None:
        schema = {"B": {}, "A": {}, "N": {"type": "integer"}}
        report = validateEnvContract(schema, "Z=1\nN=x\nbad line\n")
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [
                ("malformed_line", ""),
                ("missing_from_example", "A"),
                ("missing_from_example", "B"),
                ("type_mismatch", "N"),
                ("undeclared_variable", "Z"),
            ],
        )


class TestSchemaErrors(unittest.TestCase):
    def test_type_errors(self) -> None:
        for schema in ["PORT", 42, [None], {"PORT": 1}, {"PORT": {"required": "yes"}}, {"PORT": {"default": []}}]:
            with self.subTest(schema=schema):
                with self.assertRaises(TypeError):
                    validateEnvContract(schema, "")

    def test_value_errors(self) -> None:
        for schema in [{"BAD NAME": {}}, {"": {}}, {"PORT": {"type": "list"}}, [{"name": "A"}, {"name": "A"}]]:
            with self.subTest(schema=schema):
                with self.assertRaises(ValueError):
                    validateEnvContract(schema, "")

    def test_missing_name_in_iterable(self) -> None:
        with self.assertRaises(TypeError):
            validateEnvContract([{"type": "string"}], "")

    def test_template_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            validateEnvContract({}, b"A=1")


class TestRecords(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        report = validateEnvContract({"A": {}}, "")
        with self.assertRaises(FrozenInstanceError):
            report.findings[0].kind = "other"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.summary.errors = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
