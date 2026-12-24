import json
import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvContractReport,
    EnvExampleParseError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration

PORT=8080  # type: int
export DEBUG=false # type: bool
SITE="https://example.com/#top"  # type: url
SIGNING=changeme # type: secret
NAME='Repo # Ready'
"""

VALID = {
    "PORT": "80",
    "DEBUG": "TRUE",
    "SITE": "http://localhost:3000",
    "SIGNING": "s3cr3t-value",
    "NAME": "anything",
}


def everything(report: EnvContractReport) -> str:
    return "\n".join([repr(report), report.format(), json.dumps(report.to_dict())])


class TestParse(unittest.TestCase):
    def test_names_types_and_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(list(specs), ["PORT", "DEBUG", "SITE", "SIGNING", "NAME"])
        self.assertEqual([spec.type for spec in specs.values()], ["int", "bool", "url", "secret", None])
        self.assertEqual(specs["SITE"].value, "https://example.com/#top")
        self.assertEqual(specs["NAME"].value, "Repo # Ready")
        self.assertEqual(specs["PORT"].line, 3)
        self.assertTrue(specs["SIGNING"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_value_edge_cases(self) -> None:
        specs = parse_env_example('\ufeffA= # type: int\r\nB=x#y\nC="say \\"hi\\""\nD=\n')
        self.assertEqual([spec.value for spec in specs.values()], ["", "x#y", 'say "hi"', ""])
        self.assertEqual(specs["A"].type, "int")

    def test_first_definition_wins_and_sensitivity_sticks(self) -> None:
        spec = parse_env_example("A=1 # type: int\nA=2 # type: secret\n")["A"]
        self.assertEqual((spec.value, spec.type, spec.line, spec.sensitive), ("1", "int", 1, True))

    def test_repr_hides_example_value(self) -> None:
        self.assertNotIn("hunter2", repr(parse_env_example("API_TOKEN=hunter2")))

    def test_errors_report_line_without_content(self) -> None:
        bad_lines = [
            "hunter2",
            'A="hunter2',
            "A='hunter2' trailing",
            "A=1 # type: hunter2",
            "A=hunter2 # type: int|bool",
            "A=hunter2 # type: url # type: secret",
        ]
        for bad in bad_lines:
            with self.subTest(bad=bad):
                with self.assertRaises(EnvExampleParseError) as caught:
                    parse_env_example("OK=1\n" + bad)
                self.assertEqual(caught.exception.line, 2)
                self.assertNotIn("hunter2", str(caught.exception))

    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "ok")

    def test_missing_and_extra_are_sorted(self) -> None:
        report = check_env_contract("B=\nA=\n", {"Z": "1", "Y": "2"})
        self.assertFalse(report.ok)
        self.assertEqual(
            [(finding.kind, finding.variable) for finding in report.findings],
            [(MISSING_KEY, "A"), (MISSING_KEY, "B"), (EXTRA_KEY, "Y"), (EXTRA_KEY, "Z")],
        )

    def test_type_errors(self) -> None:
        candidate = {**VALID, "PORT": "8.5", "DEBUG": "maybe", "SITE": "localhost"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([finding.variable for finding in report.findings], ["DEBUG", "PORT", "SITE"])
        self.assertEqual({finding.kind for finding in report.findings}, {TYPE_MISMATCH})
        self.assertEqual(report.findings[1].message, "PORT expects type int, got '8.5'")

    def test_boundary_type_values(self) -> None:
        for annotation, value in [("int", ""), ("int", " 1"), ("bool", ""), ("url", "http://[bad"), ("url", "http://a b")]:
            with self.subTest(annotation=annotation, value=value):
                self.assertFalse(check_env_contract(f"A= # type: {annotation}", {"A": value}).ok)
        self.assertTrue(check_env_contract("A= # type: int", {"A": "-12"}).ok)

    def test_invalid_candidate(self) -> None:
        for candidate in (["A"], {1: "x"}, {"A": 1}):
            with self.subTest(candidate=candidate):
                with self.assertRaises(TypeError):
                    check_env_contract("A=", candidate)  # type: ignore[arg-type]


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "DATABASE_URL"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY", "AUTHOR"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_sensitive_named_mismatch_is_masked(self) -> None:
        report = check_env_contract("API_TOKEN=1 # type: int", {"API_TOKEN": "hunter2"})
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn("hunter2", everything(report))

    def test_secret_copied_into_other_variable_is_masked(self) -> None:
        example = "SIGNING= # type: secret\nPORT=1 # type: int"
        report = check_env_contract(example, {"SIGNING": "hunter2", "PORT": "x-hunter2"})
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn("hunter2", everything(report))

    def test_extra_secret_and_url_credentials_are_masked(self) -> None:
        report = check_env_contract(
            "PORT=1 # type: int", {"PORT": "http://u:pw123@host", "EXTRA_TOKEN": "hunter2"}
        )
        output = everything(report)
        self.assertNotIn("pw123", output)
        self.assertNotIn("hunter2", output)


if __name__ == "__main__":
    unittest.main()
