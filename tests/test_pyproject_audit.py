import tempfile
import unittest
from pathlib import Path

from repo_ready.pyproject_audit import PYPROJECT, REQUIRED_FIELDS, audit_pyproject, specifier_bounds

PINNED = """\
[build-system]
requires = ["setuptools>=68,<70"]
build-backend = "setuptools.build_meta"

[project]
name = "demo"
version = "1.0.0"
license = {text = "MIT"}
requires-python = ">=3.11,<4"
dependencies = [
    "requests==2.31.0",
    "attrs~=23.1",
    "click[colors]>=8,<9; python_version >= '3.11'",
    "pkg @ https://example.invalid/pkg-1.0.tar.gz",
]

[project.optional-dependencies]
test = ["pytest>=7,<9"]
"""


class AuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def audit(self, text: str) -> dict:
        (self.root / PYPROJECT).write_text(text, encoding="utf-8")
        return audit_pyproject(self.root)

    def rules(self, result: dict) -> list[tuple[str, str, str | None]]:
        return [(f["rule_id"], f["field"], f["requirement"]) for f in result["findings"]]


class TestSpecifierBounds(unittest.TestCase):
    def test_operators(self) -> None:
        cases = {
            "": (False, False),
            "==1.0": (True, True),
            "==1.*": (True, True),
            "===1.0": (True, True),
            "~=1.4": (True, True),
            ">=1": (True, False),
            ">1": (True, False),
            "<=2": (False, True),
            "<2": (False, True),
            "!=1.5": (False, False),
            ">=1, !=1.5, <2": (True, True),
        }
        for spec, expected in cases.items():
            with self.subTest(spec=spec):
                self.assertEqual(specifier_bounds(spec), expected)

    def test_invalid(self) -> None:
        self.assertIsNone(specifier_bounds("latest"))
        self.assertIsNone(specifier_bounds(">=1,"))


class TestAuditPyproject(AuditTestCase):
    def test_fully_pinned_project_is_ok(self) -> None:
        result = self.audit(PINNED)
        self.assertEqual(
            result,
            {"pyproject_present": True, "parse_error": False, "missing_fields": [], "findings": [], "ok": True},
        )

    def test_missing_file(self) -> None:
        result = audit_pyproject(self.root)
        self.assertFalse(result["pyproject_present"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing_fields"], list(REQUIRED_FIELDS))
        self.assertEqual(self.rules(result), [("missing-pyproject", PYPROJECT, None)])

    def test_not_a_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_pyproject(self.root / "absent")

    def test_invalid_toml(self) -> None:
        result = self.audit("[project\nname = 'x'\n")
        self.assertTrue(result["parse_error"])
        self.assertFalse(result["ok"])
        self.assertEqual(self.rules(result), [("invalid-toml", PYPROJECT, None)])

    def test_empty_file_reports_every_required_field(self) -> None:
        result = self.audit("")
        self.assertEqual(result["missing_fields"], list(REQUIRED_FIELDS))
        self.assertEqual(
            self.rules(result),
            [
                ("missing-field", "project.name", None),
                ("missing-field", "project.version", None),
                ("missing-field", "project.requires-python", None),
                ("missing-field", "project.license", None),
                ("missing-field", "build-system", None),
            ],
        )

    def test_dynamic_fields_count_as_present(self) -> None:
        result = self.audit(
            '[build-system]\nrequires = ["hatchling==1.21.0"]\n'
            '[project]\nname = "demo"\ndynamic = ["version", "license", "requires-python"]\n'
        )
        self.assertEqual(result["missing_fields"], [])
        self.assertTrue(result["ok"])

    def test_name_cannot_be_dynamic(self) -> None:
        result = self.audit(PINNED.replace('name = "demo"', 'dynamic = ["name"]'))
        self.assertEqual(result["missing_fields"], ["name"])

    def test_build_system_without_requires(self) -> None:
        result = self.audit(PINNED.replace('requires = ["setuptools>=68,<70"]\n', ""))
        self.assertEqual(result["missing_fields"], ["build-system"])
        self.assertEqual(self.rules(result), [("missing-field", "build-system", None)])

    def test_license_string_and_invalid_values(self) -> None:
        self.assertTrue(self.audit(PINNED.replace('{text = "MIT"}', '"MIT"'))["ok"])
        self.assertTrue(self.audit(PINNED.replace('{text = "MIT"}', '{file = "LICENSE"}'))["ok"])
        result = self.audit(PINNED.replace('{text = "MIT"}', "{}").replace('"1.0.0"', "1"))
        self.assertEqual(result["missing_fields"], [])
        self.assertEqual(
            self.rules(result),
            [("invalid-field", "project.version", None), ("invalid-field", "project.license", None)],
        )

    def test_unbounded_specifiers_are_flagged(self) -> None:
        text = PINNED.replace('">=3.11,<4"', '">=3.11"').replace(
            '"requests==2.31.0",', '"requests",\n    "urllib3<3",\n    "six!=1.0",'
        )
        text = text.replace('["setuptools>=68,<70"]', '["setuptools>=68", "wheel"]')
        text = text.replace('["pytest>=7,<9"]', '["pytest > 7"]')
        result = self.audit(text)
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing_fields"], [])
        self.assertEqual(
            self.rules(result),
            [
                ("no-upper-bound", "project.requires-python", ">=3.11"),
                ("no-lower-bound", "project.dependencies", "requests"),
                ("no-upper-bound", "project.dependencies", "requests"),
                ("no-lower-bound", "project.dependencies", "urllib3<3"),
                ("no-lower-bound", "project.dependencies", "six!=1.0"),
                ("no-upper-bound", "project.dependencies", "six!=1.0"),
                ("no-upper-bound", "project.optional-dependencies.test", "pytest > 7"),
                ("no-upper-bound", "build-system.requires", "setuptools>=68"),
                ("no-lower-bound", "build-system.requires", "wheel"),
                ("no-upper-bound", "build-system.requires", "wheel"),
            ],
        )

    def test_markers_do_not_count_as_bounds(self) -> None:
        result = self.audit(PINNED.replace('"requests==2.31.0"', "\"requests; python_version < '3.13'\""))
        self.assertEqual(
            self.rules(result),
            [
                ("no-lower-bound", "project.dependencies", "requests; python_version < '3.13'"),
                ("no-upper-bound", "project.dependencies", "requests; python_version < '3.13'"),
            ],
        )

    def test_parenthesized_specifiers(self) -> None:
        self.assertTrue(self.audit(PINNED.replace('"requests==2.31.0"', '"requests (>=2,<3)"'))["ok"])

    def test_invalid_requirements(self) -> None:
        text = PINNED.replace('"requests==2.31.0"', '"requests latest", 7').replace(
            '["pytest>=7,<9"]', '"pytest"'
        )
        result = self.audit(text)
        self.assertEqual(
            self.rules(result),
            [
                ("invalid-specifier", "project.dependencies", "requests latest"),
                ("invalid-field", "project.dependencies", None),
                ("invalid-field", "project.optional-dependencies.test", None),
            ],
        )

    def test_result_is_deterministic(self) -> None:
        first = self.audit(PINNED + 'docs = ["sphinx", "furo>=2023"]\n')
        self.assertFalse(first["ok"])
        self.assertEqual(first, audit_pyproject(self.root))


if __name__ == "__main__":
    unittest.main()
