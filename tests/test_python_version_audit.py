import tempfile
import unittest
from pathlib import Path

from repo_ready.python_version_audit import audit_python_versions, satisfies

PYPROJECT = '[project]\nname = "demo"\nrequires-python = ">=3.11"\n'

MATRIX_WORKFLOW = """\
name: ci
on: push
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.11", "3.12"]  # supported
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
"""


class TestSatisfies(unittest.TestCase):
    def test_lower_bound(self) -> None:
        self.assertTrue(satisfies("3.11", ">=3.11"))
        self.assertTrue(satisfies("3.12.4", ">=3.11"))
        self.assertFalse(satisfies("3.10", ">=3.11"))

    def test_upper_bound_and_combined_clauses(self) -> None:
        self.assertTrue(satisfies("3.12", ">=3.10, <3.13"))
        self.assertFalse(satisfies("3.13", ">=3.10, <3.13"))
        self.assertTrue(satisfies("3.13", ">3.12"))
        self.assertFalse(satisfies("3.12", ">3.12"))
        self.assertTrue(satisfies("3.12", "<=3.12"))

    def test_missing_components_count_as_zero(self) -> None:
        self.assertTrue(satisfies("3.11", "==3.11.0"))
        self.assertFalse(satisfies("3.11", ">=3.11.4"))

    def test_wildcards(self) -> None:
        self.assertTrue(satisfies("3.11.7", "==3.11.*"))
        self.assertTrue(satisfies("3.11", "==3.11.*"))
        self.assertFalse(satisfies("3.12", "==3.11.*"))
        self.assertFalse(satisfies("3.11.2", "!=3.11.*"))
        self.assertTrue(satisfies("3.12", "!=3.11.*"))
        self.assertFalse(satisfies("3.11", "!=3.11"))

    def test_compatible_release(self) -> None:
        self.assertTrue(satisfies("3.12", "~=3.11"))
        self.assertFalse(satisfies("4.0", "~=3.11"))
        self.assertTrue(satisfies("3.11.9", "~=3.11.2"))
        self.assertFalse(satisfies("3.12.0", "~=3.11.2"))

    def test_prefixes_and_suffixes_are_ignored(self) -> None:
        self.assertTrue(satisfies("pypy3.11", ">=3.11"))
        self.assertTrue(satisfies("cpython-3.12", ">=3.11"))
        self.assertTrue(satisfies("3.13-dev", ">=3.11"))
        self.assertTrue(satisfies("3.14t", ">=3.11"))
        self.assertFalse(satisfies("3.10.0rc1", ">=3.11"))

    def test_unusable_inputs_return_none(self) -> None:
        self.assertIsNone(satisfies("3.x", ">=3.11"))
        self.assertIsNone(satisfies("system", ">=3.11"))
        self.assertIsNone(satisfies("3.11", "at least 3.11"))
        self.assertIsNone(satisfies("3.11", ">=3.*"))
        self.assertIsNone(satisfies("3.11", "~=3"))
        self.assertIsNone(satisfies("3.11", ""))


class AuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, content: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def audit(self) -> dict:
        return audit_python_versions(self.root)


class TestAuditHappyPath(AuditTestCase):
    def test_consistent_repo_has_no_drift(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(".python-version", "3.12\n")
        self.write(".github/workflows/ci.yml", MATRIX_WORKFLOW)
        result = self.audit()
        self.assertEqual(
            result,
            {
                "requires_python": ">=3.11",
                "python_version_file": [{"source": ".python-version:1", "version": "3.12"}],
                "workflow_versions": [
                    {"source": ".github/workflows/ci.yml:8", "version": "3.11"},
                    {"source": ".github/workflows/ci.yml:8", "version": "3.12"},
                ],
                "drift": [],
                "warnings": [],
                "ok": True,
            },
        )

    def test_accepts_str_root(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.assertEqual(audit_python_versions(str(self.root))["requires_python"], ">=3.11")

    def test_empty_repo_reports_missing_pyproject(self) -> None:
        result = self.audit()
        self.assertEqual(result["requires_python"], None)
        self.assertEqual(result["python_version_file"], [])
        self.assertEqual(result["workflow_versions"], [])
        self.assertEqual(result["warnings"], ["pyproject.toml not found"])
        self.assertTrue(result["ok"])

    def test_result_is_deterministic(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(".github/workflows/b.yaml", "python-version: '3.9'\n")
        self.write(".github/workflows/a.yml", "python-version: '3.10'\n")
        first = self.audit()
        self.assertEqual(first, self.audit())
        self.assertEqual(
            [pin["source"] for pin in first["workflow_versions"]],
            [".github/workflows/a.yml:1", ".github/workflows/b.yaml:1"],
        )


class TestAuditDrift(AuditTestCase):
    def test_python_version_file_drift(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(".python-version", "# pinned\n3.10.4\n")
        result = self.audit()
        self.assertFalse(result["ok"])
        self.assertEqual(
            result["drift"],
            [
                {
                    "source": ".python-version:2",
                    "version": "3.10.4",
                    "message": "3.10.4 does not satisfy requires-python '>=3.11'",
                }
            ],
        )

    def test_multiple_python_version_lines_are_each_checked(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(".python-version", "3.12\n\n3.9  # legacy\n")
        result = self.audit()
        self.assertEqual(
            [pin["version"] for pin in result["python_version_file"]], ["3.12", "3.9"]
        )
        self.assertEqual([d["source"] for d in result["drift"]], [".python-version:3"])

    def test_flow_matrix_drift(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(
            ".github/workflows/ci.yml",
            MATRIX_WORKFLOW.replace('["3.11", "3.12"]', "['3.9', '3.11', \"3.13\"]"),
        )
        result = self.audit()
        self.assertEqual([d["version"] for d in result["drift"]], ["3.9"])
        self.assertEqual(
            [pin["version"] for pin in result["workflow_versions"]], ["3.9", "3.11", "3.13"]
        )

    def test_block_list_matrix(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = ">=3.10,<3.13"\n')
        self.write(
            ".github/workflows/ci.yml",
            "jobs:\n"
            "  test:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        python-version:\n"
            '          - "3.10"\n'
            "\n"
            "          # comment between items\n"
            "          - '3.12'\n"
            '          - "3.13"\n'
            "        os: [ubuntu-latest]\n",
        )
        result = self.audit()
        self.assertEqual(
            result["workflow_versions"],
            [
                {"source": ".github/workflows/ci.yml:6", "version": "3.10"},
                {"source": ".github/workflows/ci.yml:9", "version": "3.12"},
                {"source": ".github/workflows/ci.yml:10", "version": "3.13"},
            ],
        )
        self.assertEqual([d["source"] for d in result["drift"]], [".github/workflows/ci.yml:10"])

    def test_block_list_at_same_indent_as_key(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(
            ".github/workflows/ci.yml",
            "matrix:\n  python-version:\n  - '3.8'\n  - '3.12'\n  os: [linux]\n",
        )
        result = self.audit()
        self.assertEqual([p["version"] for p in result["workflow_versions"]], ["3.8", "3.12"])
        self.assertEqual([d["version"] for d in result["drift"]], ["3.8"])

    def test_setup_python_scalar_and_include_entry(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(
            ".github/workflows/release.yml",
            "jobs:\n"
            "  build:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        include:\n"
            "          - python-version: '3.10'\n"
            "    steps:\n"
            "      - uses: actions/setup-python@v5\n"
            "        with:\n"
            "          python-version: 3.12 # trailing comment\n",
        )
        result = self.audit()
        self.assertEqual(
            result["workflow_versions"],
            [
                {"source": ".github/workflows/release.yml:6", "version": "3.10"},
                {"source": ".github/workflows/release.yml:10", "version": "3.12"},
            ],
        )
        self.assertEqual([d["version"] for d in result["drift"]], ["3.10"])

    def test_drift_found_without_python_version_file(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = "~=3.12"\n')
        self.write(".github/workflows/ci.yml", "python-version: '3.11'\n")
        self.assertEqual([d["version"] for d in self.audit()["drift"]], ["3.11"])


class TestAuditEdgeCases(AuditTestCase):
    def test_expressions_are_skipped(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(
            ".github/workflows/ci.yml",
            "python-version: ${{ matrix.python }}\npython-version: \"${{ inputs.py }}\"\n",
        )
        result = self.audit()
        self.assertEqual(result["workflow_versions"], [])
        self.assertEqual(result["warnings"], [])

    def test_unresolvable_versions_warn_but_do_not_drift(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(".python-version", "system\n")
        self.write(".github/workflows/ci.yml", "python-version: '3.x'\n")
        result = self.audit()
        self.assertTrue(result["ok"])
        self.assertEqual(
            result["warnings"],
            [
                ".python-version:1: cannot resolve Python version 'system'",
                ".github/workflows/ci.yml:1: cannot resolve Python version '3.x'",
            ],
        )

    def test_unquoted_float_like_version_warns(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = ">=3.10"\n')
        self.write(".github/workflows/ci.yml", "python-version: [3.10, 3.11, '3.20']\n")
        result = self.audit()
        self.assertEqual(
            result["warnings"],
            [".github/workflows/ci.yml:1: unquoted 3.10 is read by YAML as a float; quote it"],
        )
        self.assertTrue(result["ok"])

    def test_missing_requires_python_lists_versions_without_checking(self) -> None:
        self.write("pyproject.toml", '[project]\nname = "demo"\n')
        self.write(".python-version", "2.7\n")
        result = self.audit()
        self.assertIsNone(result["requires_python"])
        self.assertEqual(result["python_version_file"], [{"source": ".python-version:1", "version": "2.7"}])
        self.assertEqual(result["drift"], [])
        self.assertEqual(result["warnings"], ["pyproject.toml does not declare project.requires-python"])

    def test_invalid_toml_warns(self) -> None:
        self.write("pyproject.toml", "[project\n")
        self.assertEqual(self.audit()["warnings"], ["pyproject.toml could not be parsed"])

    def test_unparseable_specifier_warns_and_skips_checks(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = "3.11+"\n')
        self.write(".python-version", "2.7\n")
        result = self.audit()
        self.assertEqual(result["requires_python"], "3.11+")
        self.assertEqual(result["drift"], [])
        self.assertEqual(result["warnings"], ["pyproject.toml: cannot parse requires-python '3.11+'"])

    def test_unrelated_keys_and_other_files_are_ignored(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(
            ".github/workflows/ci.yml",
            "python-version-file: .python-version\n# python-version: '2.7'\nname: 'python-version: 2.7'\n",
        )
        self.write(".github/workflows/notes.txt", "python-version: '2.7'\n")
        result = self.audit()
        self.assertEqual(result["workflow_versions"], [])
        self.assertTrue(result["ok"])


if __name__ == "__main__":
    unittest.main()
