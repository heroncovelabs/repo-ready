import json
import unittest

from repo_ready.env_matrix_validator import (
    MINIMUM_VERSIONS,
    MODERN_VERSIONS,
    MatrixFinding,
    audit_ci_matrix,
    suggest_modern_matrix,
)


def summary(findings: list[MatrixFinding]) -> list[tuple[str, str]]:
    """Map findings to ``(location, status)`` pairs for compact assertions."""
    return [(f.location, f.status) for f in findings]


class TestAuditHappyPaths(unittest.TestCase):
    def test_modern_matrix_has_no_findings(self) -> None:
        matrix = {
            "os": ["ubuntu-latest", "macos-14", "windows-2022"],
            "python-version": ["3.11", "3.12", "3.13"],
            "node-version": ["20.x", "22", "v24.1.0"],
            "go-version": ["1.22", "1.23.4", "go1.24"],
        }
        self.assertEqual(audit_ci_matrix(matrix), [])

    def test_empty_matrix(self) -> None:
        self.assertEqual(audit_ci_matrix({}), [])
        self.assertEqual(suggest_modern_matrix({}), {})

    def test_minimum_versions_are_supported(self) -> None:
        self.assertEqual(MINIMUM_VERSIONS, {"python": (3, 11), "node": (20,), "go": (1, 22)})
        matrix = {"python-version": ["3.11.0"], "node-version": [20], "go-version": ["1.22.0"]}
        self.assertEqual(audit_ci_matrix(matrix), [])

    def test_aliases_and_expressions_are_accepted(self) -> None:
        matrix = {
            "node-version": ["lts/*", "lts/-1", "latest", "current"],
            "go-version": ["stable", "oldstable"],
            "python-version": ["${{ inputs.python }}", "3.x", "3.14-dev", "pypy3.11"],
        }
        self.assertEqual(audit_ci_matrix(matrix), [])

    def test_unrelated_keys_are_ignored(self) -> None:
        matrix = {"toxenv": ["py38", "lint"], "experimental": [True], "shard": [1, 2]}
        self.assertEqual(audit_ci_matrix(matrix), [])


class TestAuditFindings(unittest.TestCase):
    def test_eol_python_versions(self) -> None:
        findings = audit_ci_matrix({"python-version": ["3.8", "3.10", "3.11", "3.9.18", "2.7"]})
        self.assertEqual(
            summary(findings),
            [
                ("python-version[0]", "eol"),
                ("python-version[1]", "eol"),
                ("python-version[3]", "eol"),
                ("python-version[4]", "eol"),
            ],
        )
        first = findings[0]
        self.assertEqual(
            (first.key, first.subject, first.value, first.severity), ("python-version", "python", "3.8", "error")
        )
        self.assertIn("minimum supported is 3.11", first.message)
        self.assertIn("3.11, 3.12, 3.13", first.suggestion)

    def test_eol_node_and_go_versions(self) -> None:
        findings = audit_ci_matrix(
            {"node-version": ["16", "18.x", "v14.21.3", 20], "go-version": ["1.21", "go1.19.5", "1.22"]}
        )
        self.assertEqual(
            summary(findings),
            [
                ("node-version[0]", "eol"),
                ("node-version[1]", "eol"),
                ("node-version[2]", "eol"),
                ("go-version[0]", "eol"),
                ("go-version[1]", "eol"),
            ],
        )
        self.assertEqual({f.subject for f in findings}, {"node", "go"})

    def test_partial_versions_compare_on_given_parts(self) -> None:
        findings = audit_ci_matrix({"python-version": ["2.x", "3.x"], "go-version": ["1.x"]})
        self.assertEqual(summary(findings), [("python-version[0]", "eol")])

    def test_alternate_key_spellings(self) -> None:
        findings = audit_ci_matrix(
            {"python": ["3.7"], "Node-Version": ["12"], "node_js": ["10"], "go_version": ["1.18"]}
        )
        self.assertEqual(
            [(f.key, f.subject) for f in findings],
            [("python", "python"), ("Node-Version", "node"), ("node_js", "node"), ("go_version", "go")],
        )

    def test_unquoted_float_versions(self) -> None:
        findings = audit_ci_matrix({"python-version": [3.1, 3.12], "go-version": [1.2]})
        self.assertEqual(
            summary(findings),
            [
                ("python-version[0]", "unquoted_number"),
                ("python-version[0]", "eol"),
                ("python-version[1]", "unquoted_number"),
                ("go-version[0]", "unquoted_number"),
                ("go-version[0]", "eol"),
            ],
        )
        self.assertEqual(findings[2].severity, "warning")
        self.assertEqual(findings[2].suggestion, 'quote it: "3.12"')

    def test_integer_node_version_is_not_flagged_as_number(self) -> None:
        self.assertEqual(audit_ci_matrix({"node-version": [22]}), [])

    def test_unrecognized_runtime_values(self) -> None:
        findings = audit_ci_matrix({"python-version": ["graalpy", None, True, ""]})
        self.assertEqual(
            summary(findings),
            [
                ("python-version[0]", "unrecognized"),
                ("python-version[1]", "unrecognized"),
                ("python-version[2]", "unrecognized"),
                ("python-version[3]", "unrecognized"),
            ],
        )
        self.assertTrue(all(f.severity == "warning" for f in findings))

    def test_retired_runners(self) -> None:
        findings = audit_ci_matrix({"os": ["ubuntu-20.04", "ubuntu-latest", "Windows-2019", "macos-12"]})
        self.assertEqual(
            [(f.location, f.status, f.suggestion) for f in findings],
            [
                ("os[0]", "retired_runner", "use ubuntu-latest"),
                ("os[2]", "retired_runner", "use windows-latest"),
                ("os[3]", "retired_runner", "use macos-latest"),
            ],
        )
        self.assertEqual(findings[0].subject, "os")

    def test_runner_label_lists_are_ignored(self) -> None:
        self.assertEqual(audit_ci_matrix({"runs-on": [["self-hosted", "linux"]]}), [])

    def test_include_entries_are_audited(self) -> None:
        matrix = {
            "python-version": ["3.12"],
            "include": [
                {"python-version": "3.12", "os": "ubuntu-latest"},
                {"python-version": "3.9", "os": "windows-2019", "experimental": True},
                "not-a-mapping",
            ],
        }
        self.assertEqual(
            summary(audit_ci_matrix(matrix)),
            [("include[1].python-version", "eol"), ("include[1].os", "retired_runner")],
        )

    def test_exclude_entries_are_not_audited(self) -> None:
        matrix = {"python-version": ["3.12"], "exclude": [{"python-version": "3.8", "os": "macos-11"}]}
        self.assertEqual(audit_ci_matrix(matrix), [])

    def test_scalar_axis_is_treated_as_single_value(self) -> None:
        findings = audit_ci_matrix({"node-version": "18"})
        self.assertEqual(summary(findings), [("node-version", "eol")])

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            audit_ci_matrix(["3.8"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            suggest_modern_matrix("python-version: 3.8")  # type: ignore[arg-type]

    def test_findings_are_frozen_and_serializable(self) -> None:
        finding = audit_ci_matrix({"go-version": ["1.20"]})[0]
        with self.assertRaises(AttributeError):
            finding.status = "ok"  # type: ignore[misc]
        data = finding.to_dict()
        self.assertEqual(data["location"], "go-version[0]")
        self.assertEqual(json.loads(json.dumps(data)), data)

    def test_deterministic(self) -> None:
        matrix = {"os": ["ubuntu-18.04"], "python-version": ["3.6", 3.10], "node-version": ["14"]}
        self.assertEqual(audit_ci_matrix(matrix), audit_ci_matrix(matrix))


class TestSuggestModernMatrix(unittest.TestCase):
    def test_drops_eol_and_replaces_runners(self) -> None:
        matrix = {
            "os": ["ubuntu-20.04", "ubuntu-latest", "macos-13"],
            "python-version": ["3.8", "3.11", 3.12],
            "toxenv": ["py"],
        }
        self.assertEqual(
            suggest_modern_matrix(matrix),
            {
                "os": ["ubuntu-latest", "macos-latest"],
                "python-version": ["3.11", "3.12"],
                "toxenv": ["py"],
            },
        )

    def test_empty_axis_falls_back_to_modern_versions(self) -> None:
        suggested = suggest_modern_matrix({"node-version": ["14", "16"], "go-version": ["1.20"]})
        self.assertEqual(suggested["node-version"], list(MODERN_VERSIONS["node"]))
        self.assertEqual(suggested["go-version"], list(MODERN_VERSIONS["go"]))

    def test_suggestion_passes_audit(self) -> None:
        matrix = {
            "os": ["ubuntu-18.04", "windows-2019"],
            "python-version": ["2.7", "3.6", 3.1],
            "node-version": ["12.x"],
            "include": [{"python-version": "3.7", "os": "ubuntu-latest"}],
        }
        self.assertEqual(audit_ci_matrix(suggest_modern_matrix(matrix)), [])

    def test_include_and_exclude_are_cleaned(self) -> None:
        matrix = {
            "os": ["ubuntu-latest", "macos-latest"],
            "python-version": ["3.9", "3.12"],
            "include": [
                {"python-version": "3.9", "os": "ubuntu-latest"},
                {"python-version": 3.13, "os": "macos-12", "experimental": True},
            ],
            "exclude": [
                {"python-version": "3.9", "os": "macos-latest"},
                {"python-version": "3.12", "os": "macos-latest"},
                {"shard": 1},
            ],
        }
        suggested = suggest_modern_matrix(matrix)
        self.assertEqual(
            suggested["include"], [{"python-version": "3.13", "os": "macos-latest", "experimental": True}]
        )
        self.assertEqual(
            suggested["exclude"], [{"python-version": "3.12", "os": "macos-latest"}, {"shard": 1}]
        )
        self.assertEqual(list(suggested), list(matrix))

    def test_unrecognized_and_alias_values_are_kept(self) -> None:
        suggested = suggest_modern_matrix({"node-version": ["lts/*", "${{ env.NODE }}", "10"]})
        self.assertEqual(suggested, {"node-version": ["lts/*", "${{ env.NODE }}"]})

    def test_input_is_not_mutated(self) -> None:
        matrix = {
            "python-version": ["3.8", "3.12"],
            "include": [{"python-version": "3.12", "extra": {"flags": ["-x"]}}],
        }
        snapshot = json.loads(json.dumps(matrix))
        suggested = suggest_modern_matrix(matrix)
        suggested["include"][0]["extra"]["flags"].append("-v")
        self.assertEqual(matrix, snapshot)


if __name__ == "__main__":
    unittest.main()
