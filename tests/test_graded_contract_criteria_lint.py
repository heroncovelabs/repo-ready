import copy
import unittest

from repo_ready.graded_contract_criteria_lint import (
    CriteriaLintError,
    Finding,
    is_testable_statement,
    lint_contract,
)

VALID_CONTRACT = {
    "criteria": [
        {
            "id": "C1",
            "must": True,
            "statement": "`pytest -q tests/test_lint.py` passes in the public repo.",
        },
        {
            "id": "scope",
            "must": True,
            "statement": "All changes stay within allowed_paths of the private repo.",
        },
    ],
    "allowed_paths": ["src/pkg/lint.py", "tests/test_lint.py"],
    "immutable_paths": ["pyproject.toml", "tests/test_smoke.py"],
}


def contract(**overrides):
    data = copy.deepcopy(VALID_CONTRACT)
    data.update(overrides)
    return data


def codes(report):
    return [finding.code for finding in report.findings]


class TestValidContract(unittest.TestCase):
    def test_valid_contract_has_no_findings(self) -> None:
        report = lint_contract(contract())
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "Graded contract criteria lint: OK")

    def test_expected_paths_fallback(self) -> None:
        data = contract()
        data["expected_paths"] = data.pop("allowed_paths")
        self.assertTrue(lint_contract(data).ok)

    def test_must_defaults_to_true(self) -> None:
        data = contract()
        for criterion in data["criteria"]:
            del criterion["must"]
        self.assertTrue(lint_contract(data).ok)


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_raises(self) -> None:
        for value in (None, [], "criteria", 3):
            with self.subTest(value=value):
                with self.assertRaises(CriteriaLintError):
                    lint_contract(value)  # type: ignore[arg-type]

    def test_empty_contract(self) -> None:
        self.assertEqual(
            codes(lint_contract({})), ["missing-allowed-paths", "missing-criteria"]
        )

    def test_criteria_not_a_list(self) -> None:
        self.assertEqual(codes(lint_contract(contract(criteria="C1"))), ["missing-criteria"])

    def test_criterion_not_a_mapping(self) -> None:
        data = contract()
        data["criteria"].append("just text")
        self.assertEqual(
            lint_contract(data).findings,
            (Finding("invalid-criterion", "criteria[2]", "criterion must be a mapping"),),
        )

    def test_missing_id_and_statement(self) -> None:
        data = contract()
        data["criteria"].append({"id": "  ", "statement": 7})
        self.assertEqual(codes(lint_contract(data)), ["missing-id", "missing-statement"])

    def test_non_boolean_must(self) -> None:
        data = contract()
        data["criteria"][0]["must"] = "yes"
        self.assertEqual(codes(lint_contract(data)), ["invalid-must"])

    def test_invalid_paths(self) -> None:
        data = contract(allowed_paths=["/etc/passwd", "../outside", 5, "src/ok.py"])
        report = lint_contract(data)
        self.assertEqual(codes(report), ["invalid-allowed-path"] * 3)

    def test_allowed_paths_not_a_list(self) -> None:
        self.assertEqual(
            codes(lint_contract(contract(allowed_paths="src"))), ["missing-allowed-paths"]
        )
        self.assertEqual(
            codes(lint_contract(contract(allowed_paths=[]))), ["missing-allowed-paths"]
        )

    def test_immutable_paths_not_a_list(self) -> None:
        self.assertEqual(
            codes(lint_contract(contract(immutable_paths="pyproject.toml"))),
            ["invalid-immutable-paths"],
        )


class TestCriteria(unittest.TestCase):
    def test_duplicate_ids(self) -> None:
        data = contract()
        data["criteria"].append(copy.deepcopy(data["criteria"][0]))
        self.assertEqual(codes(lint_contract(data)), ["duplicate-id"])

    def test_untestable_statements(self) -> None:
        for statement in (
            "Works.",
            "Code is TBD for the Graded job.",
            "Handle errors as appropriate in the module.",
            "Add tests ??? for the public repo.",
        ):
            with self.subTest(statement=statement):
                data = contract()
                data["criteria"][0]["statement"] = statement
                self.assertEqual(codes(lint_contract(data)), ["untestable-statement"])

    def test_is_testable_statement(self) -> None:
        self.assertTrue(is_testable_statement("`make test` exits with status 0."))
        self.assertFalse(is_testable_statement("Make it better"))
        self.assertFalse(is_testable_statement("Fix the todo list etc. in docs"))

    def test_missing_scope(self) -> None:
        data = contract()
        data["criteria"] = data["criteria"][:1]
        self.assertEqual(
            lint_contract(data).findings,
            (Finding("missing-scope", "", "no criterion with id 'scope'"),),
        )

    def test_scope_not_mandatory(self) -> None:
        data = contract()
        data["criteria"][1]["must"] = False
        self.assertEqual(codes(lint_contract(data)), ["scope-not-mandatory"])


class TestAllowedPaths(unittest.TestCase):
    def test_duplicate_after_normalization(self) -> None:
        data = contract(allowed_paths=["src/a.py", "./src//a.py"])
        self.assertEqual(
            lint_contract(data).findings,
            (Finding("duplicate-allowed-path", "src/a.py", "listed more than once"),),
        )

    def test_nested_paths_overlap(self) -> None:
        data = contract(allowed_paths=["src/pkg/a.py", "src"])
        self.assertEqual(
            lint_contract(data).findings,
            (Finding("overlapping-allowed-paths", "src", "overlaps 'src/pkg/a.py'"),),
        )

    def test_glob_paths_overlap(self) -> None:
        data = contract(allowed_paths=["tests/test_l*.py", "tests/test_lint.py"])
        self.assertEqual(codes(lint_contract(data)), ["overlapping-allowed-paths"])

    def test_sibling_paths_are_disjoint(self) -> None:
        data = contract(allowed_paths=["src/a.py", "src/ab.py", "docs"])
        self.assertTrue(lint_contract(data).ok)

    def test_allowed_path_overlaps_immutable(self) -> None:
        data = contract(allowed_paths=["tests"])
        self.assertEqual(
            lint_contract(data).findings,
            (
                Finding(
                    "allowed-path-immutable",
                    "tests",
                    "overlaps immutable 'tests/test_smoke.py'",
                ),
            ),
        )


class TestDeterminism(unittest.TestCase):
    def test_input_order_does_not_change_report(self) -> None:
        data = contract(allowed_paths=["b", "a", "b/c", "a"])
        data["criteria"] = [{"id": "C1", "statement": "tbd"}]
        reversed_data = copy.deepcopy(data)
        reversed_data["allowed_paths"].reverse()
        first, second = lint_contract(data), lint_contract(reversed_data)
        self.assertEqual(first, second)
        self.assertEqual(first.findings, tuple(sorted(first.findings)))

    def test_render_lists_findings(self) -> None:
        data = contract()
        data["criteria"] = data["criteria"][:1]
        self.assertEqual(
            lint_contract(data).render(),
            "Graded contract criteria lint: 1 finding(s)\n"
            "  missing-scope: no criterion with id 'scope'",
        )

    def test_input_is_not_mutated(self) -> None:
        data = contract(allowed_paths=["b", "a"])
        snapshot = copy.deepcopy(data)
        lint_contract(data)
        self.assertEqual(data, snapshot)


if __name__ == "__main__":
    unittest.main()
