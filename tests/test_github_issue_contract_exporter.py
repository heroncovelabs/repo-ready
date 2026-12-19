import json
import unittest

from repo_ready.assign_to_ormas_workflow import DEFAULT_LABEL, parse_issue_request
from repo_ready.github_issue_contract_exporter import (
    DEFAULT_VERIFY_COMMAND,
    MARKER,
    IssueContractDraft,
    IssueContractError,
    export_github_issue_contracts,
)

FINDING = {
    "id": "deps-001",
    "title": "Replace deprecated imp module",
    "priority": "high",
    "category": "deps",
    "description": "imp was removed in Python 3.12.",
    "target_files": ["src/app/loader.py"],
    "allowed_paths": ["tests/test_loader.py"],
    "verify_command": "pytest -q tests/test_loader.py",
    "acceptance_criteria": ["loader no longer imports imp", "loader tests pass"],
}


def finding(**overrides):
    return {**FINDING, **overrides}


class TestHappyPath(unittest.TestCase):
    def setUp(self) -> None:
        (self.draft,) = export_github_issue_contracts([FINDING])

    def test_returns_draft_with_contract_fields(self) -> None:
        self.assertIsInstance(self.draft, IssueContractDraft)
        self.assertEqual(self.draft.finding_id, "deps-001")
        self.assertEqual(self.draft.title, "Replace deprecated imp module")
        self.assertEqual(self.draft.priority, "high")
        self.assertEqual(self.draft.target_files, ("src/app/loader.py",))
        self.assertEqual(self.draft.allowed_paths, ("src/app/loader.py", "tests/test_loader.py"))
        self.assertEqual(self.draft.verify_command, "pytest -q tests/test_loader.py")
        self.assertEqual(
            self.draft.acceptance_criteria,
            ("loader no longer imports imp", "loader tests pass"),
        )
        self.assertEqual(self.draft.labels, (DEFAULT_LABEL, "priority:high", "category:deps"))

    def test_body_markdown(self) -> None:
        expected = "\n".join(
            [
                MARKER,
                "**Finding:** `deps-001` · **Priority:** high · **Category:** deps",
                "",
                "## Summary",
                "",
                "imp was removed in Python 3.12.",
                "",
                "## Target files",
                "",
                "- `src/app/loader.py`",
                "",
                "## Scope",
                "",
                "- `src/app/loader.py`",
                "- `tests/test_loader.py`",
                "",
                "## Verification",
                "",
                "```sh",
                "pytest -q tests/test_loader.py",
                "```",
                "",
                "## Acceptance criteria",
                "",
                "- [ ] loader no longer imports imp",
                "- [ ] loader tests pass",
                "",
            ]
        )
        self.assertEqual(self.draft.body, expected)

    def test_body_round_trips_through_assign_workflow_parser(self) -> None:
        parsed = parse_issue_request(self.draft.body)
        self.assertEqual(parsed["scope"], list(self.draft.allowed_paths))
        self.assertEqual(parsed["criteria"], list(self.draft.acceptance_criteria))

    def test_payload_is_json_serializable(self) -> None:
        payload = self.draft.to_payload()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        self.assertEqual(payload["title"], self.draft.title)
        self.assertEqual(payload["body"], self.draft.body)
        self.assertEqual(payload["labels"], [DEFAULT_LABEL, "priority:high", "category:deps"])
        self.assertEqual(
            payload["contract"],
            {
                "finding_id": "deps-001",
                "priority": "high",
                "category": "deps",
                "target_files": ["src/app/loader.py"],
                "allowed_paths": ["src/app/loader.py", "tests/test_loader.py"],
                "verify_command": "pytest -q tests/test_loader.py",
                "acceptance_criteria": ["loader no longer imports imp", "loader tests pass"],
            },
        )

    def test_to_json_is_canonical(self) -> None:
        text = self.draft.to_json()
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), self.draft.to_payload())
        self.assertEqual(text, json.dumps(self.draft.to_payload(), indent=2, sort_keys=True) + "\n")

    def test_draft_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            self.draft.title = "changed"  # type: ignore[misc]


class TestDefaults(unittest.TestCase):
    def test_minimal_finding(self) -> None:
        (draft,) = export_github_issue_contracts([{"title": "Fix it", "target_files": "src/a.py"}])
        self.assertEqual(draft.finding_id, "finding-1")
        self.assertEqual(draft.priority, "medium")
        self.assertEqual(draft.category, "general")
        self.assertEqual(draft.allowed_paths, ("src/a.py",))
        self.assertEqual(draft.verify_command, DEFAULT_VERIFY_COMMAND)
        self.assertEqual(draft.acceptance_criteria, ("Fix it", "`pytest -q` passes"))
        self.assertNotIn("## Summary", draft.body)

    def test_default_ids_follow_input_position(self) -> None:
        drafts = export_github_issue_contracts(
            [{"title": "A", "target_files": "a.py"}, {"title": "B", "target_files": "b.py"}]
        )
        self.assertEqual([d.finding_id for d in drafts], ["finding-1", "finding-2"])

    def test_priority_is_case_insensitive(self) -> None:
        (draft,) = export_github_issue_contracts([finding(priority=" CRITICAL ")])
        self.assertEqual(draft.priority, "critical")

    def test_category_label_is_slugged(self) -> None:
        (draft,) = export_github_issue_contracts([finding(category="CI / Build")])
        self.assertEqual(draft.category, "CI / Build")
        self.assertEqual(draft.labels[-1], "category:ci-build")


class TestPaths(unittest.TestCase):
    def test_paths_are_normalized_sorted_and_deduplicated(self) -> None:
        (draft,) = export_github_issue_contracts(
            [
                finding(
                    target_files=["./src\\b.py", "src/a.py", "src/./a.py"],
                    allowed_paths=["tests/", "src/a.py"],
                )
            ]
        )
        self.assertEqual(draft.target_files, ("src/a.py", "src/b.py"))
        self.assertEqual(draft.allowed_paths, ("src/a.py", "src/b.py", "tests"))

    def test_rejects_paths_outside_the_repo(self) -> None:
        for bad in ("/etc/passwd", "../outside.py", "src/../../x.py", ".", "  "):
            with self.subTest(path=bad), self.assertRaises(IssueContractError):
                export_github_issue_contracts([finding(target_files=[bad])])
        with self.assertRaises(IssueContractError):
            export_github_issue_contracts([finding(allowed_paths=["../x"])])

    def test_requires_target_files(self) -> None:
        for value in (None, [], ()):
            with self.subTest(value=value), self.assertRaises(IssueContractError):
                export_github_issue_contracts([finding(target_files=value)])

    def test_rejects_non_string_paths(self) -> None:
        with self.assertRaises(IssueContractError):
            export_github_issue_contracts([finding(target_files=[1])])
        with self.assertRaises(IssueContractError):
            export_github_issue_contracts([finding(target_files={"src/a.py": True})])


class TestOrdering(unittest.TestCase):
    FINDINGS = [
        {"id": "c", "title": "C", "priority": "low", "target_files": "c.py"},
        {"id": "b", "title": "B", "priority": "high", "rank": 2, "target_files": "b.py"},
        {"id": "a", "title": "A", "priority": "high", "rank": 2, "target_files": "a.py"},
        {"id": "d", "title": "D", "priority": "high", "rank": 1, "target_files": "d.py"},
        {"id": "e", "title": "E", "priority": "critical", "target_files": "e.py"},
    ]

    def test_sorted_by_priority_rank_and_id(self) -> None:
        drafts = export_github_issue_contracts(self.FINDINGS)
        self.assertEqual([d.finding_id for d in drafts], ["e", "d", "a", "b", "c"])

    def test_output_independent_of_input_order(self) -> None:
        forward = export_github_issue_contracts(self.FINDINGS)
        backward = export_github_issue_contracts(list(reversed(self.FINDINGS)))
        self.assertEqual(forward, backward)
        self.assertEqual([d.to_json() for d in forward], [d.to_json() for d in backward])

    def test_empty_input(self) -> None:
        self.assertEqual(export_github_issue_contracts([]), [])


class TestNoModelOrProviderNames(unittest.TestCase):
    def test_model_and_provider_keys_are_ignored(self) -> None:
        (draft,) = export_github_issue_contracts(
            [finding(model="some-model-x", provider="acme-cloud", vendor="acme", llm="x")]
        )
        text = draft.to_json() + draft.body
        for value in ("some-model-x", "acme-cloud", '"model"', '"provider"', '"vendor"'):
            self.assertNotIn(value, text)

    def test_vendor_names_are_scrubbed_from_prose(self) -> None:
        (draft,) = export_github_issue_contracts(
            [
                finding(
                    title="Ask OpenAI to fix it",
                    category="claude",
                    description="Suggested by GPT-4 via Bedrock.",
                    acceptance_criteria=["Gemini says ok"],
                )
            ]
        )
        self.assertEqual(draft.title, "Ask [redacted] to fix it")
        self.assertEqual(draft.category, "[redacted]")
        self.assertEqual(draft.acceptance_criteria, ("[redacted] says ok",))
        lowered = draft.to_json().lower()
        for name in ("openai", "claude", "gpt", "bedrock", "gemini"):
            self.assertNotIn(name, lowered)


class TestValidation(unittest.TestCase):
    def test_rejects_non_sequence_input(self) -> None:
        for value in ("findings", None, {"title": "x"}):
            with self.subTest(value=value), self.assertRaises(IssueContractError):
                export_github_issue_contracts(value)  # type: ignore[arg-type]

    def test_rejects_non_mapping_finding(self) -> None:
        with self.assertRaisesRegex(IssueContractError, "#0"):
            export_github_issue_contracts(["nope"])  # type: ignore[list-item]

    def test_requires_title(self) -> None:
        for title in (None, "", "   ", 5):
            with self.subTest(title=title), self.assertRaises(IssueContractError):
                export_github_issue_contracts([finding(title=title)])

    def test_rejects_unknown_priority(self) -> None:
        with self.assertRaisesRegex(IssueContractError, "unknown priority"):
            export_github_issue_contracts([finding(priority="urgent")])

    def test_rejects_non_integer_rank(self) -> None:
        for rank in ("1", 1.5, True):
            with self.subTest(rank=rank), self.assertRaises(IssueContractError):
                export_github_issue_contracts([finding(rank=rank)])

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(IssueContractError, "duplicate"):
            export_github_issue_contracts([FINDING, finding(title="Other")])

    def test_rejects_multiline_verify_command(self) -> None:
        with self.assertRaises(IssueContractError):
            export_github_issue_contracts([finding(verify_command="pytest\nrm -rf /")])

    def test_criteria_are_normalized_and_deduplicated(self) -> None:
        (draft,) = export_github_issue_contracts(
            [finding(acceptance_criteria=["  a\n  b ", "a b", "", None, "c"])]
        )
        self.assertEqual(draft.acceptance_criteria, ("a b", "c"))

    def test_single_string_criterion(self) -> None:
        (draft,) = export_github_issue_contracts([finding(acceptance_criteria="works")])
        self.assertEqual(draft.acceptance_criteria, ("works",))

    def test_rejects_non_sequence_criteria(self) -> None:
        with self.assertRaises(IssueContractError):
            export_github_issue_contracts([finding(acceptance_criteria=3)])


if __name__ == "__main__":
    unittest.main()
