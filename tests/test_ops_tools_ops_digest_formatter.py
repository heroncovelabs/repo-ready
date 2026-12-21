import unittest
from typing import Any

from repo_ready.ops_tools_ops_digest_formatter import SIGNATURE, format_digest


def make_snapshot(**overrides: Any) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "period": "2026-W51",
        "jobs": {"accepted": 3, "rejected": 1, "pending": 2, "graded": 4},
        "repos": [
            {"name": "web-app", "visibility": "public", "status": "green"},
            {
                "name": "billing-service",
                "visibility": "private",
                "status": "amber",
                "note": "flaky integration suite",
            },
        ],
        "incidents": ["CI runner outage for 20 minutes"],
        "next_steps": ["Pin runner image"],
    }
    snapshot.update(overrides)
    return snapshot


class TestFormatDigest(unittest.TestCase):
    def test_full_snapshot_renders_expected_markdown(self) -> None:
        expected = "\n".join(
            [
                "# Ops check-in: 2026-W51",
                "",
                "**Overall status:** amber",
                "",
                "## Jobs",
                "",
                "- Accepted: 3",
                "- Rejected: 1",
                "- Pending: 2",
                "- Graded: 4",
                "- Acceptance rate: 75%",
                "",
                "## Repos",
                "",
                "- [amber] billing-service (private repo): flaky integration suite",
                "- [green] web-app (public repo)",
                "",
                "## Incidents",
                "",
                "- CI runner outage for 20 minutes",
                "",
                "## Next steps",
                "",
                "- Pin runner image",
                "",
                "— The Ormas team",
                "",
            ]
        )
        self.assertEqual(format_digest(make_snapshot()), expected)

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(format_digest(make_snapshot()), format_digest(make_snapshot()))

    def test_input_is_not_mutated(self) -> None:
        snapshot = make_snapshot()
        names_before = [repo["name"] for repo in snapshot["repos"]]
        format_digest(snapshot)
        self.assertEqual([repo["name"] for repo in snapshot["repos"]], names_before)

    def test_minimal_snapshot_uses_placeholders(self) -> None:
        brief = format_digest({"period": "2026-12"})
        self.assertIn("**Overall status:** green", brief)
        self.assertIn("- Accepted: 0", brief)
        self.assertIn("- Acceptance rate: n/a", brief)
        self.assertIn("- No repos reported.", brief)
        self.assertEqual(brief.count("- None."), 2)
        self.assertTrue(brief.endswith(f"— {SIGNATURE}\n"))

    def test_none_sections_are_treated_as_empty(self) -> None:
        brief = format_digest(make_snapshot(jobs=None, repos=None, incidents=None))
        self.assertIn("- No repos reported.", brief)
        self.assertIn("- Pending: 0", brief)

    def test_repos_sorted_by_severity_then_name(self) -> None:
        repos = [
            {"name": "b", "visibility": "public", "status": "green"},
            {"name": "c", "visibility": "private", "status": "red"},
            {"name": "a", "visibility": "public", "status": "green"},
            {"name": "d", "visibility": "public", "status": "amber"},
        ]
        brief = format_digest(make_snapshot(repos=repos))
        repo_lines = [line for line in brief.splitlines() if line.startswith("- [")]
        self.assertEqual(
            repo_lines,
            [
                "- [red] c (private repo)",
                "- [amber] d (public repo)",
                "- [green] a (public repo)",
                "- [green] b (public repo)",
            ],
        )
        self.assertIn("**Overall status:** red", brief)

    def test_acceptance_rate_rounds(self) -> None:
        jobs = {"accepted": 2, "rejected": 1}
        self.assertIn("- Acceptance rate: 67%", format_digest(make_snapshot(jobs=jobs)))

    def test_free_text_is_collapsed_to_one_line(self) -> None:
        snapshot = make_snapshot(incidents=["  disk\nfull   on\trunner  "])
        self.assertIn("- disk full on runner\n", format_digest(snapshot))

    def test_uses_approved_terminology_only(self) -> None:
        brief = format_digest(make_snapshot()).lower()
        self.assertIn("public repo", brief)
        self.assertIn("private repo", brief)
        self.assertIn("graded", brief)
        for banned in ("reserve", "margin"):
            self.assertNotIn(banned, brief)


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, snapshot: Any, message: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            format_digest(snapshot)
        self.assertIn(message, str(ctx.exception))

    def test_snapshot_must_be_mapping(self) -> None:
        self.assert_invalid(["2026-W51"], "snapshot must be a mapping")

    def test_unknown_top_level_key_rejected(self) -> None:
        self.assert_invalid(make_snapshot(reserve=10, margin=5), "unknown keys: margin, reserve")

    def test_period_required(self) -> None:
        snapshot = make_snapshot()
        del snapshot["period"]
        self.assert_invalid(snapshot, "period must be a string")

    def test_blank_period_rejected(self) -> None:
        self.assert_invalid(make_snapshot(period="  \n"), "period must not be empty")

    def test_jobs_must_be_mapping(self) -> None:
        self.assert_invalid(make_snapshot(jobs=[1, 2]), "jobs must be a mapping")

    def test_unknown_job_counter_rejected(self) -> None:
        self.assert_invalid(make_snapshot(jobs={"shipped": 1}), "jobs has unknown keys: shipped")

    def test_negative_job_count_rejected(self) -> None:
        self.assert_invalid(make_snapshot(jobs={"accepted": -1}), "jobs.accepted")

    def test_bool_and_float_job_counts_rejected(self) -> None:
        self.assert_invalid(make_snapshot(jobs={"pending": True}), "jobs.pending")
        self.assert_invalid(make_snapshot(jobs={"graded": 1.5}), "jobs.graded")

    def test_repos_must_be_list(self) -> None:
        self.assert_invalid(make_snapshot(repos="web-app"), "repos must be a list")
        self.assert_invalid(make_snapshot(repos={"name": "x"}), "repos must be a list")

    def test_repo_entry_must_be_mapping(self) -> None:
        self.assert_invalid(make_snapshot(repos=["web-app"]), "repos[0] must be a mapping")

    def test_repo_unknown_key_rejected(self) -> None:
        repo = {"name": "x", "visibility": "public", "status": "green", "owner": "ops"}
        self.assert_invalid(make_snapshot(repos=[repo]), "repos[0] has unknown keys: owner")

    def test_repo_invalid_visibility(self) -> None:
        repo = {"name": "x", "visibility": "internal", "status": "green"}
        self.assert_invalid(make_snapshot(repos=[repo]), "repos[0].visibility")

    def test_repo_invalid_status(self) -> None:
        repo = {"name": "x", "visibility": "public", "status": "blue"}
        self.assert_invalid(make_snapshot(repos=[repo]), "repos[0].status")

    def test_repo_missing_or_blank_name(self) -> None:
        repo = {"visibility": "public", "status": "green"}
        self.assert_invalid(make_snapshot(repos=[repo]), "repos[0].name must be a string")
        repo = {"name": " ", "visibility": "public", "status": "green"}
        self.assert_invalid(make_snapshot(repos=[repo]), "repos[0].name must not be empty")

    def test_repo_non_string_note(self) -> None:
        repo = {"name": "x", "visibility": "public", "status": "green", "note": 3}
        self.assert_invalid(make_snapshot(repos=[repo]), "repos[0].note must be a string")

    def test_invalid_list_items(self) -> None:
        self.assert_invalid(make_snapshot(incidents="outage"), "incidents must be a list")
        self.assert_invalid(make_snapshot(next_steps=[None]), "next_steps[0] must be a string")
        self.assert_invalid(make_snapshot(incidents=["ok", ""]), "incidents[1] must not be empty")


if __name__ == "__main__":
    unittest.main()
