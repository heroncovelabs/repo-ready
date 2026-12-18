import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from repo_ready.fix_planner import CATALOG, build_remediation_plan


def check(name: object, status: object, category: object = "docs", **extra: object) -> dict:
    return {"name": name, "category": category, "status": status, **extra}


REPORT = {
    "checks": [
        check("has-readme", "fail"),
        check("has-lockfile", "warn", "deps"),
        check("has-ci", "fail", "ci"),
        check("has-precommit", "warn", "hygiene"),
        check("unit-tests", "pass", "tests"),
        check("custom-lint", "FAIL", "lint", message="ruff reported 3 errors"),
    ]
}


class TestBuildRemediationPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = build_remediation_plan(REPORT)
        self.by_check = {card["check"]: card for card in self.plan["cards"]}

    def test_only_failed_and_warned_checks_become_cards(self) -> None:
        self.assertNotIn("unit-tests", self.by_check)
        self.assertEqual(self.plan["total"], 5)
        self.assertEqual(self.plan["counts"], {"fail": 3, "warn": 2})
        self.assertEqual(self.plan["skipped"], 0)

    def test_cards_sorted_by_impact_then_effort(self) -> None:
        order = [card["check"] for card in self.plan["cards"]]
        self.assertEqual(
            order,
            ["has-lockfile", "has-ci", "custom-lint", "has-readme", "has-precommit"],
        )
        self.assertEqual([card["rank"] for card in self.plan["cards"]], [1, 2, 3, 4, 5])

    def test_failures_precede_warnings_on_equal_impact_and_effort(self) -> None:
        plan = build_remediation_plan(
            [
                check("b", "warn", impact="low", effort="low"),
                check("a", "fail", impact="low", effort="low"),
            ]
        )
        self.assertEqual([card["check"] for card in plan["cards"]], ["a", "b"])

    def test_category_then_name_break_remaining_ties(self) -> None:
        plan = build_remediation_plan(
            [check("z", "fail", "b"), check("y", "fail", "a"), check("x", "fail", "b")]
        )
        self.assertEqual([card["check"] for card in plan["cards"]], ["y", "x", "z"])

    def test_output_is_independent_of_input_order(self) -> None:
        shuffled = list(REPORT["checks"])
        random.Random(7).shuffle(shuffled)
        self.assertEqual(build_remediation_plan(shuffled), self.plan)

    def test_catalog_commands_are_used(self) -> None:
        card = self.by_check["has-lockfile"]
        self.assertEqual(card["commands"], CATALOG["has-lockfile"]["commands"])
        self.assertEqual(card["shell"], "python -m pip freeze > requirements.lock")
        self.assertEqual(card["title"], CATALOG["has-lockfile"]["title"])
        self.assertFalse(card["manual"])

    def test_unknown_check_defaults(self) -> None:
        card = self.by_check["custom-lint"]
        self.assertEqual(card["status"], "fail")
        self.assertEqual(card["impact"], "high")
        self.assertEqual(card["effort"], "medium")
        self.assertEqual(card["title"], "Resolve custom-lint")
        self.assertEqual(card["message"], "ruff reported 3 errors")
        self.assertEqual(card["commands"], [])
        self.assertIsNone(card["config"])
        self.assertEqual(card["shell"], "")
        self.assertTrue(card["manual"])

    def test_warning_defaults_to_medium_impact(self) -> None:
        card = build_remediation_plan([check("odd", "warn")])["cards"][0]
        self.assertEqual(card["impact"], "medium")
        self.assertEqual(card["category"], "docs")

    def test_explicit_hints_override_catalog(self) -> None:
        card = build_remediation_plan(
            [
                check(
                    "has-readme",
                    "fail",
                    impact="LOW",
                    effort="high",
                    title="Write docs",
                    commands="touch README.md",
                    config={"path": "docs/index.md", "content": "# Docs\n"},
                )
            ]
        )["cards"][0]
        self.assertEqual((card["impact"], card["effort"]), ("low", "high"))
        self.assertEqual(card["title"], "Write docs")
        self.assertEqual(card["commands"], ["touch README.md"])
        self.assertEqual(card["config"], {"path": "docs/index.md", "content": "# Docs\n"})

    def test_invalid_hints_fall_back(self) -> None:
        card = build_remediation_plan(
            [
                check(
                    "has-lockfile",
                    "fail",
                    impact="urgent",
                    effort=3,
                    commands=["", 5],
                    config={"path": "", "content": "x"},
                )
            ]
        )["cards"][0]
        self.assertEqual((card["impact"], card["effort"]), ("high", "low"))
        self.assertEqual(card["commands"], CATALOG["has-lockfile"]["commands"])
        self.assertIsNone(card["config"])

    def test_catalog_lookup_is_case_insensitive(self) -> None:
        card = build_remediation_plan([check("  Has-Readme ", "fail")])["cards"][0]
        self.assertEqual(card["check"], "Has-Readme")
        self.assertEqual(card["config"]["path"], "README.md")

    def test_cards_do_not_share_catalog_state(self) -> None:
        card = build_remediation_plan([check("has-precommit", "fail")])["cards"][0]
        card["commands"].append("echo mutated")
        card["config"]["path"] = "elsewhere"
        again = build_remediation_plan([check("has-precommit", "fail")])["cards"][0]
        self.assertEqual(again["commands"], CATALOG["has-precommit"]["commands"])
        self.assertEqual(again["config"]["path"], ".pre-commit-config.yaml")

    def test_shell_combines_commands_and_config_heredoc(self) -> None:
        card = self.by_check["has-precommit"]
        content = CATALOG["has-precommit"]["config"]["content"]
        self.assertEqual(
            card["shell"],
            "python -m pip install pre-commit\n"
            "pre-commit install\n"
            f"cat > .pre-commit-config.yaml <<'REPO_READY_EOF'\n{content}REPO_READY_EOF",
        )

    def test_shell_creates_parent_directory_and_quotes_paths(self) -> None:
        card = build_remediation_plan(
            [check("x", "fail", config={"path": "my docs/it's.md", "content": "hi"})]
        )["cards"][0]
        self.assertEqual(
            card["shell"],
            "mkdir -p 'my docs'\n"
            "cat > 'my docs/it'\"'\"'s.md' <<'REPO_READY_EOF'\nhi\nREPO_READY_EOF",
        )

    def test_heredoc_delimiter_avoids_content_collision(self) -> None:
        card = build_remediation_plan(
            [check("x", "fail", config={"path": "a.txt", "content": "REPO_READY_EOF\n"})]
        )["cards"][0]
        self.assertTrue(card["shell"].endswith("\nREPO_READY_EOF\nREPO_READY_EOF_"))

    def test_shell_block_writes_config_when_run(self) -> None:
        content = "line 1\n$HOME `not run`\nREPO_READY_EOF\n"
        card = build_remediation_plan(
            [check("x", "fail", config={"path": "nested/dir/file.txt", "content": content})]
        )["cards"][0]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["sh", "-c", card["shell"]], cwd=tmp, check=True)
            self.assertEqual((Path(tmp) / "nested/dir/file.txt").read_text(), content)

    def test_malformed_checks_are_skipped_and_counted(self) -> None:
        plan = build_remediation_plan(
            [
                "not a mapping",
                check("", "fail"),
                check(None, "fail"),
                check("x", "broken"),
                check("y", None),
                check("z", "fail", category=7),
            ]
        )
        self.assertEqual(plan["skipped"], 5)
        self.assertEqual([card["check"] for card in plan["cards"]], ["z"])
        self.assertEqual(plan["cards"][0]["category"], "general")

    def test_empty_inputs(self) -> None:
        expected = {"cards": [], "counts": {"fail": 0, "warn": 0}, "total": 0, "skipped": 0}
        self.assertEqual(build_remediation_plan([]), expected)
        self.assertEqual(build_remediation_plan({"checks": []}), expected)
        self.assertEqual(build_remediation_plan([check("ok", "pass")]), expected)

    def test_rejects_invalid_report(self) -> None:
        for report in (None, "checks", b"x", 3, {"checks": "nope"}, {}):
            with self.subTest(report=report):
                with self.assertRaises(TypeError):
                    build_remediation_plan(report)


if __name__ == "__main__":
    unittest.main()
