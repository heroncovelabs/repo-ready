import copy
import dataclasses
import unittest
from typing import Any

from repo_ready.bot_bridge_task_wave_manifest import (
    DUPLICATE_TARGET_PATH,
    MISSING_VERIFICATION,
    PRIVATE_REPO,
    PUBLIC_REPO,
    SPEND_CAP_EXCEEDED,
    WaveManifest,
    WaveManifestError,
    normalize_target_path,
    parse_wave_manifest,
    render_report,
    validate_wave_manifest,
)


def _task(task_id: str, **overrides: Any) -> dict[str, Any]:
    task: dict[str, Any] = {
        "task_id": task_id,
        "repo_visibility": PUBLIC_REPO,
        "graded": True,
        "target_paths": [f"src/pkg/{task_id}.py"],
        "verify_commands": [f"pytest -q tests/test_{task_id}.py"],
        "budget_cents": 1000,
    }
    task.update(overrides)
    return task


def _manifest(*tasks: dict[str, Any], cap: Any = 5000) -> dict[str, Any]:
    return {"wave_id": "wave-1", "spend_cap_cents": cap, "tasks": list(tasks)}


class TestNormalizeTargetPath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(normalize_target_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_target_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_target_path("  docs/./x  "), "docs/x")

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "  ", ".", "./", "/etc", "\\abs", "C:\\x", "../x", "a/../../x"):
            with self.subTest(bad=bad), self.assertRaises(WaveManifestError):
                normalize_target_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(WaveManifestError):
            normalize_target_path(None)


class TestParseWaveManifest(unittest.TestCase):
    def test_parses_and_sorts_tasks(self) -> None:
        wave = parse_wave_manifest(
            _manifest(
                _task("b", target_paths=["src\\b.py", "./src/b.py", "docs/b.md"]),
                _task("a", repo_visibility=PRIVATE_REPO, graded=False),
            )
        )
        self.assertEqual(wave.wave_id, "wave-1")
        self.assertEqual([task.task_id for task in wave.tasks], ["a", "b"])
        self.assertEqual(wave.tasks[1].target_paths, ("docs/b.md", "src/b.py"))
        self.assertEqual(wave.tasks[0].repo_visibility, PRIVATE_REPO)
        self.assertFalse(wave.tasks[0].graded)
        self.assertEqual(wave.total_budget_cents, 2000)

    def test_graded_defaults_to_false_and_commands_are_trimmed(self) -> None:
        raw = _task("a", verify_commands=["  pytest -q  ", "   "])
        del raw["graded"]
        task = parse_wave_manifest(_manifest(raw)).tasks[0]
        self.assertFalse(task.graded)
        self.assertEqual(task.verify_commands, ("pytest -q",))

    def test_result_is_frozen(self) -> None:
        wave = parse_wave_manifest(_manifest(_task("a")))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            wave.wave_id = "other"  # type: ignore[misc]

    def test_does_not_mutate_input(self) -> None:
        raw = _manifest(_task("b"), _task("a", target_paths=["./x"]))
        snapshot = copy.deepcopy(raw)
        parse_wave_manifest(raw)
        self.assertEqual(raw, snapshot)

    def test_rejects_malformed_manifests(self) -> None:
        cases: dict[str, Any] = {
            "not a mapping": ["wave"],
            "missing wave_id": {"spend_cap_cents": 1, "tasks": [_task("a")]},
            "blank wave_id": {"wave_id": " ", "spend_cap_cents": 1, "tasks": [_task("a")]},
            "missing cap": {"wave_id": "w", "tasks": [_task("a")]},
            "float cap": _manifest(_task("a"), cap=10.5),
            "bool cap": _manifest(_task("a"), cap=True),
            "negative cap": _manifest(_task("a"), cap=-1),
            "string cap": _manifest(_task("a"), cap="100"),
            "tasks not a list": {"wave_id": "w", "spend_cap_cents": 1, "tasks": "a"},
            "missing tasks": {"wave_id": "w", "spend_cap_cents": 1},
            "empty tasks": _manifest(),
            "task not a mapping": _manifest("a"),
            "duplicate task id": _manifest(_task("a"), _task("a")),
        }
        for name, raw in cases.items():
            with self.subTest(name), self.assertRaises(WaveManifestError):
                parse_wave_manifest(raw)

    def test_rejects_malformed_tasks(self) -> None:
        cases: dict[str, dict[str, Any]] = {
            "missing task_id": {"task_id": None},
            "numeric task_id": {"task_id": 7},
            "unknown visibility": {"repo_visibility": "internal"},
            "missing visibility": {"repo_visibility": None},
            "non-bool graded": {"graded": "yes"},
            "paths as string": {"target_paths": "src/a.py"},
            "empty paths": {"target_paths": []},
            "escaping path": {"target_paths": ["../a.py"]},
            "absolute path": {"target_paths": ["/a.py"]},
            "non-string path": {"target_paths": [3]},
            "commands as string": {"verify_commands": "pytest"},
            "non-string command": {"verify_commands": [None]},
            "missing budget": {"budget_cents": None},
            "negative budget": {"budget_cents": -5},
            "bool budget": {"budget_cents": False},
        }
        for name, overrides in cases.items():
            with self.subTest(name), self.assertRaises(WaveManifestError):
                parse_wave_manifest(_manifest({**_task("a"), **overrides}))

    def test_error_names_the_task(self) -> None:
        with self.assertRaisesRegex(WaveManifestError, "task 'a'"):
            parse_wave_manifest(_manifest(_task("a", target_paths=["../x"])))


class TestValidateWaveManifest(unittest.TestCase):
    def test_clean_manifest_passes(self) -> None:
        report = validate_wave_manifest(_manifest(_task("a"), _task("b")))
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.task_count, 2)
        self.assertEqual(report.total_budget_cents, 2000)
        self.assertEqual(report.spend_cap_cents, 5000)

    def test_reports_duplicate_target_paths_across_tasks(self) -> None:
        report = validate_wave_manifest(
            _manifest(
                _task("c", target_paths=["src/shared.py"]),
                _task("a", target_paths=["./src/shared.py", "src/a.py"]),
                _task("b", target_paths=["src\\shared.py"]),
            )
        )
        self.assertFalse(report.ok)
        (issue,) = report.issues
        self.assertEqual(issue.code, DUPLICATE_TARGET_PATH)
        self.assertEqual(issue.subject, "src/shared.py")
        self.assertEqual(issue.task_ids, ("a", "b", "c"))
        self.assertIn("a, b, c", issue.message)

    def test_repeated_path_within_one_task_is_not_a_duplicate(self) -> None:
        report = validate_wave_manifest(
            _manifest(_task("a", target_paths=["src/a.py", "./src/a.py"]))
        )
        self.assertTrue(report.ok)

    def test_reports_missing_verification_commands(self) -> None:
        missing = _task("b")
        del missing["verify_commands"]
        report = validate_wave_manifest(
            _manifest(
                _task("c", verify_commands=["  ", ""]),
                missing,
                _task("a", verify_commands=[]),
                _task("d"),
            )
        )
        self.assertEqual(
            [(issue.code, issue.subject) for issue in report.issues],
            [(MISSING_VERIFICATION, task_id) for task_id in ("a", "b", "c")],
        )

    def test_total_equal_to_cap_is_allowed(self) -> None:
        report = validate_wave_manifest(_manifest(_task("a"), _task("b"), cap=2000))
        self.assertTrue(report.ok)

    def test_zero_cap_with_zero_budgets_is_allowed(self) -> None:
        report = validate_wave_manifest(
            _manifest(_task("a", budget_cents=0), cap=0)
        )
        self.assertTrue(report.ok)

    def test_reports_spend_cap_exceeded(self) -> None:
        report = validate_wave_manifest(
            _manifest(_task("b", budget_cents=1250), _task("a", budget_cents=800), cap=2000)
        )
        (issue,) = report.issues
        self.assertEqual(issue.code, SPEND_CAP_EXCEEDED)
        self.assertEqual(issue.subject, "wave-1")
        self.assertEqual(issue.task_ids, ("a", "b"))
        self.assertEqual(
            issue.message, "total budget $20.50 exceeds spend cap $20.00 by $0.50"
        )
        self.assertEqual(report.total_budget_cents, 2050)

    def test_reports_all_issue_kinds_in_sorted_order(self) -> None:
        report = validate_wave_manifest(
            _manifest(
                _task("a", target_paths=["x.py"], verify_commands=[]),
                _task("b", target_paths=["x.py"], budget_cents=9000),
            )
        )
        self.assertEqual(
            [issue.code for issue in report.issues],
            [DUPLICATE_TARGET_PATH, MISSING_VERIFICATION, SPEND_CAP_EXCEEDED],
        )

    def test_result_is_independent_of_task_order(self) -> None:
        tasks = [
            _task("a", target_paths=["x.py", "y.py"], verify_commands=[]),
            _task("b", target_paths=["y.py"], budget_cents=4000),
            _task("c", target_paths=["x.py"]),
        ]
        forward = validate_wave_manifest(_manifest(*tasks))
        backward = validate_wave_manifest(_manifest(*reversed(tasks)))
        self.assertEqual(forward, backward)
        self.assertEqual(render_report(forward), render_report(backward))

    def test_accepts_parsed_manifest(self) -> None:
        wave = parse_wave_manifest(_manifest(_task("a")))
        self.assertIsInstance(wave, WaveManifest)
        self.assertEqual(
            validate_wave_manifest(wave), validate_wave_manifest(_manifest(_task("a")))
        )

    def test_structural_errors_propagate(self) -> None:
        with self.assertRaises(WaveManifestError):
            validate_wave_manifest(None)


class TestRenderReport(unittest.TestCase):
    def test_renders_passing_report(self) -> None:
        text = render_report(validate_wave_manifest(_manifest(_task("a"))))
        self.assertEqual(
            text,
            "## Graded wave manifest check: wave-1\n"
            "\n"
            "- Status: **PASS**\n"
            "- Tasks: 1\n"
            "- Total budget: $10.00 of $50.00 cap\n"
            "\n"
            "No issues found.\n"
            "\n"
            "-- The Ormas team\n",
        )

    def test_renders_failing_report(self) -> None:
        text = render_report(
            validate_wave_manifest(
                _manifest(_task("a", verify_commands=[]), cap=999)
            )
        )
        self.assertIn("- Status: **FAIL**", text)
        self.assertIn("### Issues", text)
        self.assertIn("- `missing_verification`: task a has no verification command", text)
        self.assertIn(
            "- `spend_cap_exceeded`: total budget $10.00 exceeds spend cap $9.99 by $0.01",
            text,
        )
        self.assertTrue(text.endswith("-- The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
