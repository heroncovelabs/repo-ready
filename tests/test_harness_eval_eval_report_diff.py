import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.harness_eval_eval_report_diff import (
    EvalRunDiff,
    diff_run_summaries,
    diff_run_summary_files,
    format_eval_diff_md,
    parse_run_summary,
)


def _summary(outcomes: dict[str, bool]) -> dict:
    return {
        "run": "public repo nightly",
        "tasks": [{"task_id": task_id, "passed": passed} for task_id, passed in outcomes.items()],
    }


BEFORE = _summary({"t-a": True, "t-b": False, "t-c": True, "t-d": False, "t-gone": True})
AFTER = _summary({"t-a": True, "t-b": True, "t-c": False, "t-d": False, "t-new": False})


class TestParseRunSummary(unittest.TestCase):
    def test_list_with_passed_flags(self) -> None:
        self.assertEqual(
            parse_run_summary(_summary({"x": True, "y": False})), {"x": True, "y": False}
        )

    def test_list_with_status_strings(self) -> None:
        summary = {
            "tasks": [
                {"task_id": "a", "status": "PASSED"},
                {"task_id": "b", "status": " error "},
                {"task_id": "c", "status": "timeout"},
                {"task_id": "d", "status": "ok"},
            ]
        }
        self.assertEqual(
            parse_run_summary(summary), {"a": True, "b": False, "c": False, "d": True}
        )

    def test_mapping_form_from_json_text(self) -> None:
        text = json.dumps({"tasks": {"a": True, " b ": "fail", "c": "success"}})
        self.assertEqual(parse_run_summary(text), {"a": True, "b": False, "c": True})

    def test_empty_tasks_is_valid(self) -> None:
        self.assertEqual(parse_run_summary({"tasks": []}), {})
        self.assertEqual(parse_run_summary('{"tasks": {}}'), {})

    def test_invalid_json_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid run summary JSON"):
            parse_run_summary("{not json")

    def test_top_level_must_be_object(self) -> None:
        for bad in ("[]", '"tasks"', "3"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "JSON object"):
                parse_run_summary(bad)

    def test_missing_or_wrong_tasks_field(self) -> None:
        for bad in ({}, {"tasks": None}, {"tasks": "a"}, {"tasks": 1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '"tasks"'):
                parse_run_summary(bad)

    def test_entry_must_be_object(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be an object"):
            parse_run_summary({"tasks": ["a"]})

    def test_invalid_task_ids(self) -> None:
        for bad in (None, "", "   ", 7):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid task id"):
                parse_run_summary({"tasks": [{"task_id": bad, "passed": True}]})

    def test_missing_outcome_field(self) -> None:
        with self.assertRaisesRegex(ValueError, '"passed" or "status"'):
            parse_run_summary({"tasks": [{"task_id": "a"}]})

    def test_non_bool_passed_is_rejected(self) -> None:
        for bad in (1, 0, "true", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid outcome"):
                parse_run_summary({"tasks": [{"task_id": "a", "passed": bad}]})

    def test_unknown_status_is_rejected(self) -> None:
        for bad in ("skipped", "", 1, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid outcome"):
                parse_run_summary({"tasks": {"a": bad}})

    def test_duplicate_task_ids(self) -> None:
        summary = {
            "tasks": [{"task_id": "a", "passed": True}, {"task_id": " a", "status": "fail"}]
        }
        with self.assertRaisesRegex(ValueError, "duplicate task id: 'a'"):
            parse_run_summary(summary)


class TestDiffRunSummaries(unittest.TestCase):
    def test_classifies_every_task(self) -> None:
        diff = diff_run_summaries(BEFORE, AFTER)
        self.assertEqual(
            diff,
            EvalRunDiff(
                newly_passing=("t-b",),
                newly_regressing=("t-c",),
                still_passing=("t-a",),
                still_failing=("t-d",),
                added=(("t-new", False),),
                removed=(("t-gone", True),),
                before_passed=3,
                before_total=5,
                after_passed=2,
                after_total=5,
            ),
        )
        self.assertFalse(diff.ok)

    def test_outputs_are_sorted_regardless_of_input_order(self) -> None:
        before = _summary({"z": False, "m": False, "a": False})
        after = _summary({"a": True, "z": True, "m": True})
        self.assertEqual(diff_run_summaries(before, after).newly_passing, ("a", "m", "z"))

    def test_identical_runs_are_ok(self) -> None:
        diff = diff_run_summaries(BEFORE, BEFORE)
        self.assertTrue(diff.ok)
        self.assertEqual(diff.newly_passing, ())
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_mixed_input_shapes(self) -> None:
        before = json.dumps({"tasks": {"a": "pass", "b": "fail"}})
        after = {"tasks": [{"task_id": "a", "status": "error"}, {"task_id": "b", "passed": True}]}
        diff = diff_run_summaries(before, after)
        self.assertEqual(diff.newly_regressing, ("a",))
        self.assertEqual(diff.newly_passing, ("b",))

    def test_empty_runs(self) -> None:
        diff = diff_run_summaries({"tasks": []}, {"tasks": {}})
        self.assertTrue(diff.ok)
        self.assertEqual((diff.before_total, diff.after_total), (0, 0))

    def test_invalid_side_raises(self) -> None:
        with self.assertRaises(ValueError):
            diff_run_summaries(BEFORE, "{}")

    def test_deterministic(self) -> None:
        self.assertEqual(diff_run_summaries(BEFORE, AFTER), diff_run_summaries(BEFORE, AFTER))


class TestDiffRunSummaryFiles(unittest.TestCase):
    def test_reads_json_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            before_path = Path(tmp) / "before.json"
            after_path = Path(tmp) / "after.json"
            before_path.write_text(json.dumps(BEFORE), encoding="utf-8")
            after_path.write_text(json.dumps(AFTER), encoding="utf-8")
            from_files = diff_run_summary_files(before_path, str(after_path))
        self.assertEqual(from_files, diff_run_summaries(BEFORE, AFTER))

    def test_invalid_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("private repo run, not JSON", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid run summary JSON"):
                diff_run_summary_files(path, path)


class TestFormatEvalDiffMd(unittest.TestCase):
    def test_full_report(self) -> None:
        report = format_eval_diff_md(diff_run_summaries(BEFORE, AFTER))
        self.assertEqual(
            report,
            "## Graded eval run diff\n"
            "\n"
            "- Before: 3/5 (60.0%) passing\n"
            "- After: 2/5 (40.0%) passing\n"
            "- Verdict: 1 regression(s)\n"
            "\n"
            "### Newly regressing (1)\n"
            "\n"
            "- `t-c`\n"
            "\n"
            "### Newly passing (1)\n"
            "\n"
            "- `t-b`\n"
            "\n"
            "### Added (1)\n"
            "\n"
            "- `t-new` (fail)\n"
            "\n"
            "### Removed (1)\n"
            "\n"
            "- `t-gone` (pass)\n"
            "\n"
            "— The Ormas team\n",
        )

    def test_clean_report_omits_added_and_removed(self) -> None:
        report = format_eval_diff_md(diff_run_summaries({"tasks": []}, {"tasks": []}))
        self.assertIn("- Before: 0/0 passing", report)
        self.assertIn("- Verdict: no regressions", report)
        self.assertIn("### Newly regressing (0)\n\n_None._", report)
        self.assertNotIn("### Added", report)
        self.assertNotIn("### Removed", report)
        self.assertTrue(report.endswith("— The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
