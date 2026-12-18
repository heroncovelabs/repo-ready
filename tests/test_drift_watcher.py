import json
import unittest

from repo_ready.drift_watcher import (
    DriftFinding,
    SeverityChange,
    compare_snapshots,
)
from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, Report


def finding(fid: str, severity: str = WARN, message: str = "msg", evidence=("a.txt",)) -> dict:
    return {"id": fid, "severity": severity, "message": message, "evidence": list(evidence)}


def snapshot(*findings: dict, **extra) -> dict:
    return {"findings": list(findings), **extra}


class TestHappyPaths(unittest.TestCase):
    def test_identical_snapshots_do_not_regress(self) -> None:
        snap = snapshot(finding("lock-missing"), finding("no-ci", FAIL), score=80)
        report = compare_snapshots(snap, snap)
        self.assertFalse(report.regressed)
        self.assertEqual(report.exit_code, 0)
        self.assertEqual(report.new_findings, ())
        self.assertEqual(report.resolved, ())

    def test_empty_snapshots(self) -> None:
        report = compare_snapshots({}, {})
        self.assertFalse(report.regressed)
        self.assertEqual(report.status_before, PASS)
        self.assertEqual(report.status_after, PASS)
        self.assertIsNone(report.score_before)

    def test_new_finding_is_regression(self) -> None:
        report = compare_snapshots(snapshot(), snapshot(finding("lock-missing")))
        self.assertTrue(report.regressed)
        self.assertEqual(report.exit_code, 1)
        self.assertEqual(
            report.new_findings,
            (DriftFinding("lock-missing", WARN, "msg", ("a.txt",)),),
        )

    def test_resolved_finding_is_not_regression(self) -> None:
        report = compare_snapshots(snapshot(finding("lock-missing")), snapshot())
        self.assertFalse(report.regressed)
        self.assertEqual(
            report.resolved,
            (DriftFinding("lock-missing", WARN, "msg", ("a.txt",)),),
        )

    def test_escalated_finding_is_regression(self) -> None:
        report = compare_snapshots(
            snapshot(finding("lock-missing", WARN)), snapshot(finding("lock-missing", FAIL))
        )
        self.assertTrue(report.regressed)
        self.assertEqual(report.new_findings, ())
        self.assertEqual(
            report.escalated,
            (SeverityChange("lock-missing", "msg", ("a.txt",), WARN, FAIL),),
        )

    def test_improved_finding_is_not_regression(self) -> None:
        report = compare_snapshots(snapshot(finding("x", FAIL)), snapshot(finding("x", WARN)))
        self.assertEqual(report.improved, (SeverityChange("x", "msg", ("a.txt",), FAIL, WARN),))
        self.assertEqual(report.escalated, ())
        self.assertFalse(report.regressed)

    def test_accepts_report_objects(self) -> None:
        base = Report(findings=(Finding("lock-missing", WARN, "no lockfile", ("a.txt",)),))
        head = Report(
            findings=(
                Finding("lock-missing", WARN, "no lockfile", ("a.txt",)),
                Finding("no-ci", FAIL, "no CI workflow"),
            )
        )
        report = compare_snapshots(base, head)
        self.assertEqual([f.id for f in report.new_findings], ["no-ci"])
        self.assertEqual((report.status_before, report.status_after), (WARN, FAIL))
        self.assertTrue(report.status_regressed)


class TestMatching(unittest.TestCase):
    def test_evidence_order_and_duplicates_ignored(self) -> None:
        base = snapshot(finding("x", evidence=("b.txt", "a.txt")))
        head = snapshot(finding("x", evidence=("a.txt", "b.txt", "a.txt")))
        self.assertFalse(compare_snapshots(base, head).regressed)

    def test_evidence_string_is_single_path(self) -> None:
        base = snapshot({"id": "x", "severity": WARN, "message": "m", "evidence": "a.txt"})
        head = snapshot(finding("x", message="m"))
        self.assertFalse(compare_snapshots(base, head).regressed)

    def test_changed_message_or_evidence_counts_as_new(self) -> None:
        base = snapshot(finding("x"))
        for changed in (finding("x", message="other"), finding("x", evidence=("b.txt",))):
            report = compare_snapshots(base, snapshot(changed))
            self.assertEqual(len(report.new_findings), 1)
            self.assertEqual(len(report.resolved), 1)

    def test_duplicate_keys_use_worst_severity(self) -> None:
        head = snapshot(finding("x", FAIL), finding("x", WARN))
        report = compare_snapshots(snapshot(finding("x", WARN)), head)
        self.assertEqual(report.escalated[0].after, FAIL)

    def test_missing_message_and_evidence_default_empty(self) -> None:
        report = compare_snapshots(snapshot(), snapshot({"id": "x", "severity": WARN}))
        self.assertEqual(report.new_findings, (DriftFinding("x", WARN, "", ()),))


class TestThresholds(unittest.TestCase):
    def test_pass_and_skip_findings_never_regress(self) -> None:
        head = snapshot(finding("ok", PASS), finding("skipped", SKIP), status=PASS)
        report = compare_snapshots(snapshot(status=PASS), head)
        self.assertFalse(report.regressed)
        self.assertEqual(report.new_findings, ())

    def test_fail_on_fail_ignores_new_warnings(self) -> None:
        head = snapshot(finding("x", WARN), status=PASS)
        report = compare_snapshots(snapshot(status=PASS), head, fail_on=FAIL)
        self.assertEqual(report.new_findings, ())
        self.assertFalse(report.regressed)

    def test_fail_on_fail_ignores_escalation_to_warn(self) -> None:
        base = snapshot(finding("x", PASS), status=WARN)
        head = snapshot(finding("x", WARN), status=WARN)
        report = compare_snapshots(base, head, fail_on=FAIL)
        self.assertEqual(report.escalated, ())
        self.assertFalse(report.regressed)

    def test_fail_on_fail_flags_new_failures(self) -> None:
        report = compare_snapshots(snapshot(), snapshot(finding("x", FAIL)), fail_on=FAIL)
        self.assertTrue(report.regressed)

    def test_invalid_fail_on(self) -> None:
        for value in (PASS, SKIP, "warn", None):
            with self.assertRaises(ValueError):
                compare_snapshots({}, {}, fail_on=value)


class TestStatus(unittest.TestCase):
    def test_explicit_status_regression(self) -> None:
        report = compare_snapshots({"status": PASS}, {"status": WARN})
        self.assertTrue(report.status_regressed)
        self.assertTrue(report.regressed)

    def test_status_improvement_is_not_regression(self) -> None:
        report = compare_snapshots({"status": FAIL}, {"status": PASS})
        self.assertFalse(report.status_regressed)
        self.assertFalse(report.regressed)

    def test_skip_to_pass_is_not_regression(self) -> None:
        self.assertFalse(compare_snapshots({"status": SKIP}, {"status": PASS}).regressed)

    def test_derived_status_all_skip(self) -> None:
        report = compare_snapshots(snapshot(finding("x", SKIP)), snapshot())
        self.assertEqual(report.status_before, SKIP)
        self.assertEqual(report.status_after, PASS)

    def test_invalid_status(self) -> None:
        with self.assertRaises(ValueError):
            compare_snapshots({"status": "BROKEN"}, {})


class TestScore(unittest.TestCase):
    def test_score_drop_regresses(self) -> None:
        report = compare_snapshots({"score": 90}, {"score": 85.5})
        self.assertTrue(report.score_regressed)
        self.assertTrue(report.regressed)
        self.assertEqual((report.score_before, report.score_after), (90.0, 85.5))

    def test_score_drop_within_tolerance(self) -> None:
        report = compare_snapshots({"score": 90}, {"score": 85}, max_score_drop=5)
        self.assertFalse(report.score_regressed)

    def test_score_increase_is_fine(self) -> None:
        self.assertFalse(compare_snapshots({"score": 70}, {"score": 90}).regressed)

    def test_score_ignored_when_one_side_missing(self) -> None:
        self.assertFalse(compare_snapshots({"score": 90}, {}).score_regressed)
        self.assertFalse(compare_snapshots({}, {"score": 10}).score_regressed)

    def test_invalid_score(self) -> None:
        for value in ("90", True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compare_snapshots({"score": value}, {})

    def test_invalid_max_score_drop(self) -> None:
        for value in (-1, float("nan"), "1", True):
            with self.assertRaises(ValueError):
                compare_snapshots({}, {}, max_score_drop=value)


class TestValidation(unittest.TestCase):
    def test_snapshot_must_be_mapping_or_report(self) -> None:
        for bad in (None, [], "snapshot"):
            with self.assertRaises(TypeError):
                compare_snapshots(bad, {})
            with self.assertRaises(TypeError):
                compare_snapshots({}, bad)

    def test_findings_must_be_list(self) -> None:
        for bad in ("x", {"id": "x"}, 3):
            with self.assertRaises(TypeError):
                compare_snapshots({"findings": bad}, {})

    def test_finding_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_snapshots(snapshot("not-a-mapping"), {})

    def test_finding_requires_id_and_severity(self) -> None:
        bad_findings = (
            {"severity": WARN},
            {"id": " ", "severity": WARN},
            {"id": "x"},
            {"id": "x", "severity": "warn"},
        )
        for bad in bad_findings:
            with self.assertRaises(ValueError):
                compare_snapshots(snapshot(bad), {})

    def test_finding_field_types(self) -> None:
        for bad in (
            {"id": "x", "severity": WARN, "message": 3},
            {"id": "x", "severity": WARN, "evidence": [1]},
            {"id": "x", "severity": WARN, "evidence": {"a": 1}},
        ):
            with self.assertRaises(TypeError):
                compare_snapshots(snapshot(bad), {})

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(ValueError) as ctx:
            compare_snapshots(snapshot({"id": "x", "severity": secret}), {})
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("base", str(ctx.exception))


class TestDeterminism(unittest.TestCase):
    def test_input_order_does_not_matter(self) -> None:
        items = [finding("b"), finding("a", FAIL), finding("c", message="z")]
        first = compare_snapshots(snapshot(), snapshot(*items))
        second = compare_snapshots(snapshot(), snapshot(*reversed(items)))
        self.assertEqual(first, second)
        self.assertEqual([f.id for f in first.new_findings], ["a", "b", "c"])

    def test_to_dict_is_json_serializable_and_stable(self) -> None:
        base = snapshot(
            finding("gone"), finding("x", FAIL), finding("y", WARN), score=90, status=FAIL
        )
        head = snapshot(
            finding("x", WARN), finding("y", FAIL), finding("new"), score=80, status=FAIL
        )
        data = compare_snapshots(base, head).to_dict()
        self.assertEqual(
            json.dumps(data, sort_keys=True),
            json.dumps(compare_snapshots(base, head).to_dict(), sort_keys=True),
        )
        self.assertTrue(data["regressed"])
        self.assertEqual(data["status"], {"before": FAIL, "after": FAIL, "regressed": False})
        self.assertEqual(data["score"], {"before": 90.0, "after": 80.0, "regressed": True})
        self.assertEqual([f["id"] for f in data["new_findings"]], ["new"])
        self.assertEqual(data["escalated"][0]["id"], "y")
        self.assertEqual(data["resolved"][0]["evidence"], ["a.txt"])
        self.assertEqual(
            data["improved"][0],
            {"id": "x", "message": "msg", "evidence": ["a.txt"], "before": FAIL, "after": WARN},
        )


if __name__ == "__main__":
    unittest.main()
