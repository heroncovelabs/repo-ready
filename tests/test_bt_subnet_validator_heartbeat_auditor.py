import json
import unittest

from repo_ready import bt_subnet_validator_heartbeat_auditor as auditor


def beat(validator, epoch, observed_at):
    return {"validator": validator, "epoch": epoch, "observed_at": observed_at}


def series(validator, *times, epoch=10):
    return [beat(validator, epoch, t) for t in times]


POLICY = auditor.HeartbeatPolicy(expected_interval_seconds=60)


def audit(records, now=1120, policy=POLICY, **kwargs):
    return auditor.audit_validator_heartbeats(records, now=now, policy=policy, **kwargs)


def rules(report):
    return [(f.validator, f.rule) for f in report.findings]


class TestPolicy(unittest.TestCase):
    def test_defaults_derive_from_interval(self) -> None:
        self.assertEqual(POLICY.stale_after_seconds, 180)
        self.assertEqual(POLICY.drift_tolerance_seconds, 6)
        self.assertEqual(POLICY.max_cumulative_drift_seconds, 60)
        self.assertEqual(POLICY.max_epoch_lag, 1)

    def test_invalid_values(self) -> None:
        for bad in (0, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                auditor.HeartbeatPolicy(expected_interval_seconds=bad)
        for name in ("stale_after_seconds", "drift_tolerance_seconds", "max_epoch_lag"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                auditor.HeartbeatPolicy(expected_interval_seconds=60, **{name: -1})
        for bad in (True, "60", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                auditor.HeartbeatPolicy(expected_interval_seconds=bad)
        with self.assertRaises(TypeError):
            auditor.HeartbeatPolicy(expected_interval_seconds=60, max_epoch_lag=1.5)


class TestAudit(unittest.TestCase):
    def test_healthy_validators_pass(self) -> None:
        report = audit(series("v1", 1000, 1060, 1120) + series("v2", 1001, 1061, 1121))
        self.assertEqual(report.status, "PASS")
        self.assertEqual(report.findings, ())
        self.assertEqual(report.reference_epoch, 10)
        summary = report.validators[0]
        self.assertEqual((summary.heartbeats, summary.age_seconds), (3, 0))
        self.assertEqual(summary.mean_interval_seconds, 60)

    def test_empty_input_is_skipped(self) -> None:
        report = audit([])
        self.assertEqual(report.status, "SKIP")
        self.assertIsNone(report.reference_epoch)

    def test_expected_validator_without_heartbeat(self) -> None:
        report = audit(series("v1", 1120), expected_validators=["v1", " v2 "])
        self.assertEqual(rules(report), [("v2", auditor.MISSING_HEARTBEAT)])
        self.assertIsNone(report.findings[0].epoch)
        self.assertEqual(report.validators[1].heartbeats, 0)
        self.assertEqual(report.status, "FAIL")

    def test_staleness_limit_is_exclusive(self) -> None:
        records = series("v1", 1000)
        self.assertEqual(audit(records, now=1180).status, "PASS")
        report = audit(records, now=1180.5)
        self.assertEqual(rules(report), [("v1", auditor.STALE_HEARTBEAT)])
        self.assertEqual(report.status, "FAIL")

    def test_stale_epoch_relative_to_newest_validator(self) -> None:
        records = [beat("a", 10, 1120), beat("b", 9, 1120), beat("c", 8, 1120)]
        self.assertEqual(rules(audit(records)), [("c", auditor.STALE_EPOCH)])

    def test_current_epoch_flags_lagging_and_leading(self) -> None:
        records = [beat("a", 3, 1120), beat("b", 20, 1120), beat("c", 11, 1120)]
        report = audit(records, current_epoch=10)
        self.assertEqual(report.reference_epoch, 10)
        self.assertEqual(
            rules(report), [("a", auditor.STALE_EPOCH), ("b", auditor.EPOCH_AHEAD)]
        )

    def test_epoch_regression(self) -> None:
        records = [beat("a", 11, 1060), beat("a", 10, 1120)]
        report = audit(records)
        self.assertEqual(rules(report), [("a", auditor.EPOCH_REGRESSION)])
        self.assertEqual(report.findings[0].epoch, 10)

    def test_interval_drift_late_and_early(self) -> None:
        report = audit(series("v1", 1000, 1070, 1120))
        self.assertEqual(rules(report), [("v1", auditor.INTERVAL_DRIFT)] * 2)
        self.assertIn("late", report.findings[0].message)
        self.assertIn("early", report.findings[1].message)
        self.assertEqual(report.status, "WARN")

    def test_interval_tolerance_is_exclusive_despite_float_noise(self) -> None:
        policy = auditor.HeartbeatPolicy(0.1, drift_tolerance_seconds=0, stale_after_seconds=1)
        report = audit(series("v1", 0.1, 0.2, 0.3), now=0.3, policy=policy)
        self.assertEqual(report.findings, ())
        self.assertEqual(audit(series("v1", 1054, 1120)).findings, ())

    def test_slow_cumulative_drift(self) -> None:
        times = [65 * i for i in range(14)]  # 5s late per beat, 65s in total
        report = audit(series("v1", *times), now=times[-1])
        self.assertEqual(rules(report), [("v1", auditor.CUMULATIVE_DRIFT)])
        self.assertEqual(audit(series("v1", *times[:13]), now=times[12]).findings, ())

    def test_future_heartbeat(self) -> None:
        self.assertEqual(audit(series("v1", 1126)).findings, ())
        report = audit(series("v1", 1127))
        self.assertEqual(rules(report), [("v1", auditor.FUTURE_HEARTBEAT)])

    def test_order_independent_and_duplicates_collapsed(self) -> None:
        records = series("b", 1000, 1090) + series("a", 1060, 1120)
        forward = audit(records)
        self.assertEqual(forward, audit(list(reversed(records))))
        repeated = audit(records + records)
        self.assertEqual(repeated.findings, forward.findings)
        self.assertEqual([v.duplicates for v in repeated.validators], [2, 2])

    def test_accepts_a_generator(self) -> None:
        report = audit(record for record in series("v1", 1120))
        self.assertEqual(report.validators[0].heartbeats, 1)

    def test_invalid_records(self) -> None:
        cases = [
            (TypeError, "not a mapping"),
            (ValueError, {"validator": "v1", "epoch": 1}),
            (ValueError, beat(" ", 1, 1)),
            (TypeError, beat(7, 1, 1)),
            (ValueError, beat("v1", -1, 1)),
            (TypeError, beat("v1", True, 1)),
            (TypeError, beat("v1", 1.0, 1)),
            (ValueError, beat("v1", 1, float("nan"))),
            (ValueError, beat("v1", 1, -1)),
            (TypeError, beat("v1", 1, "1")),
        ]
        for error, record in cases:
            with self.subTest(record=record), self.assertRaisesRegex(error, r"records\[0\]"):
                audit([record])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            audit([], policy={"expected_interval_seconds": 60})
        with self.assertRaises(ValueError):
            audit([], now=float("inf"))
        with self.assertRaises(ValueError):
            audit([], current_epoch=-1)
        with self.assertRaises(TypeError):
            audit([], expected_validators="v1")
        with self.assertRaises(ValueError):
            audit([], expected_validators=[""])


class TestOutput(unittest.TestCase):
    def test_to_dict_is_json_serializable(self) -> None:
        data = json.loads(json.dumps(audit(series("v1", 100)).to_dict()))
        self.assertEqual(data["status"], "FAIL")
        self.assertEqual(data["findings"][0]["rule"], auditor.STALE_HEARTBEAT)
        self.assertEqual(data["validators"][0]["latest_observed_at"], 100)

    def test_markdown_findings_are_signed_and_escaped(self) -> None:
        text = auditor.render_markdown(audit(series("a|b\nc", 100)))
        self.assertIn("| a\\|b c | stale_heartbeat | error |", text)
        self.assertTrue(text.endswith("\nThe Ormas team\n"))

    def test_markdown_without_findings(self) -> None:
        text = auditor.render_markdown(audit([]))
        self.assertIn("Status: SKIP", text)
        self.assertIn("Reference epoch: none", text)
        self.assertIn("No findings.", text)


if __name__ == "__main__":
    unittest.main()
