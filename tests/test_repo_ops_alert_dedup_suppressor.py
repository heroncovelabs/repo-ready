import unittest

from repo_ready.repo_ops_alert_dedup_suppressor import (
    OpsAlert,
    alert_fingerprint,
    parse_alert,
    render_suppression_markdown,
    suppress_duplicate_alerts,
)


def _alert(timestamp: int, **overrides: object) -> OpsAlert:
    fields: dict[str, object] = {
        "source": "ci-runner",
        "title": "Graded check failed",
        "timestamp": timestamp,
        "severity": "high",
        "visibility": "private repo",
        "repo": "acme/service",
        "body": "pytest exited with code 1",
        "labels": ("ci", "graded"),
    }
    fields.update(overrides)
    return OpsAlert(**fields)  # type: ignore[arg-type]


class TestFingerprint(unittest.TestCase):
    def test_is_stable_hex_digest(self) -> None:
        fp = alert_fingerprint(_alert(0))
        self.assertEqual(len(fp), 64)
        self.assertEqual(fp, alert_fingerprint(_alert(0)))

    def test_ignores_timestamp_case_whitespace_and_label_order(self) -> None:
        base = alert_fingerprint(_alert(0))
        variant = _alert(
            999,
            title="  graded CHECK\tfailed ",
            body="pytest  exited with\ncode 1",
            labels=("GRADED", "ci", "ci"),
        )
        self.assertEqual(base, alert_fingerprint(variant))

    def test_distinguishes_content_and_visibility(self) -> None:
        base = alert_fingerprint(_alert(0))
        self.assertNotEqual(base, alert_fingerprint(_alert(0, visibility="public repo")))
        self.assertNotEqual(base, alert_fingerprint(_alert(0, severity="low")))
        self.assertNotEqual(base, alert_fingerprint(_alert(0, body="exit code 2")))
        self.assertNotEqual(base, alert_fingerprint(_alert(0, repo="acme/other")))
        self.assertNotEqual(base, alert_fingerprint(_alert(0, labels=("ci",))))


class TestSuppression(unittest.TestCase):
    def test_repeats_within_cooldown_are_suppressed(self) -> None:
        report = suppress_duplicate_alerts([_alert(0), _alert(10), _alert(59)], 60)
        self.assertEqual([d.emitted for d in report.decisions], [True, False, False])
        self.assertEqual(report.decisions[1].cooldown_remaining_s, 50)
        self.assertEqual(report.decisions[2].cooldown_remaining_s, 1)
        self.assertEqual(len(report.emitted), 1)
        self.assertEqual(len(report.suppressed), 2)
        self.assertEqual(report.unique_fingerprints, 1)

    def test_reemits_at_cooldown_boundary_with_suppressed_count(self) -> None:
        report = suppress_duplicate_alerts(
            [_alert(0), _alert(30), _alert(45), _alert(60), _alert(70)], 60
        )
        self.assertEqual(
            [d.emitted for d in report.decisions], [True, False, False, True, False]
        )
        self.assertEqual(report.decisions[3].suppressed_since_last, 2)
        self.assertEqual(report.decisions[4].cooldown_remaining_s, 50)

    def test_window_anchors_on_last_emission_not_last_seen(self) -> None:
        # A continuously firing alert still re-emits once per cooldown.
        alerts = [_alert(t) for t in range(0, 130, 10)]
        report = suppress_duplicate_alerts(alerts, 60)
        self.assertEqual([a.timestamp for a in report.emitted], [0, 60, 120])

    def test_distinct_fingerprints_are_independent(self) -> None:
        report = suppress_duplicate_alerts(
            [_alert(0), _alert(1, visibility="public repo"), _alert(2), _alert(3, title="Disk full")],
            60,
        )
        self.assertEqual([d.emitted for d in report.decisions], [True, True, False, True])
        self.assertEqual(report.unique_fingerprints, 3)

    def test_orders_by_timestamp_and_keeps_input_order_for_ties(self) -> None:
        first = _alert(5, source="scheduler")
        second = _alert(5, source="scheduler", title="  graded check FAILED")
        report = suppress_duplicate_alerts([_alert(20), first, second], 60)
        self.assertEqual([d.alert for d in report.decisions], [first, second, _alert(20)])
        self.assertEqual([d.emitted for d in report.decisions], [True, False, True])

    def test_zero_cooldown_disables_suppression(self) -> None:
        report = suppress_duplicate_alerts([_alert(0), _alert(0), _alert(1)], 0)
        self.assertTrue(all(d.emitted for d in report.decisions))

    def test_accepts_mappings(self) -> None:
        report = suppress_duplicate_alerts(
            [
                {"source": "monitor", "title": "Queue backlog", "timestamp": 0},
                {"source": "monitor", "title": "queue backlog", "timestamp": 5},
            ],
            30,
        )
        self.assertEqual([d.emitted for d in report.decisions], [True, False])

    def test_empty_input(self) -> None:
        report = suppress_duplicate_alerts([], 60)
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.unique_fingerprints, 0)

    def test_is_deterministic(self) -> None:
        alerts = [_alert(t, severity=s) for t in (3, 1, 2) for s in ("high", "low")]
        self.assertEqual(
            suppress_duplicate_alerts(alerts, 10), suppress_duplicate_alerts(alerts, 10)
        )


class TestInvalidInput(unittest.TestCase):
    def test_rejects_bad_cooldown(self) -> None:
        for bad in (-1, 1.5, True, "60", None):
            with self.subTest(cooldown=bad), self.assertRaises(ValueError):
                suppress_duplicate_alerts([_alert(0)], bad)  # type: ignore[arg-type]

    def test_rejects_bad_alert_fields(self) -> None:
        cases = {
            "source": "",
            "title": "   ",
            "severity": "urgent",
            "visibility": "internal",
            "repo": None,
            "body": 3,
            "labels": ["ci"],
        }
        for name, value in cases.items():
            with self.subTest(field=name), self.assertRaises(ValueError):
                _alert(0, **{name: value})
        with self.assertRaises(ValueError):
            _alert(0, labels=("ci", 1))

    def test_rejects_bad_timestamp(self) -> None:
        for bad in (-1, 1.0, True, "0", None):
            with self.subTest(timestamp=bad), self.assertRaises(ValueError):
                _alert(bad)  # type: ignore[arg-type]

    def test_parse_alert_rejects_malformed_mappings(self) -> None:
        with self.assertRaises(ValueError):
            parse_alert(["not", "a", "mapping"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_alert({"source": "monitor", "title": "x"})
        with self.assertRaises(ValueError):
            parse_alert({"source": "monitor", "title": "x", "timestamp": 0, "labels": "ci"})
        with self.assertRaises(ValueError):
            suppress_duplicate_alerts([{"title": "x", "timestamp": 0}], 60)

    def test_parse_alert_converts_label_lists(self) -> None:
        alert = parse_alert(
            {"source": "monitor", "title": "x", "timestamp": 0, "labels": ["a", "b"]}
        )
        self.assertEqual(alert.labels, ("a", "b"))


class TestMarkdown(unittest.TestCase):
    def test_renders_summary_rows_and_signature(self) -> None:
        report = suppress_duplicate_alerts(
            [_alert(0, title="Graded | check"), _alert(10, title="Graded | check")], 60
        )
        text = render_suppression_markdown(report)
        fp = report.decisions[0].fingerprint[:12]
        self.assertIn("- Emitted: 1", text)
        self.assertIn("- Suppressed: 1", text)
        self.assertIn(
            f"| 0 | emit | private repo | acme/service | high | Graded \\| check | `{fp}` "
            "| 0 suppressed since last |",
            text,
        )
        self.assertIn("| 10 | suppress | private repo |", text)
        self.assertIn("cooldown 50s left", text)
        self.assertTrue(text.endswith("_The Ormas team_\n"))
        self.assertEqual(text, render_suppression_markdown(report))

    def test_renders_empty_report(self) -> None:
        text = render_suppression_markdown(suppress_duplicate_alerts([], 30))
        self.assertIn("No alerts received.", text)
        self.assertIn("- Cooldown: 30s", text)


if __name__ == "__main__":
    unittest.main()
