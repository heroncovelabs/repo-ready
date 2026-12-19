import json
import unittest

from repo_ready.health_probe_readiness import (
    DEGRADED,
    NOT_READY,
    READY,
    ProbeResult,
    ProbeVerdict,
    ReadinessVerdict,
    evaluate_readiness,
)


class ProbeResultTest(unittest.TestCase):
    def test_defaults_to_non_critical(self) -> None:
        self.assertFalse(ProbeResult("db", "pass", 10).critical)

    def test_status_is_normalised(self) -> None:
        self.assertEqual(ProbeResult("db", " PASS ", 10).status, "pass")

    def test_rejects_unknown_status(self) -> None:
        with self.assertRaisesRegex(ValueError, "status must be one of"):
            ProbeResult("db", "ok", 10)

    def test_rejects_non_string_status(self) -> None:
        with self.assertRaises(TypeError):
            ProbeResult("db", 1, 10)  # type: ignore[arg-type]

    def test_rejects_blank_name(self) -> None:
        for name in ("", "   ", None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ProbeResult(name, "pass", 10)  # type: ignore[arg-type]

    def test_rejects_invalid_latency(self) -> None:
        for latency in (-1, float("nan"), float("inf")):
            with self.subTest(latency=latency), self.assertRaises(ValueError):
                ProbeResult("db", "pass", latency)
        for latency in ("10", None, True):
            with self.subTest(latency=latency), self.assertRaises(TypeError):
                ProbeResult("db", "pass", latency)  # type: ignore[arg-type]

    def test_rejects_non_bool_critical(self) -> None:
        with self.assertRaises(TypeError):
            ProbeResult("db", "pass", 10, critical=1)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        probe = ProbeResult("db", "pass", 10)
        with self.assertRaises(AttributeError):
            probe.status = "fail"  # type: ignore[misc]


class EvaluateReadinessTest(unittest.TestCase):
    def test_all_passing_is_ready(self) -> None:
        report = evaluate_readiness(
            [ProbeResult("db", "pass", 12, critical=True), ProbeResult("cache", "pass", 3)],
            max_latency_ms=100,
        )
        self.assertEqual(report.verdict, READY)
        self.assertTrue(report.ready)
        self.assertEqual(report.reasons, ())
        self.assertEqual([p.name for p in report.probes], ["cache", "db"])
        for probe in report.probes:
            self.assertEqual(probe.verdict, READY)
            self.assertEqual(probe.reasons, ("probe passed within latency threshold",))

    def test_critical_failure_is_not_ready(self) -> None:
        report = evaluate_readiness(
            [ProbeResult("db", "fail", 5, critical=True), ProbeResult("cache", "pass", 3)],
            max_latency_ms=100,
        )
        self.assertEqual(report.verdict, NOT_READY)
        self.assertFalse(report.ready)
        self.assertEqual(report.probes[1], ProbeVerdict("db", NOT_READY, ("critical probe failed",)))
        self.assertEqual(report.reasons, ("db: critical probe failed",))

    def test_non_critical_failure_is_degraded(self) -> None:
        report = evaluate_readiness(
            [ProbeResult("db", "pass", 5, critical=True), ProbeResult("cache", "fail", 3)],
            max_latency_ms=100,
        )
        self.assertEqual(report.verdict, DEGRADED)
        self.assertEqual(report.probes[0], ProbeVerdict("cache", DEGRADED, ("non-critical probe failed",)))

    def test_warning_is_degraded_even_when_critical(self) -> None:
        report = evaluate_readiness([ProbeResult("db", "warn", 5, critical=True)], max_latency_ms=100)
        self.assertEqual(report.verdict, DEGRADED)
        self.assertEqual(report.reasons, ("db: probe reported a warning",))

    def test_slow_probe_is_degraded(self) -> None:
        report = evaluate_readiness([ProbeResult("db", "pass", 250.5, critical=True)], max_latency_ms=200)
        self.assertEqual(report.verdict, DEGRADED)
        self.assertEqual(report.probes[0].reasons, ("latency 250.5 ms exceeds threshold 200 ms",))

    def test_latency_at_threshold_is_ready(self) -> None:
        report = evaluate_readiness([ProbeResult("db", "pass", 200)], max_latency_ms=200)
        self.assertEqual(report.verdict, READY)

    def test_zero_threshold_only_accepts_zero_latency(self) -> None:
        self.assertEqual(evaluate_readiness([ProbeResult("db", "pass", 0)], max_latency_ms=0).verdict, READY)
        self.assertEqual(evaluate_readiness([ProbeResult("db", "pass", 0.1)], max_latency_ms=0).verdict, DEGRADED)

    def test_failed_and_slow_probe_lists_both_reasons(self) -> None:
        report = evaluate_readiness([ProbeResult("db", "fail", 900, critical=True)], max_latency_ms=100)
        self.assertEqual(report.verdict, NOT_READY)
        self.assertEqual(
            report.probes[0].reasons,
            ("critical probe failed", "latency 900 ms exceeds threshold 100 ms"),
        )

    def test_worst_verdict_wins(self) -> None:
        report = evaluate_readiness(
            [
                ProbeResult("a", "pass", 1),
                ProbeResult("b", "warn", 1),
                ProbeResult("c", "fail", 1, critical=True),
            ],
            max_latency_ms=10,
        )
        self.assertEqual(report.verdict, NOT_READY)
        self.assertEqual([p.verdict for p in report.probes], [READY, DEGRADED, NOT_READY])
        self.assertEqual(report.reasons, ("b: probe reported a warning", "c: critical probe failed"))

    def test_no_probes_is_not_ready(self) -> None:
        report = evaluate_readiness([], max_latency_ms=100)
        self.assertEqual(report, ReadinessVerdict(NOT_READY, 100, (), ("no probes reported",)))

    def test_accepts_any_iterable(self) -> None:
        probes = (ProbeResult(name, "pass", 1) for name in ("x", "y"))
        self.assertEqual(evaluate_readiness(probes, max_latency_ms=5).verdict, READY)

    def test_output_is_order_independent(self) -> None:
        probes = [ProbeResult("b", "warn", 1), ProbeResult("a", "fail", 50), ProbeResult("c", "pass", 2)]
        forward = evaluate_readiness(probes, max_latency_ms=10)
        backward = evaluate_readiness(list(reversed(probes)), max_latency_ms=10)
        self.assertEqual(forward, backward)

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate probe name"):
            evaluate_readiness([ProbeResult("db", "pass", 1), ProbeResult("db", "fail", 1)], max_latency_ms=10)

    def test_rejects_non_probe_items(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_readiness([{"name": "db"}], max_latency_ms=10)  # type: ignore[list-item]

    def test_rejects_invalid_threshold(self) -> None:
        probes = [ProbeResult("db", "pass", 1)]
        for threshold in (-1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                evaluate_readiness(probes, max_latency_ms=threshold)
        for threshold in ("100", None, False):
            with self.subTest(threshold=threshold), self.assertRaises(TypeError):
                evaluate_readiness(probes, max_latency_ms=threshold)  # type: ignore[arg-type]

    def test_threshold_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_readiness([], 100)  # type: ignore[misc]

    def test_to_dict_is_json_serialisable(self) -> None:
        report = evaluate_readiness(
            [ProbeResult("db", "pass", 1, critical=True), ProbeResult("queue", "pass", 40)],
            max_latency_ms=20,
        )
        self.assertEqual(
            json.loads(json.dumps(report.to_dict())),
            {
                "verdict": DEGRADED,
                "max_latency_ms": 20,
                "reasons": ["queue: latency 40 ms exceeds threshold 20 ms"],
                "probes": [
                    {"name": "db", "verdict": READY, "reasons": ["probe passed within latency threshold"]},
                    {"name": "queue", "verdict": DEGRADED, "reasons": ["latency 40 ms exceeds threshold 20 ms"]},
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
