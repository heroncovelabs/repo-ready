import json
import unittest

from repo_ready.ops_tools_health_probe_aggregator import (
    DEGRADED,
    DOWN,
    HEALTHY,
    SIGNATURE,
    EndpointSnapshot,
    HealthReport,
    aggregate_health,
    format_report,
)


def snap(component: str, endpoint: str, code: int | None = 200, latency: float = 50, at: float = 0) -> EndpointSnapshot:
    return EndpointSnapshot(component, endpoint, code, latency, at)


class EndpointSnapshotTest(unittest.TestCase):
    def test_names_are_stripped(self) -> None:
        snapshot = EndpointSnapshot(" api ", " /healthz ", 200, 10)
        self.assertEqual((snapshot.component, snapshot.endpoint), ("api", "/healthz"))

    def test_accepts_missing_response(self) -> None:
        self.assertIsNone(EndpointSnapshot("api", "/healthz", None, 0).status_code)

    def test_rejects_blank_names(self) -> None:
        for name in ("", "   ", None):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "component"):
                    EndpointSnapshot(name, "/healthz", 200, 10)  # type: ignore[arg-type]
                with self.assertRaisesRegex(ValueError, "endpoint"):
                    EndpointSnapshot("api", name, 200, 10)  # type: ignore[arg-type]

    def test_rejects_invalid_status_code(self) -> None:
        for code in (99, 600, -1):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "status_code"):
                EndpointSnapshot("api", "/healthz", code, 10)
        for code in ("200", 200.0, True):
            with self.subTest(code=code), self.assertRaises(TypeError):
                EndpointSnapshot("api", "/healthz", code, 10)  # type: ignore[arg-type]

    def test_rejects_invalid_numbers(self) -> None:
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "latency_ms"):
                    EndpointSnapshot("api", "/healthz", 200, value)
                with self.assertRaisesRegex(ValueError, "checked_at"):
                    EndpointSnapshot("api", "/healthz", 200, 10, value)
        for value in ("10", None, False):
            with self.subTest(value=value), self.assertRaises(TypeError):
                EndpointSnapshot("api", "/healthz", 200, value)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        snapshot = snap("api", "/healthz")
        with self.assertRaises(AttributeError):
            snapshot.status_code = 500  # type: ignore[misc]


class EndpointGradingTest(unittest.TestCase):
    def grade(self, code: int | None, latency: float = 50) -> tuple[str, str]:
        report = aggregate_health([snap("api", "/healthz", code, latency)], max_latency_ms=100)
        endpoint = report.components[0].endpoints[0]
        return endpoint.status, endpoint.reason

    def test_success_and_redirect_are_healthy(self) -> None:
        for code in (200, 204, 301, 399):
            with self.subTest(code=code):
                self.assertEqual(self.grade(code)[0], HEALTHY)

    def test_error_codes_are_down(self) -> None:
        for code in (100, 199, 400, 429, 500, 503):
            with self.subTest(code=code):
                self.assertEqual(self.grade(code), (DOWN, f"HTTP {code}"))

    def test_no_response_is_down(self) -> None:
        self.assertEqual(self.grade(None), (DOWN, "no HTTP response"))

    def test_latency_threshold_is_inclusive(self) -> None:
        self.assertEqual(self.grade(200, 100)[0], HEALTHY)
        self.assertEqual(self.grade(200, 100.5), (DEGRADED, "latency 100.5 ms exceeds threshold 100 ms"))

    def test_slow_error_is_still_down(self) -> None:
        self.assertEqual(self.grade(500, 5000)[0], DOWN)


class AggregateHealthTest(unittest.TestCase):
    def test_all_healthy(self) -> None:
        report = aggregate_health(
            [snap("api", "/healthz"), snap("api", "/readyz"), snap("db", "/ping")],
            max_latency_ms=100,
        )
        self.assertEqual(report.status, HEALTHY)
        self.assertEqual(report.degraded_components, ())
        self.assertEqual(report.down_components, ())

    def test_partially_failing_component_is_degraded(self) -> None:
        report = aggregate_health(
            [snap("api", "/healthz"), snap("api", "/readyz", 503)],
            max_latency_ms=100,
            critical_components=["api"],
        )
        self.assertEqual(report.status, DEGRADED)
        self.assertEqual(report.degraded_components, ("api",))

    def test_slow_component_is_degraded(self) -> None:
        report = aggregate_health([snap("api", "/healthz", latency=250)], max_latency_ms=100)
        self.assertEqual(report.status, DEGRADED)
        self.assertEqual(report.degraded_components, ("api",))

    def test_non_critical_down_component_degrades_overall(self) -> None:
        report = aggregate_health(
            [snap("api", "/healthz"), snap("search", "/healthz", None)],
            max_latency_ms=100,
        )
        self.assertEqual(report.status, DEGRADED)
        self.assertEqual(report.down_components, ("search",))
        self.assertEqual(report.degraded_components, ())

    def test_critical_down_component_takes_overall_down(self) -> None:
        report = aggregate_health(
            [snap("api", "/healthz", 500), snap("api", "/readyz", None), snap("cache", "/ping", latency=300)],
            max_latency_ms=100,
            critical_components=["api"],
        )
        self.assertEqual(report.status, DOWN)
        self.assertEqual(report.down_components, ("api",))
        self.assertEqual(report.degraded_components, ("cache",))
        self.assertTrue(report.components[0].critical)
        self.assertFalse(report.components[1].critical)

    def test_critical_component_without_snapshots_is_down(self) -> None:
        report = aggregate_health([snap("api", "/healthz")], max_latency_ms=100, critical_components=["db"])
        self.assertEqual(report.status, DOWN)
        self.assertEqual(report.down_components, ("db",))
        self.assertEqual(report.components[1].endpoints, ())

    def test_only_critical_components_without_snapshots(self) -> None:
        report = aggregate_health([], max_latency_ms=100, critical_components=("db",))
        self.assertEqual(report.status, DOWN)

    def test_latest_snapshot_per_endpoint_wins(self) -> None:
        snapshots = [
            snap("api", "/healthz", 200, at=30),
            snap("api", "/healthz", 500, at=10),
            snap("api", "/healthz", None, at=20),
        ]
        report = aggregate_health(snapshots, max_latency_ms=100)
        self.assertEqual(report.status, HEALTHY)
        self.assertEqual(report.components[0].endpoints[0].status_code, 200)

    def test_recovery_after_outage(self) -> None:
        snapshots = [snap("api", "/healthz", 200, at=1), snap("api", "/healthz", 503, at=2)]
        self.assertEqual(aggregate_health(snapshots, max_latency_ms=100).status, DEGRADED)

    def test_output_is_sorted_and_order_independent(self) -> None:
        snapshots = [
            snap("web", "/b", 500),
            snap("api", "/z"),
            snap("web", "/a"),
            snap("api", "/a", latency=500),
        ]
        forward = aggregate_health(snapshots, max_latency_ms=100)
        backward = aggregate_health(list(reversed(snapshots)), max_latency_ms=100)
        self.assertEqual(forward, backward)
        self.assertEqual([c.component for c in forward.components], ["api", "web"])
        self.assertEqual([e.endpoint for e in forward.components[1].endpoints], ["/a", "/b"])
        self.assertEqual(forward.degraded_components, ("api", "web"))

    def test_accepts_generators(self) -> None:
        report = aggregate_health((snap("api", f"/e{i}") for i in range(3)), max_latency_ms=100)
        self.assertEqual(len(report.components[0].endpoints), 3)

    def test_rejects_empty_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            aggregate_health([], max_latency_ms=100)

    def test_rejects_duplicate_snapshot(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate snapshot for api//healthz"):
            aggregate_health([snap("api", "/healthz", at=5), snap("api", "/healthz", 500, at=5)], max_latency_ms=100)

    def test_rejects_non_snapshot_items(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_health([{"component": "api"}], max_latency_ms=100)  # type: ignore[list-item]

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_health([snap("api", "/healthz")], max_latency_ms=-1)
        with self.assertRaises(TypeError):
            aggregate_health([snap("api", "/healthz")], max_latency_ms="100")  # type: ignore[arg-type]

    def test_rejects_invalid_critical_components(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_health([snap("api", "/healthz")], max_latency_ms=100, critical_components="api")
        with self.assertRaises(ValueError):
            aggregate_health([snap("api", "/healthz")], max_latency_ms=100, critical_components=[" "])


class ReportOutputTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_health(
            [
                snap("public-repo-api", "/healthz", 200, 40),
                snap("public-repo-api", "/readyz", 503, 12),
                snap("private-repo-api", "/healthz", 200, 20),
            ],
            max_latency_ms=100,
            critical_components=["private-repo-api"],
        )

    def test_to_dict_is_json_serialisable(self) -> None:
        data = json.loads(json.dumps(self.report.to_dict()))
        self.assertEqual(data["status"], DEGRADED)
        self.assertEqual(data["degraded_components"], ["public-repo-api"])
        self.assertEqual(data["down_components"], [])
        self.assertEqual(data["components"][0]["component"], "private-repo-api")
        self.assertTrue(data["components"][0]["critical"])
        self.assertEqual(
            data["components"][1]["endpoints"][1],
            {"endpoint": "/readyz", "status": DOWN, "status_code": 503, "latency_ms": 12, "reason": "HTTP 503"},
        )

    def test_format_report_lists_unhealthy_components(self) -> None:
        self.assertEqual(
            format_report(self.report),
            "Overall health: degraded\n"
            "- public-repo-api: degraded\n"
            "  - /readyz: down (HTTP 503)\n"
            "\n"
            "-- The Ormas team",
        )

    def test_format_report_marks_missing_critical_component(self) -> None:
        report = aggregate_health([], max_latency_ms=100, critical_components=["db"])
        self.assertIn("- db (critical): down\n  - no snapshots reported", format_report(report))

    def test_format_report_healthy(self) -> None:
        report = aggregate_health([snap("api", "/healthz")], max_latency_ms=100)
        text = format_report(report)
        self.assertIn("All components healthy.", text)
        self.assertTrue(text.endswith(f"-- {SIGNATURE}"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_report_type(self) -> None:
        self.assertIsInstance(self.report, HealthReport)


if __name__ == "__main__":
    unittest.main()
