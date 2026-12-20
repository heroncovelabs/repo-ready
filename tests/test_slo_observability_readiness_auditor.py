import copy
import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.slo_observability_readiness_auditor import (
    COMPARISONS,
    DUPLICATE_ALERT,
    INVALID_ALERT_THRESHOLD,
    INVALID_HEALTH_PROBE,
    INVALID_METRICS_ENDPOINT,
    MISSING_ALERT_THRESHOLDS,
    MISSING_HEALTH_PROBE,
    MISSING_METRICS_ENDPOINT,
    RULES,
    ObservabilityGap,
    auditObservabilityReadiness,
)


def ready_service(name: str = "api") -> dict:
    return {
        "name": name,
        "metrics": {"path": "/metrics", "port": 9090},
        "health": {"path": "/healthz", "port": 8080, "interval_seconds": 10, "timeout_seconds": 2},
        "alerts": [
            {"metric": "http_error_rate", "threshold": 0.01, "comparison": ">"},
            {"metric": "p99_latency_ms", "threshold": 500},
        ],
    }


def rules(gaps: list[ObservabilityGap]) -> list[str]:
    return [gap.rule for gap in gaps]


def fields(gaps: list[ObservabilityGap]) -> list[str]:
    return [gap.field for gap in gaps]


class TestConstants(unittest.TestCase):
    def test_rules_are_distinct_and_ordered(self) -> None:
        self.assertEqual(
            RULES,
            (
                MISSING_METRICS_ENDPOINT,
                INVALID_METRICS_ENDPOINT,
                MISSING_HEALTH_PROBE,
                INVALID_HEALTH_PROBE,
                MISSING_ALERT_THRESHOLDS,
                INVALID_ALERT_THRESHOLD,
                DUPLICATE_ALERT,
            ),
        )
        self.assertEqual(len(RULES), len(set(RULES)))

    def test_comparisons(self) -> None:
        self.assertEqual(COMPARISONS, (">", ">=", "<", "<="))


class TestHappyPath(unittest.TestCase):
    def test_ready_single_service_has_no_gaps(self) -> None:
        self.assertEqual(auditObservabilityReadiness(ready_service()), [])

    def test_ready_services_list_has_no_gaps(self) -> None:
        manifest = {"services": [ready_service("api"), ready_service("worker")]}
        self.assertEqual(auditObservabilityReadiness(manifest), [])

    def test_optional_fields_may_be_omitted(self) -> None:
        manifest = {
            "name": "api",
            "metrics": {"path": "/metrics"},
            "health": {"path": "/healthz"},
            "alerts": [{"metric": "errors", "threshold": 1}],
        }
        self.assertEqual(auditObservabilityReadiness(manifest), [])

    def test_every_comparison_is_accepted(self) -> None:
        service = ready_service()
        service["alerts"] = [
            {"metric": "errors", "threshold": 1, "comparison": comparison} for comparison in COMPARISONS
        ]
        self.assertEqual(auditObservabilityReadiness(service), [])

    def test_empty_services_list_has_no_gaps(self) -> None:
        self.assertEqual(auditObservabilityReadiness({"services": []}), [])

    def test_does_not_mutate_manifest(self) -> None:
        manifest = {"services": [ready_service(), {"name": "bare"}]}
        snapshot = copy.deepcopy(manifest)
        auditObservabilityReadiness(manifest)
        self.assertEqual(manifest, snapshot)


class TestMissing(unittest.TestCase):
    def test_bare_service_misses_everything(self) -> None:
        gaps = auditObservabilityReadiness({"name": "bare"})
        self.assertEqual(
            rules(gaps), [MISSING_METRICS_ENDPOINT, MISSING_HEALTH_PROBE, MISSING_ALERT_THRESHOLDS]
        )
        self.assertEqual(fields(gaps), ["metrics", "health", "alerts"])
        self.assertTrue(all(gap.service == "bare" and gap.severity == "error" for gap in gaps))

    def test_none_values_count_as_missing(self) -> None:
        gaps = auditObservabilityReadiness({"name": "x", "metrics": None, "health": None, "alerts": None})
        self.assertEqual(
            rules(gaps), [MISSING_METRICS_ENDPOINT, MISSING_HEALTH_PROBE, MISSING_ALERT_THRESHOLDS]
        )

    def test_empty_alert_list_is_missing(self) -> None:
        service = ready_service()
        service["alerts"] = []
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(rules(gaps), [MISSING_ALERT_THRESHOLDS])
        self.assertEqual(gaps[0].message, "alerts declares no thresholds")

    def test_default_service_names(self) -> None:
        self.assertEqual({gap.service for gap in auditObservabilityReadiness({})}, {"service"})
        manifest = {"services": [ready_service(), {"name": "  "}]}
        self.assertEqual({gap.service for gap in auditObservabilityReadiness(manifest)}, {"services[1]"})

    def test_service_name_is_stripped(self) -> None:
        service = ready_service(" api ")
        del service["metrics"]
        self.assertEqual(auditObservabilityReadiness(service)[0].service, "api")


class TestEndpoints(unittest.TestCase):
    def test_metrics_must_be_mapping(self) -> None:
        service = ready_service()
        service["metrics"] = "/metrics"
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(rules(gaps), [INVALID_METRICS_ENDPOINT])
        self.assertEqual(fields(gaps), ["metrics"])

    def test_metrics_path_problems(self) -> None:
        for path, message in (
            (None, "metrics.path must be a non-empty string"),
            ("", "metrics.path must be a non-empty string"),
            (42, "metrics.path must be a non-empty string"),
            ("metrics", "metrics.path must start with '/', got 'metrics'"),
        ):
            with self.subTest(path=path):
                service = ready_service()
                service["metrics"] = {"path": path}
                gaps = auditObservabilityReadiness(service)
                self.assertEqual(rules(gaps), [INVALID_METRICS_ENDPOINT])
                self.assertEqual(fields(gaps), ["metrics.path"])
                self.assertEqual(gaps[0].message, message)

    def test_port_bounds(self) -> None:
        for port in (0, 65536, -1, "9090", True, 90.5):
            with self.subTest(port=port):
                service = ready_service()
                service["metrics"]["port"] = port
                service["health"]["port"] = port
                gaps = auditObservabilityReadiness(service)
                self.assertEqual(rules(gaps), [INVALID_METRICS_ENDPOINT, INVALID_HEALTH_PROBE])
                self.assertEqual(fields(gaps), ["metrics.port", "health.port"])
        for port in (1, 65535):
            with self.subTest(port=port):
                service = ready_service()
                service["metrics"]["port"] = port
                self.assertEqual(auditObservabilityReadiness(service), [])

    def test_health_must_be_mapping(self) -> None:
        service = ready_service()
        service["health"] = ["/healthz"]
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(rules(gaps), [INVALID_HEALTH_PROBE])
        self.assertEqual(fields(gaps), ["health"])

    def test_health_timings_must_be_positive_numbers(self) -> None:
        for value in (0, -5, "10", True, float("nan"), float("inf")):
            with self.subTest(value=value):
                service = ready_service()
                service["health"] = {"path": "/healthz", "interval_seconds": value, "timeout_seconds": value}
                gaps = auditObservabilityReadiness(service)
                self.assertEqual(rules(gaps), [INVALID_HEALTH_PROBE, INVALID_HEALTH_PROBE])
                self.assertEqual(fields(gaps), ["health.interval_seconds", "health.timeout_seconds"])

    def test_health_timeout_must_be_shorter_than_interval(self) -> None:
        for timeout in (10, 15):
            with self.subTest(timeout=timeout):
                service = ready_service()
                service["health"]["timeout_seconds"] = timeout
                gaps = auditObservabilityReadiness(service)
                self.assertEqual(rules(gaps), [INVALID_HEALTH_PROBE])
                self.assertEqual(
                    gaps[0].message,
                    "health.timeout_seconds must be shorter than health.interval_seconds",
                )

    def test_single_timing_is_not_compared(self) -> None:
        service = ready_service()
        del service["health"]["interval_seconds"]
        service["health"]["timeout_seconds"] = 60
        self.assertEqual(auditObservabilityReadiness(service), [])


class TestAlerts(unittest.TestCase):
    def test_alerts_must_be_list(self) -> None:
        for alerts in ({"metric": "errors", "threshold": 1}, "errors > 1", ("a",)):
            with self.subTest(alerts=alerts):
                service = ready_service()
                service["alerts"] = alerts
                gaps = auditObservabilityReadiness(service)
                self.assertEqual(rules(gaps), [INVALID_ALERT_THRESHOLD])
                self.assertEqual(fields(gaps), ["alerts"])

    def test_alert_entry_must_be_mapping(self) -> None:
        service = ready_service()
        service["alerts"] = ["errors > 1", {"metric": "errors", "threshold": 1}]
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(rules(gaps), [INVALID_ALERT_THRESHOLD])
        self.assertEqual(fields(gaps), ["alerts[0]"])

    def test_alert_metric_and_threshold(self) -> None:
        service = ready_service()
        service["alerts"] = [
            {"metric": "", "threshold": 1},
            {"metric": "errors"},
            {"metric": "latency", "threshold": "500"},
            {"metric": "saturation", "threshold": float("nan")},
            {"metric": "queue", "threshold": False},
        ]
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(rules(gaps), [INVALID_ALERT_THRESHOLD] * 5)
        self.assertEqual(
            fields(gaps),
            [
                "alerts[0].metric",
                "alerts[1].threshold",
                "alerts[2].threshold",
                "alerts[3].threshold",
                "alerts[4].threshold",
            ],
        )

    def test_negative_and_zero_thresholds_are_valid(self) -> None:
        service = ready_service()
        service["alerts"] = [
            {"metric": "errors", "threshold": 0},
            {"metric": "drift", "threshold": -3.5, "comparison": "<"},
        ]
        self.assertEqual(auditObservabilityReadiness(service), [])

    def test_unknown_comparison(self) -> None:
        service = ready_service()
        service["alerts"] = [{"metric": "errors", "threshold": 1, "comparison": "=="}]
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(rules(gaps), [INVALID_ALERT_THRESHOLD])
        self.assertEqual(gaps[0].message, "alerts[0].comparison must be one of >, >=, <, <=")

    def test_duplicate_alert_is_a_warning(self) -> None:
        service = ready_service()
        service["alerts"] = [
            {"metric": "errors", "threshold": 1},
            {"metric": " errors ", "threshold": 5, "comparison": ">"},
            {"metric": "errors", "threshold": 0, "comparison": "<"},
        ]
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(rules(gaps), [DUPLICATE_ALERT])
        self.assertEqual(gaps[0].field, "alerts[1]")
        self.assertEqual(gaps[0].severity, "warning")
        self.assertEqual(gaps[0].message, "alerts[1] repeats the > alert on metric 'errors'")

    def test_gaps_keep_manifest_order_past_ten_alerts(self) -> None:
        service = ready_service()
        service["alerts"] = [{"metric": f"m{index}"} for index in range(12)]
        gaps = auditObservabilityReadiness(service)
        self.assertEqual(fields(gaps), [f"alerts[{index}].threshold" for index in range(12)])


class TestOrderingAndOutput(unittest.TestCase):
    def test_gaps_sorted_by_service_then_rule(self) -> None:
        zeta = ready_service("zeta")
        zeta["alerts"] = []
        alpha = {"name": "alpha", "alerts": [{"metric": "x", "threshold": 1, "comparison": "=="}]}
        gaps = auditObservabilityReadiness({"services": [zeta, alpha]})
        self.assertEqual(
            [(gap.service, gap.rule) for gap in gaps],
            [
                ("alpha", MISSING_METRICS_ENDPOINT),
                ("alpha", MISSING_HEALTH_PROBE),
                ("alpha", INVALID_ALERT_THRESHOLD),
                ("zeta", MISSING_ALERT_THRESHOLDS),
            ],
        )

    def test_result_is_independent_of_service_order(self) -> None:
        first = {"name": "a"}
        second = {"name": "b", "metrics": {"path": "x"}}
        forward = auditObservabilityReadiness({"services": [first, second]})
        backward = auditObservabilityReadiness({"services": [second, first]})
        self.assertEqual(forward, backward)

    def test_repeated_runs_are_identical(self) -> None:
        manifest = {"services": [{"name": "a", "health": {"path": ""}}, ready_service()]}
        self.assertEqual(auditObservabilityReadiness(manifest), auditObservabilityReadiness(manifest))

    def test_gap_is_frozen_and_serialisable(self) -> None:
        gap = auditObservabilityReadiness({"name": "api"})[0]
        with self.assertRaises(FrozenInstanceError):
            gap.rule = "other"  # type: ignore[misc]
        self.assertEqual(
            gap.to_dict(),
            {
                "service": "api",
                "rule": MISSING_METRICS_ENDPOINT,
                "field": "metrics",
                "severity": "error",
                "message": "metrics is not declared",
            },
        )
        json.dumps([g.to_dict() for g in auditObservabilityReadiness({"name": "api"})])


class TestStructuralErrors(unittest.TestCase):
    def test_manifest_must_be_mapping(self) -> None:
        for manifest in (None, [], "api", 3):
            with self.subTest(manifest=manifest), self.assertRaisesRegex(TypeError, "manifest must be a mapping"):
                auditObservabilityReadiness(manifest)  # type: ignore[arg-type]

    def test_services_must_be_list(self) -> None:
        for services in (None, {"api": {}}, "api"):
            with self.subTest(services=services), self.assertRaisesRegex(TypeError, "services must be a list"):
                auditObservabilityReadiness({"services": services})

    def test_service_entry_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, r"services\[1\] must be a mapping"):
            auditObservabilityReadiness({"services": [ready_service(), "worker"]})


if __name__ == "__main__":
    unittest.main()
