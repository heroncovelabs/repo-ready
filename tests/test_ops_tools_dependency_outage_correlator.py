import unittest

from repo_ready.ops_tools_dependency_outage_correlator import (
    LOCAL_FAULT,
    SIGNATURE,
    UPSTREAM_OUTAGE,
    CorrelationReport,
    EndpointError,
    correlate_errors,
    render_markdown,
)

DEPENDENCIES = {
    "/checkout": ["payments-db", "auth-service"],
    "/orders": ["payments-db", "inventory-cache"],
    "/refunds": ["payments-db"],
    "/profile": ["auth-service"],
    "/search": ["search-index"],
}


def err(endpoint: str, timestamp: float) -> EndpointError:
    return EndpointError(endpoint=endpoint, timestamp=timestamp)


class TestCorrelation(unittest.TestCase):
    def test_shared_dependency_is_upstream_outage(self) -> None:
        report = correlate_errors(
            [err("/checkout", 100), err("/orders", 105), err("/refunds", 110)],
            DEPENDENCIES,
        )
        self.assertEqual(len(report.incidents), 1)
        incident = report.incidents[0]
        self.assertEqual(incident.classification, UPSTREAM_OUTAGE)
        self.assertTrue(incident.is_upstream_outage)
        self.assertEqual(incident.suspected_dependencies, ("payments-db",))
        self.assertEqual(incident.endpoints, ("/checkout", "/orders", "/refunds"))
        self.assertEqual(incident.error_count, 3)
        self.assertEqual((incident.start, incident.end), (100.0, 110.0))
        self.assertEqual(incident.share, 1.0)

    def test_single_endpoint_is_local_fault(self) -> None:
        report = correlate_errors([err("/search", 1), err("/search", 2)], DEPENDENCIES)
        incident = report.incidents[0]
        self.assertEqual(incident.classification, LOCAL_FAULT)
        self.assertEqual(incident.suspected_dependencies, ())
        self.assertEqual(incident.share, 0.0)
        self.assertEqual(incident.error_count, 2)

    def test_unrelated_endpoints_are_local_fault(self) -> None:
        report = correlate_errors([err("/search", 10), err("/refunds", 12)], DEPENDENCIES)
        self.assertEqual(report.incidents[0].classification, LOCAL_FAULT)

    def test_errors_outside_window_are_separate_incidents(self) -> None:
        report = correlate_errors(
            [err("/checkout", 0), err("/orders", 61)], DEPENDENCIES, window_s=60
        )
        self.assertEqual(len(report.incidents), 2)
        self.assertEqual(report.local_faults, report.incidents)
        self.assertEqual(report.upstream_outages, ())

    def test_window_boundary_is_inclusive(self) -> None:
        report = correlate_errors(
            [err("/checkout", 0), err("/orders", 60)], DEPENDENCIES, window_s=60
        )
        self.assertEqual(len(report.incidents), 1)
        self.assertEqual(report.incidents[0].classification, UPSTREAM_OUTAGE)

    def test_window_anchored_to_first_event(self) -> None:
        report = correlate_errors(
            [err("/checkout", 0), err("/orders", 40), err("/refunds", 80)],
            DEPENDENCIES,
            window_s=60,
        )
        self.assertEqual([i.endpoints for i in report.incidents],
                         [("/checkout", "/orders"), ("/refunds",)])

    def test_partial_share_respects_threshold(self) -> None:
        errors = [err("/checkout", 0), err("/orders", 1), err("/refunds", 2), err("/search", 3)]
        outage = correlate_errors(errors, DEPENDENCIES, min_share=0.75).incidents[0]
        self.assertEqual(outage.classification, UPSTREAM_OUTAGE)
        self.assertEqual(outage.suspected_dependencies, ("payments-db",))
        self.assertEqual(outage.share, 0.75)
        strict = correlate_errors(errors, DEPENDENCIES, min_share=1.0).incidents[0]
        self.assertEqual(strict.classification, LOCAL_FAULT)

    def test_min_endpoints_threshold(self) -> None:
        errors = [err("/checkout", 0), err("/orders", 1)]
        report = correlate_errors(errors, DEPENDENCIES, min_endpoints=3)
        self.assertEqual(report.incidents[0].classification, LOCAL_FAULT)

    def test_tied_dependencies_are_all_suspects(self) -> None:
        report = correlate_errors([err("/checkout", 0), err("/profile", 1)], {
            "/checkout": ["auth-service", "edge-proxy"],
            "/profile": ["edge-proxy", "auth-service"],
        })
        self.assertEqual(report.incidents[0].suspected_dependencies,
                         ("auth-service", "edge-proxy"))

    def test_unmapped_endpoints_have_no_dependencies(self) -> None:
        report = correlate_errors([err("/a", 0), err("/b", 1)], {})
        self.assertEqual(report.incidents[0].classification, LOCAL_FAULT)

    def test_repeated_errors_count_endpoint_once(self) -> None:
        report = correlate_errors(
            [err("/checkout", 0), err("/checkout", 1), err("/checkout", 2), err("/search", 3)],
            DEPENDENCIES,
        )
        incident = report.incidents[0]
        self.assertEqual(incident.endpoints, ("/checkout", "/search"))
        self.assertEqual(incident.error_count, 4)
        self.assertEqual(incident.classification, LOCAL_FAULT)

    def test_empty_input(self) -> None:
        self.assertEqual(correlate_errors([], DEPENDENCIES), CorrelationReport(incidents=()))

    def test_input_order_does_not_matter(self) -> None:
        errors = [err("/orders", 5), err("/search", 500), err("/checkout", 5), err("/refunds", 3)]
        forward = correlate_errors(errors, DEPENDENCIES)
        backward = correlate_errors(list(reversed(errors)), DEPENDENCIES)
        self.assertEqual(forward, backward)
        self.assertEqual(render_markdown(forward), render_markdown(backward))
        self.assertEqual(len(forward.incidents), 2)

    def test_accepts_generator_input(self) -> None:
        report = correlate_errors((err(e, 0) for e in ["/orders", "/refunds"]), DEPENDENCIES)
        self.assertEqual(report.incidents[0].classification, UPSTREAM_OUTAGE)


class TestValidation(unittest.TestCase):
    def test_rejects_bad_options(self) -> None:
        for kwargs in (
            {"window_s": 0},
            {"window_s": -1},
            {"window_s": float("inf")},
            {"window_s": float("nan")},
            {"window_s": True},
            {"window_s": "60"},
            {"min_endpoints": 1},
            {"min_endpoints": 2.0},
            {"min_endpoints": True},
            {"min_share": 0},
            {"min_share": 1.5},
            {"min_share": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                correlate_errors([], DEPENDENCIES, **kwargs)

    def test_rejects_bad_events(self) -> None:
        for events in (
            [("/checkout", 1)],
            [err("", 1)],
            [err("   ", 1)],
            [err("/checkout", -1)],
            [err("/checkout", float("nan"))],
            [err("/checkout", float("inf"))],
            [err("/checkout", True)],
            [err("/checkout", "1")],
        ):
            with self.subTest(events=events), self.assertRaises(ValueError):
                correlate_errors(events, DEPENDENCIES)

    def test_rejects_bad_dependency_map(self) -> None:
        for mapping in (
            [("/checkout", ["db"])],
            {"/checkout": "payments-db"},
            {"/checkout": 5},
            {"/checkout": [""]},
            {"": ["db"]},
        ):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                correlate_errors([], mapping)


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_incidents_with_signature(self) -> None:
        report = correlate_errors(
            [err("/checkout", 100), err("/orders", 101.5), err("/search", 900)],
            DEPENDENCIES,
        )
        text = render_markdown(report)
        self.assertIn("- Incidents: 2", text)
        self.assertIn("- Upstream outages: 1", text)
        self.assertIn("- Local faults: 1", text)
        self.assertIn(
            "| 100 | 101.5 | upstream_outage | /checkout, /orders | 2 | payments-db |", text
        )
        self.assertIn("| 900 | 900 | local_fault | /search | 1 | - |", text)
        self.assertTrue(text.rstrip().endswith(f"_{SIGNATURE}_"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_renders_empty_report(self) -> None:
        text = render_markdown(CorrelationReport(incidents=()))
        self.assertIn("No endpoint errors were reported.", text)
        self.assertNotIn("| Start |", text)


if __name__ == "__main__":
    unittest.main()
