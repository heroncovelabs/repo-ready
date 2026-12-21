import json
import unittest

from repo_ready.bot_bridge_bridge_health_reporter import (
    build_health_report,
    percentile,
    render_json,
)

UP = [{"name": "a", "connected": True}]


class PercentileTest(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIsNone(percentile([], 50))

    def test_nearest_rank(self) -> None:
        data = list(range(1, 101))
        self.assertEqual(percentile(data, 50), 50)
        self.assertEqual(percentile(data, 90), 90)
        self.assertEqual(percentile(data, 100), 100)
        self.assertEqual(percentile(data, 0), 1)

    def test_unsorted_input(self) -> None:
        self.assertEqual(percentile([5, 1, 3], 50), 3)

    def test_bad_pct(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1], 101)


class ReportTest(unittest.TestCase):
    def test_empty_is_unknown(self) -> None:
        r = build_health_report()
        self.assertEqual(r["status"], "unknown")
        self.assertIsNone(r["latency_ms"]["p50"])
        self.assertEqual(r["jobs"]["recent"], [])

    def test_healthy(self) -> None:
        r = build_health_report(
            UP, [10, 20, 30], [{"id": "j1", "status": "graded", "finished_at": 1}]
        )
        self.assertEqual(r["status"], "healthy")
        self.assertEqual(r["jobs"]["counts"], {"Graded": 1})
        self.assertEqual(
            r["latency_ms"], {"count": 3, "p50": 20.0, "p90": 30.0, "p99": 30.0}
        )

    def test_disconnected_degrades(self) -> None:
        r = build_health_report(
            [{"name": "b", "connected": False}, {"name": "a", "connected": True}]
        )
        self.assertEqual(r["status"], "degraded")
        self.assertEqual(r["connectivity"]["disconnected"], ["b"])
        self.assertEqual(r["connectivity"]["connected"], 1)

    def test_last_sample_wins(self) -> None:
        r = build_health_report(
            [{"name": "a", "connected": False}, {"name": "a", "connected": True}]
        )
        self.assertTrue(r["connectivity"]["ok"])

    def test_failed_job_degrades(self) -> None:
        r = build_health_report(
            UP, jobs=[{"id": "j", "status": "failed", "finished_at": 2}]
        )
        self.assertEqual(r["status"], "degraded")

    def test_non_terminal_jobs_ignored(self) -> None:
        r = build_health_report(jobs=[{"id": "j", "status": "running"}])
        self.assertEqual(r["jobs"]["recent"], [])

    def test_recent_limit_and_order(self) -> None:
        jobs = [
            {"id": "b", "status": "Graded", "finished_at": 5},
            {"id": "a", "status": "Graded", "finished_at": 5},
            {"id": "c", "status": "failed", "finished_at": 9},
            {"id": "d", "status": "Graded", "finished_at": 1},
        ]
        r = build_health_report(jobs=jobs, recent_limit=3)
        self.assertEqual([j["id"] for j in r["jobs"]["recent"]], ["c", "a", "b"])
        self.assertEqual(r["jobs"]["counts"], {"Graded": 2, "failed": 1})

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            build_health_report(latencies_ms=[-1])
        with self.assertRaises(TypeError):
            build_health_report(latencies_ms=["x"])
        with self.assertRaises(ValueError):
            build_health_report([{"connected": True}])
        with self.assertRaises(ValueError):
            build_health_report(jobs=[{"status": "Graded"}])
        with self.assertRaises(ValueError):
            build_health_report(recent_limit=-1)

    def test_render_deterministic_compact(self) -> None:
        r = build_health_report(UP, [1])
        text = render_json(r)
        self.assertNotIn(" ", text)
        self.assertEqual(text, render_json(build_health_report(UP, [1])))
        self.assertEqual(json.loads(text), r)


if __name__ == "__main__":
    unittest.main()
