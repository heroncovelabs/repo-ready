import unittest

from repo_ready.cockpit_telemetry_rollup import build_health_rollup


def _lat(p95: object = 100.0) -> dict:
    return {"p95_ms": p95}


def _spend(spent: object = 10.0, budget: object = 100.0) -> dict:
    return {"spent": spent, "budget": budget}


class TestHealthy(unittest.TestCase):
    def test_low_latency_and_low_utilization_is_healthy(self) -> None:
        result = build_health_rollup(_lat(250), _spend(50, 100))
        self.assertEqual(
            result,
            {"status": "healthy", "p95_ms": 250.0, "utilization_pct": 50.0, "notes": []},
        )

    def test_just_below_warning_thresholds_is_healthy(self) -> None:
        result = build_health_rollup(_lat(4999.9), _spend(79.99, 100))
        self.assertEqual(result["status"], "healthy")
        self.assertEqual(result["notes"], [])

    def test_zero_spend_is_healthy(self) -> None:
        result = build_health_rollup(_lat(0), _spend(0, 100))
        self.assertEqual(result["status"], "healthy")
        self.assertEqual(result["utilization_pct"], 0.0)


class TestWarning(unittest.TestCase):
    def test_utilization_at_80_percent_is_warning(self) -> None:
        result = build_health_rollup(_lat(100), _spend(80, 100))
        self.assertEqual(result["status"], "warning")
        self.assertEqual(result["utilization_pct"], 80.0)
        self.assertEqual(len(result["notes"]), 1)
        self.assertIn("80", result["notes"][0])

    def test_p95_at_5000_ms_is_warning(self) -> None:
        result = build_health_rollup(_lat(5000), _spend(10, 100))
        self.assertEqual(result["status"], "warning")
        self.assertEqual(result["p95_ms"], 5000.0)
        self.assertEqual(len(result["notes"]), 1)
        self.assertIn("5000", result["notes"][0])

    def test_warning_from_both_triggers_lists_both_notes(self) -> None:
        result = build_health_rollup(_lat(6000), _spend(85, 100))
        self.assertEqual(result["status"], "warning")
        self.assertEqual(len(result["notes"]), 2)


class TestCritical(unittest.TestCase):
    def test_utilization_at_100_percent_is_critical(self) -> None:
        result = build_health_rollup(_lat(100), _spend(100, 100))
        self.assertEqual(result["status"], "critical")
        self.assertEqual(result["utilization_pct"], 100.0)
        self.assertEqual(len(result["notes"]), 1)

    def test_over_budget_is_critical_even_with_high_latency(self) -> None:
        result = build_health_rollup(_lat(9000), _spend(150, 100))
        self.assertEqual(result["status"], "critical")
        self.assertEqual(result["utilization_pct"], 150.0)
        self.assertEqual(len(result["notes"]), 2)

    def test_just_below_100_percent_is_warning_not_critical(self) -> None:
        result = build_health_rollup(_lat(100), _spend(99.99, 100))
        self.assertEqual(result["status"], "warning")

    def test_rounding_does_not_promote_to_critical(self) -> None:
        result = build_health_rollup(_lat(100), _spend(99.996, 100))
        self.assertEqual(result["status"], "warning")
        self.assertEqual(result["utilization_pct"], 100.0)


class TestMalformedInput(unittest.TestCase):
    def test_latency_must_be_dict(self) -> None:
        with self.assertRaises(TypeError):
            build_health_rollup([("p95_ms", 1)], _spend())

    def test_spend_must_be_dict(self) -> None:
        with self.assertRaises(TypeError):
            build_health_rollup(_lat(), None)

    def test_missing_p95_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup({}, _spend())

    def test_missing_spent_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(), {"budget": 100})

    def test_missing_budget_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(), {"spent": 10})

    def test_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_health_rollup(_lat("100"), _spend())

    def test_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_health_rollup(_lat(True), _spend())

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(float("nan")), _spend())

    def test_infinite_spend_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(), _spend(float("inf"), 100))

    def test_negative_p95_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(-1), _spend())

    def test_negative_spent_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(), _spend(-1, 100))

    def test_zero_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(), _spend(10, 0))

    def test_negative_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_health_rollup(_lat(), _spend(10, -5))


if __name__ == "__main__":
    unittest.main()
