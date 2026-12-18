import unittest
from types import MappingProxyType

from repo_ready.test_timing_audit import SLOWEST_LIMIT, analyze_test_durations


class TestAnalyzeTestDurations(unittest.TestCase):
    def test_empty_map_is_ok(self) -> None:
        self.assertEqual(
            analyze_test_durations({}),
            {
                "test_count": 0,
                "total_s": 0.0,
                "p95_s": 0.0,
                "slowest": [],
                "slow_tests": [],
                "slow_threshold_s": 5.0,
                "total_budget_s": 60.0,
                "within_budget": True,
                "over_budget_s": 0.0,
                "ok": True,
            },
        )

    def test_fast_suite_within_budget(self) -> None:
        result = analyze_test_durations({"t::a": 0.5, "t::b": 1.5, "t::c": 1})
        self.assertEqual(result["test_count"], 3)
        self.assertEqual(result["total_s"], 3.0)
        self.assertEqual(
            result["slowest"],
            [
                {"name": "t::b", "duration_s": 1.5},
                {"name": "t::c", "duration_s": 1.0},
                {"name": "t::a", "duration_s": 0.5},
            ],
        )
        self.assertEqual(result["slow_tests"], [])
        self.assertTrue(result["within_budget"])
        self.assertTrue(result["ok"])

    def test_single_test_p95_is_its_duration(self) -> None:
        self.assertEqual(analyze_test_durations({"only": 2.5})["p95_s"], 2.5)

    def test_p95_interpolates(self) -> None:
        durations = {f"t{i:02d}": float(i) for i in range(1, 21)}
        # position = 19 * 0.95 = 18.05 -> 19 + 0.05 * (20 - 19)
        self.assertAlmostEqual(analyze_test_durations(durations)["p95_s"], 19.05)

    def test_slow_tests_flagged_strictly_above_threshold(self) -> None:
        result = analyze_test_durations(
            {"at": 5.0, "above": 5.01, "way_above": 9.0, "fast": 0.1}
        )
        self.assertEqual(
            result["slow_tests"],
            [
                {"name": "way_above", "duration_s": 9.0},
                {"name": "above", "duration_s": 5.01},
            ],
        )
        self.assertTrue(result["within_budget"])
        self.assertFalse(result["ok"])

    def test_custom_slow_threshold(self) -> None:
        result = analyze_test_durations({"a": 0.3, "b": 0.1}, slow_threshold_s=0.2)
        self.assertEqual(result["slow_threshold_s"], 0.2)
        self.assertEqual(result["slow_tests"], [{"name": "a", "duration_s": 0.3}])

    def test_over_budget(self) -> None:
        result = analyze_test_durations(
            {"a": 4.0, "b": 4.0, "c": 4.0}, total_budget_s=10
        )
        self.assertEqual(result["total_budget_s"], 10.0)
        self.assertFalse(result["within_budget"])
        self.assertEqual(result["over_budget_s"], 2.0)
        self.assertEqual(result["slow_tests"], [])
        self.assertFalse(result["ok"])

    def test_exactly_at_budget_is_within(self) -> None:
        result = analyze_test_durations({"a": 3.0, "b": 2.0}, total_budget_s=5.0)
        self.assertTrue(result["within_budget"])
        self.assertEqual(result["over_budget_s"], 0.0)
        self.assertTrue(result["ok"])

    def test_zero_budget_and_threshold(self) -> None:
        result = analyze_test_durations(
            {"zero": 0.0}, slow_threshold_s=0, total_budget_s=0
        )
        self.assertEqual(result["slow_tests"], [])
        self.assertTrue(result["ok"])

    def test_ties_broken_by_name(self) -> None:
        result = analyze_test_durations({"b": 1.0, "c": 2.0, "a": 1.0})
        self.assertEqual([e["name"] for e in result["slowest"]], ["c", "a", "b"])

    def test_slowest_is_capped(self) -> None:
        durations = {f"t{i:02d}": float(i) for i in range(SLOWEST_LIMIT + 5)}
        result = analyze_test_durations(durations, slow_threshold_s=100.0, total_budget_s=1000.0)
        self.assertEqual(len(result["slowest"]), SLOWEST_LIMIT)
        self.assertEqual(result["slowest"][0], {"name": "t14", "duration_s": 14.0})
        self.assertEqual(result["slowest"][-1], {"name": "t05", "duration_s": 5.0})
        self.assertEqual(result["test_count"], SLOWEST_LIMIT + 5)

    def test_slow_tests_not_capped(self) -> None:
        durations = {f"t{i:02d}": 10.0 for i in range(SLOWEST_LIMIT + 2)}
        result = analyze_test_durations(durations, total_budget_s=1000.0)
        self.assertEqual(len(result["slow_tests"]), SLOWEST_LIMIT + 2)

    def test_total_uses_exact_summation(self) -> None:
        result = analyze_test_durations({f"t{i}": 0.1 for i in range(10)})
        self.assertEqual(result["total_s"], 1.0)

    def test_accepts_any_mapping_and_does_not_mutate(self) -> None:
        source = {"a": 1, "b": 2}
        result = analyze_test_durations(MappingProxyType(source))
        self.assertEqual(result["total_s"], 3.0)
        self.assertIsInstance(result["slowest"][0]["duration_s"], float)
        self.assertEqual(source, {"a": 1, "b": 2})

    def test_deterministic(self) -> None:
        durations = {"x": 1.0, "y": 6.0, "z": 3.0}
        self.assertEqual(
            analyze_test_durations(durations),
            analyze_test_durations(dict(reversed(list(durations.items())))),
        )

    def test_rejects_non_mapping(self) -> None:
        for bad in ([("a", 1.0)], None, "a"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze_test_durations(bad)  # type: ignore[arg-type]

    def test_rejects_bad_names(self) -> None:
        for bad in ({"": 1.0}, {1: 1.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze_test_durations(bad)  # type: ignore[arg-type]

    def test_rejects_bad_durations(self) -> None:
        for bad in (-0.1, float("nan"), float("inf"), True, "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze_test_durations({"a": bad})  # type: ignore[dict-item]

    def test_rejects_bad_limits(self) -> None:
        for bad in (-1, float("nan"), float("inf"), False, "5"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    analyze_test_durations({}, slow_threshold_s=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    analyze_test_durations({}, total_budget_s=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
