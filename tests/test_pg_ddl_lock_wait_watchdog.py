import unittest

from repo_ready.pg_ddl_lock_wait_watchdog import (
    LOCK_MODES,
    SEVERITIES,
    WRITE_BLOCKING_MODES,
    LockConvoy,
    LockWaitSample,
    detectLockConvoys,
    parseLockWaitSamples,
    renderConvoyReport,
)


def sample(ts: object, waiters: object, mode: object = "AccessExclusiveLock", relation: object = "orders", **extra: object) -> dict:
    return {"ts": ts, "relation": relation, "mode": mode, "waiters": waiters, **extra}


def series(waiters: list[int], mode: str = "AccessExclusiveLock", relation: str = "orders", step: float = 10.0) -> list[dict]:
    return [sample(index * step, count, mode, relation) for index, count in enumerate(waiters)]


class TestConstants(unittest.TestCase):
    def test_write_blocking_modes_are_known_modes(self) -> None:
        self.assertTrue(WRITE_BLOCKING_MODES <= set(LOCK_MODES))
        self.assertNotIn("RowExclusiveLock", WRITE_BLOCKING_MODES)
        self.assertIn("AccessExclusiveLock", WRITE_BLOCKING_MODES)

    def test_severity_order(self) -> None:
        self.assertEqual(SEVERITIES, ("saturated", "critical", "warning"))


class TestDetection(unittest.TestCase):
    def test_empty_samples(self) -> None:
        self.assertEqual(detectLockConvoys([], capacity=100), [])

    def test_growing_queue_is_warning(self) -> None:
        convoys = detectLockConvoys(series([2, 4, 6]), capacity=100)
        self.assertEqual(len(convoys), 1)
        convoy = convoys[0]
        self.assertIsInstance(convoy, LockConvoy)
        self.assertEqual(convoy.severity, "warning")
        self.assertEqual(convoy.relation, "orders")
        self.assertEqual(convoy.mode, "AccessExclusiveLock")
        self.assertEqual((convoy.start_ts, convoy.end_ts, convoy.samples), (0.0, 20.0, 3))
        self.assertEqual((convoy.first_waiters, convoy.peak_waiters, convoy.last_waiters), (2, 6, 6))
        self.assertAlmostEqual(convoy.growth_per_s, 0.2)
        self.assertAlmostEqual(convoy.eta_s, 470.0)
        self.assertIn("orders", convoy.message)
        self.assertIn("~470.0s to saturation", convoy.message)

    def test_short_eta_is_critical(self) -> None:
        convoys = detectLockConvoys(series([10, 20, 30]), capacity=50, horizon_s=60.0)
        self.assertEqual(convoys[0].severity, "critical")
        self.assertAlmostEqual(convoys[0].eta_s, 20.0)

    def test_peak_above_critical_ratio_is_critical_even_if_flat(self) -> None:
        convoys = detectLockConvoys(series([40, 41, 40]), capacity=50, critical_ratio=0.8)
        self.assertEqual(convoys[0].severity, "critical")
        self.assertIsNone(convoys[0].eta_s)
        self.assertIn("not growing", convoys[0].message)

    def test_saturated(self) -> None:
        convoys = detectLockConvoys(series([10, 30, 50]), capacity=50)
        self.assertEqual(convoys[0].severity, "saturated")
        self.assertEqual(convoys[0].eta_s, 0.0)
        self.assertIn("already saturated", convoys[0].message)

    def test_flat_or_shrinking_queue_below_critical_is_ignored(self) -> None:
        self.assertEqual(detectLockConvoys(series([5, 5, 5]), capacity=100), [])
        self.assertEqual(detectLockConvoys(series([9, 6, 3]), capacity=100), [])

    def test_non_blocking_modes_are_ignored(self) -> None:
        for mode in ("AccessShareLock", "RowShareLock", "RowExclusiveLock", "ShareUpdateExclusiveLock"):
            with self.subTest(mode=mode):
                self.assertEqual(detectLockConvoys(series([2, 4, 6], mode=mode), capacity=100), [])

    def test_every_write_blocking_mode_is_detected(self) -> None:
        for mode in sorted(WRITE_BLOCKING_MODES):
            with self.subTest(mode=mode):
                self.assertEqual(detectLockConvoys(series([2, 4, 6], mode=mode), capacity=100)[0].mode, mode)

    def test_strongest_mode_in_streak_is_reported(self) -> None:
        samples = [
            sample(0, 2, "ShareLock"),
            sample(10, 4, "AccessExclusiveLock"),
            sample(20, 6, "ExclusiveLock"),
        ]
        self.assertEqual(detectLockConvoys(samples, capacity=100)[0].mode, "AccessExclusiveLock")

    def test_streak_shorter_than_min_samples_is_ignored(self) -> None:
        self.assertEqual(detectLockConvoys(series([2, 6]), capacity=100), [])
        self.assertEqual(len(detectLockConvoys(series([2, 6]), capacity=100, min_samples=2)), 1)

    def test_waiters_below_min_waiters_break_streak(self) -> None:
        self.assertEqual(detectLockConvoys(series([2, 4, 1, 6, 8]), capacity=100), [])
        convoys = detectLockConvoys(series([2, 4, 1, 6, 8, 10]), capacity=100)
        self.assertEqual([(c.start_ts, c.end_ts) for c in convoys], [(30.0, 50.0)])

    def test_non_blocking_sample_breaks_streak(self) -> None:
        samples = series([2, 4, 6, 8])
        samples[2]["mode"] = "RowExclusiveLock"
        self.assertEqual(detectLockConvoys(samples, capacity=100), [])

    def test_samples_are_ordered_by_ts(self) -> None:
        samples = list(reversed(series([2, 4, 6])))
        convoy = detectLockConvoys(samples, capacity=100)[0]
        self.assertEqual((convoy.first_waiters, convoy.last_waiters), (2, 6))

    def test_relations_are_tracked_independently(self) -> None:
        samples = [
            sample(0, 2, relation="orders"),
            sample(0, 2, relation="invoices"),
            sample(10, 4, relation="orders"),
            sample(10, 4, relation="invoices"),
            sample(20, 6, relation="orders"),
        ]
        convoys = detectLockConvoys(samples, capacity=100)
        self.assertEqual([c.relation for c in convoys], ["orders"])

    def test_sorted_by_severity_then_relation(self) -> None:
        samples = (
            series([2, 4, 6], relation="b_warn")
            + series([2, 4, 6], relation="a_warn")
            + series([10, 30, 50], relation="z_sat")
        )
        convoys = detectLockConvoys(samples, capacity=50, horizon_s=1.0)
        self.assertEqual([(c.severity, c.relation) for c in convoys], [
            ("saturated", "z_sat"),
            ("warning", "a_warn"),
            ("warning", "b_warn"),
        ])

    def test_max_wait_ms(self) -> None:
        samples = [sample(0, 2, wait_ms=100), sample(10, 4, wait_ms=900.5), sample(20, 6)]
        self.assertEqual(detectLockConvoys(samples, capacity=100)[0].max_wait_ms, 900.5)

    def test_deterministic_and_input_not_mutated(self) -> None:
        samples = series([2, 4, 6]) + series([3, 5, 7], relation="invoices")
        snapshot = [dict(item) for item in samples]
        first = [c.to_dict() for c in detectLockConvoys(samples, capacity=100)]
        second = [c.to_dict() for c in detectLockConvoys(samples, capacity=100)]
        self.assertEqual(first, second)
        self.assertEqual(samples, snapshot)

    def test_relation_is_stripped(self) -> None:
        samples = [sample(0, 2, relation=" orders "), sample(10, 4), sample(20, 6)]
        self.assertEqual(detectLockConvoys(samples, capacity=100)[0].samples, 3)


class TestParsing(unittest.TestCase):
    def test_parse_valid_sample(self) -> None:
        parsed = parseLockWaitSamples([sample(1, 3, wait_ms=5)])
        self.assertEqual(parsed, [LockWaitSample(0, 1.0, "orders", "AccessExclusiveLock", 3, 5.0)])

    def test_invalid_samples(self) -> None:
        cases = {
            "not a mapping": ["oops"],
            "negative ts": [sample(-1, 2)],
            "nan ts": [sample(float("nan"), 2)],
            "bool ts": [sample(True, 2)],
            "missing ts": [{"relation": "orders", "mode": "ShareLock", "waiters": 1}],
            "blank relation": [sample(0, 2, relation="  ")],
            "non-string relation": [sample(0, 2, relation=7)],
            "unknown mode": [sample(0, 2, mode="WriteLock")],
            "lowercase mode": [sample(0, 2, mode="accessexclusivelock")],
            "negative waiters": [sample(0, -1)],
            "float waiters": [sample(0, 2.5)],
            "bool waiters": [sample(0, True)],
            "negative wait_ms": [sample(0, 2, wait_ms=-1)],
            "inf wait_ms": [sample(0, 2, wait_ms=float("inf"))],
            "duplicate ts": [sample(0, 2), sample(0, 3)],
        }
        for name, samples in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    detectLockConvoys(samples, capacity=100)

    def test_error_names_sample_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "sample 1: 'waiters'"):
            parseLockWaitSamples([sample(0, 2), sample(10, "many")])

    def test_samples_must_be_sequence(self) -> None:
        for bad in ("orders", b"orders", None, {"ts": 0}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parseLockWaitSamples(bad)  # type: ignore[arg-type]

    def test_same_ts_on_different_relations_is_allowed(self) -> None:
        parsed = parseLockWaitSamples([sample(0, 2), sample(0, 2, relation="invoices")])
        self.assertEqual(len(parsed), 2)


class TestParameters(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        cases = {
            "zero capacity": {"capacity": 0},
            "bool capacity": {"capacity": True},
            "float capacity": {"capacity": 10.0},
            "zero min_waiters": {"capacity": 10, "min_waiters": 0},
            "min_samples of one": {"capacity": 10, "min_samples": 1},
            "zero critical_ratio": {"capacity": 10, "critical_ratio": 0},
            "critical_ratio above one": {"capacity": 10, "critical_ratio": 1.5},
            "zero horizon": {"capacity": 10, "horizon_s": 0},
            "nan horizon": {"capacity": 10, "horizon_s": float("nan")},
        }
        for name, kwargs in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    detectLockConvoys([], **kwargs)  # type: ignore[arg-type]


class TestReport(unittest.TestCase):
    def test_empty_report(self) -> None:
        report = renderConvoyReport([])
        self.assertIn("No write-lock convoys detected.", report)
        self.assertTrue(report.rstrip().endswith("-- The Ormas team"))

    def test_report_rows(self) -> None:
        convoys = detectLockConvoys(series([2, 4, 6]) + series([40, 41, 40], relation="invoices"), capacity=50)
        report = renderConvoyReport(convoys)
        self.assertIn("| critical | invoices | AccessExclusiveLock | 40 -> 40 (peak 41) | - |", report)
        self.assertIn("| warning | orders | AccessExclusiveLock | 2 -> 6 (peak 6) | 220.0 |", report)
        self.assertLess(report.index("invoices"), report.index("| warning | orders"))
        self.assertTrue(report.rstrip().endswith("-- The Ormas team"))


if __name__ == "__main__":
    unittest.main()
