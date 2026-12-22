import unittest

from repo_ready.pg_ddl_connection_pool_sizer import (
    LIMIT_MEMORY,
    LIMIT_UPSTREAM,
    PoolBounds,
    size_connection_pool,
)


class TestSizeConnectionPool(unittest.TestCase):
    def test_upstream_ceiling_limits_pool(self) -> None:
        bounds = size_connection_pool(
            worker_count=4,
            memory_budget_mb=1000,
            per_connection_mb=10,
            upstream_max_connections=50,
            min_idle=2,
        )
        self.assertEqual(
            bounds,
            PoolBounds(
                min_size=2,
                max_size=12,
                worker_count=4,
                total_max=48,
                memory_ceiling=100,
                upstream_ceiling=50,
                limiting_factor=LIMIT_UPSTREAM,
            ),
        )

    def test_memory_ceiling_limits_pool(self) -> None:
        bounds = size_connection_pool(3, 256, 8.5, 100)
        self.assertEqual(bounds.memory_ceiling, 30)
        self.assertEqual(bounds.limiting_factor, LIMIT_MEMORY)
        self.assertEqual(bounds.max_size, 10)
        self.assertEqual(bounds.total_max, 30)
        self.assertEqual(bounds.min_size, 1)

    def test_tie_reports_upstream(self) -> None:
        bounds = size_connection_pool(2, 100, 5, 20)
        self.assertEqual(bounds.memory_ceiling, 20)
        self.assertEqual(bounds.limiting_factor, LIMIT_UPSTREAM)
        self.assertEqual(bounds.max_size, 10)

    def test_total_never_exceeds_either_ceiling(self) -> None:
        for workers in range(1, 8):
            for upstream in (7, 31, 100):
                bounds = size_connection_pool(workers, 300, 4, upstream)
                self.assertLessEqual(bounds.total_max, bounds.memory_ceiling)
                self.assertLessEqual(bounds.total_max, upstream)
                self.assertGreaterEqual(bounds.max_size, 1)
                self.assertLessEqual(bounds.min_size, bounds.max_size)

    def test_min_idle_clamped_to_max(self) -> None:
        bounds = size_connection_pool(5, 1000, 1, 10, min_idle=8)
        self.assertEqual(bounds.max_size, 2)
        self.assertEqual(bounds.min_size, 2)

    def test_zero_min_idle_allowed(self) -> None:
        self.assertEqual(size_connection_pool(1, 10, 1, 10, min_idle=0).min_size, 0)

    def test_exactly_one_connection_per_worker(self) -> None:
        bounds = size_connection_pool(8, 1000, 1, 8)
        self.assertEqual((bounds.min_size, bounds.max_size, bounds.total_max), (1, 1, 8))

    def test_ceiling_below_worker_count_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "upstream ceiling of 3"):
            size_connection_pool(4, 1000, 1, 3)
        with self.assertRaisesRegex(ValueError, "memory ceiling of 0"):
            size_connection_pool(1, 5, 10, 100)

    def test_deterministic(self) -> None:
        args = (6, 512.0, 3.25, 90)
        self.assertEqual(size_connection_pool(*args), size_connection_pool(*args))

    def test_invalid_types_raise_type_error(self) -> None:
        cases = [
            {"worker_count": 2.0},
            {"worker_count": True},
            {"memory_budget_mb": "100"},
            {"memory_budget_mb": False},
            {"per_connection_mb": None},
            {"upstream_max_connections": 10.0},
            {"min_idle": "1"},
        ]
        for override in cases:
            kwargs = {
                "worker_count": 2,
                "memory_budget_mb": 100,
                "per_connection_mb": 1,
                "upstream_max_connections": 10,
                **override,
            }
            with self.subTest(override=override), self.assertRaises(TypeError):
                size_connection_pool(**kwargs)

    def test_out_of_range_values_raise_value_error(self) -> None:
        cases = [
            {"worker_count": 0},
            {"worker_count": -1},
            {"memory_budget_mb": 0},
            {"memory_budget_mb": -5.0},
            {"memory_budget_mb": float("inf")},
            {"memory_budget_mb": float("nan")},
            {"per_connection_mb": 0},
            {"per_connection_mb": float("inf")},
            {"upstream_max_connections": 0},
            {"min_idle": -1},
        ]
        for override in cases:
            kwargs = {
                "worker_count": 2,
                "memory_budget_mb": 100,
                "per_connection_mb": 1,
                "upstream_max_connections": 10,
                **override,
            }
            with self.subTest(override=override), self.assertRaises(ValueError):
                size_connection_pool(**kwargs)

    def test_bounds_are_frozen(self) -> None:
        bounds = size_connection_pool(1, 10, 1, 10)
        with self.assertRaises(AttributeError):
            bounds.max_size = 99  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
