import unittest

from repo_ready.bt_subnet_autoscaler_warm_pool_planner import (
    NONE,
    SCALE_DOWN,
    SCALE_UP,
    plan_pools,
    plan_warm_pool,
)


class TestPlanner(unittest.TestCase):
    def test_scale_up_for_queue(self) -> None:
        p = plan_warm_pool(10, 2, 1, 60)
        self.assertEqual((p.action, p.count, p.target_hosts), (SCALE_UP, 8, 10))

    def test_scale_up_to_floor(self) -> None:
        p = plan_warm_pool(0, 1, 3, 60)
        self.assertEqual((p.action, p.count), (SCALE_UP, 2))

    def test_jobs_per_host_and_cap(self) -> None:
        self.assertEqual(plan_warm_pool(9, 0, 0, 60, jobs_per_host=4).count, 3)
        self.assertEqual(plan_warm_pool(100, 0, 1, 60, max_hosts=5).count, 5)

    def test_scale_down_idle_order(self) -> None:
        idle = {"b": 100, "a": 100, "c": 500, "d": 10}
        p = plan_warm_pool(0, 4, 1, 60, idle)
        self.assertEqual(p.action, SCALE_DOWN)
        self.assertEqual(p.retire, ("c", "a", "b"))
        self.assertEqual(p.target_hosts, 1)

    def test_floor_respected(self) -> None:
        p = plan_warm_pool(0, 2, 2, 60, {"a": 999, "b": 999})
        self.assertEqual((p.action, p.count), (NONE, 0))

    def test_queue_blocks_scale_down(self) -> None:
        p = plan_warm_pool(2, 2, 0, 60, {"a": 999, "b": 999})
        self.assertEqual(p.action, NONE)

    def test_window_boundary(self) -> None:
        self.assertEqual(plan_warm_pool(0, 1, 0, 60, {"a": 60}).retire, ("a",))
        self.assertEqual(plan_warm_pool(0, 1, 0, 60, {"a": 59}).action, NONE)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            plan_warm_pool(-1, 0, 0, 0)
        with self.assertRaises(TypeError):
            plan_warm_pool(True, 0, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            plan_warm_pool(0, 0, 0, 0, jobs_per_host=0)
        with self.assertRaises(ValueError):
            plan_warm_pool(0, 0, 3, 0, max_hosts=2)
        with self.assertRaises(ValueError):
            plan_warm_pool(0, 1, 0, 0, {"a": 1, "b": 1})
        with self.assertRaises(ValueError):
            plan_warm_pool(0, 1, 0, 0, {"a": -1})

    def test_plan_pools(self) -> None:
        res = plan_pools(
            [
                {
                    "name": "public repo",
                    "queue_depth": 3,
                    "hot_hosts": 0,
                    "min_hot": 1,
                    "idle_window_s": 30,
                },
                {
                    "name": "private repo",
                    "queue_depth": 0,
                    "hot_hosts": 1,
                    "min_hot": 0,
                    "idle_window_s": 30,
                    "idle_seconds": {"x": 31},
                },
            ]
        )
        self.assertEqual(list(res), ["private repo", "public repo"])
        self.assertEqual(res["public repo"].action, SCALE_UP)
        self.assertEqual(res["private repo"].retire, ("x",))
        with self.assertRaises(ValueError):
            plan_pools([{"name": ""}])
        dup = {
            "name": "a",
            "queue_depth": 0,
            "hot_hosts": 0,
            "min_hot": 0,
            "idle_window_s": 0,
        }
        with self.assertRaises(ValueError):
            plan_pools([dup, dup])


if __name__ == "__main__":
    unittest.main()
