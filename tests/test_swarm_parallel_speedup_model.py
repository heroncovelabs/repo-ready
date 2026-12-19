import json
import math
import random
import unittest

from repo_ready.swarm_parallel_speedup_model import (
    DEFAULT_WORKER_LEVELS,
    DagTask,
    SpeedupReport,
    TaskSpan,
    compare_worker_levels,
    simulate_swarm_schedule,
)


def task(task_id: str, duration: float, *deps: str) -> DagTask:
    return DagTask(task_id, duration, deps, (f"src/{task_id}.py",))


def independent(count: int, duration: float = 2.0) -> list[DagTask]:
    return [task(f"t{i:02d}", duration) for i in range(count)]


def layered_dag() -> list[DagTask]:
    # 30 core modules, 20 handlers each on one core module, 1 integration test.
    tasks = [task(f"core{i:02d}", 1 + i % 3) for i in range(30)]
    tasks += [task(f"api{i:02d}", 2, f"core{i:02d}") for i in range(20)]
    tasks.append(task("integration", 4, "api00", "api19"))
    return tasks


class TestDagTask(unittest.TestCase):
    def test_normalizes_dependencies_and_paths(self) -> None:
        t = DagTask("b", 3, ["z", "a", "z"], (" src/b.py", "docs/b.md"))
        self.assertEqual(t.depends_on, ("a", "z"))
        self.assertEqual(t.paths, ("docs/b.md", "src/b.py"))

    def test_defaults(self) -> None:
        t = DagTask("solo", 0)
        self.assertEqual((t.depends_on, t.paths), ((), ()))

    def test_rejects_invalid_values(self) -> None:
        cases = [
            (ValueError, lambda: DagTask("", 1)),
            (ValueError, lambda: DagTask("   ", 1)),
            (TypeError, lambda: DagTask("a", "1")),
            (TypeError, lambda: DagTask("a", True)),
            (ValueError, lambda: DagTask("a", -1)),
            (ValueError, lambda: DagTask("a", math.nan)),
            (ValueError, lambda: DagTask("a", math.inf)),
            (ValueError, lambda: DagTask("a", 1, ("a",))),
            (TypeError, lambda: DagTask("a", 1, "b")),
            (TypeError, lambda: DagTask("a", 1, (), "src/a.py")),
            (ValueError, lambda: DagTask("a", 1, ("",))),
            (ValueError, lambda: DagTask("a", 1, (), (None,))),
        ]
        for error, build in cases:
            with self.subTest(error=error), self.assertRaises(error):
                build()


class TestSimulateSwarmSchedule(unittest.TestCase):
    def test_empty_dag(self) -> None:
        report = simulate_swarm_schedule([], max_workers=5)
        self.assertIsInstance(report, SpeedupReport)
        self.assertEqual(report.task_count, 0)
        self.assertEqual(report.serial_time, 0.0)
        self.assertEqual(report.wall_time, 0.0)
        self.assertEqual(report.critical_path_time, 0.0)
        self.assertEqual(report.speedup, 1.0)
        self.assertAlmostEqual(report.parallel_efficiency, 0.2)
        self.assertEqual(report.critical_path, ())
        self.assertEqual(report.bottleneck_spans, ())
        self.assertEqual(report.schedule, ())

    def test_single_task(self) -> None:
        report = simulate_swarm_schedule([task("only", 7)], max_workers=10)
        self.assertEqual(report.wall_time, 7)
        self.assertEqual(report.critical_path, ("only",))
        self.assertEqual(report.schedule, (TaskSpan("only", 0, 0.0, 7.0),))
        self.assertEqual(report.speedup, 1.0)
        self.assertAlmostEqual(report.parallel_efficiency, 0.1)

    def test_independent_tasks_scale_with_workers(self) -> None:
        tasks = independent(10)
        expected = {1: (20.0, 1.0, 1.0), 5: (4.0, 5.0, 1.0), 10: (2.0, 10.0, 1.0), 25: (2.0, 10.0, 0.4)}
        for workers, (wall, speedup, efficiency) in expected.items():
            with self.subTest(workers=workers):
                report = simulate_swarm_schedule(tasks, max_workers=workers)
                self.assertEqual(report.serial_time, 20.0)
                self.assertEqual(report.critical_path_time, 2.0)
                self.assertEqual(report.wall_time, wall)
                self.assertAlmostEqual(report.speedup, speedup)
                self.assertAlmostEqual(report.parallel_efficiency, efficiency)

    def test_chain_is_bound_by_critical_path(self) -> None:
        tasks = [task("a", 1), task("b", 2, "a"), task("c", 3, "b")]
        for workers in DEFAULT_WORKER_LEVELS:
            with self.subTest(workers=workers):
                report = simulate_swarm_schedule(tasks, max_workers=workers)
                self.assertEqual(report.wall_time, 6.0)
                self.assertEqual(report.critical_path_time, 6.0)
                self.assertEqual(report.critical_path, ("a", "b", "c"))
                self.assertEqual(
                    [(s.task_id, s.start, s.finish) for s in report.bottleneck_spans],
                    [("a", 0.0, 1.0), ("b", 1.0, 3.0), ("c", 3.0, 6.0)],
                )
                self.assertEqual(report.speedup, 1.0)

    def test_diamond(self) -> None:
        tasks = [task("a", 1), task("b", 4, "a"), task("c", 2, "a"), task("d", 1, "b", "c")]
        serial = simulate_swarm_schedule(tasks, max_workers=1)
        self.assertEqual(serial.wall_time, 8.0)
        self.assertEqual([s.task_id for s in serial.schedule], ["a", "b", "c", "d"])

        parallel = simulate_swarm_schedule(tasks, max_workers=5)
        self.assertEqual(parallel.wall_time, 6.0)
        self.assertEqual(parallel.critical_path, ("a", "b", "d"))
        self.assertEqual(parallel.critical_path_time, 6.0)
        self.assertAlmostEqual(parallel.speedup, 8 / 6)
        self.assertAlmostEqual(parallel.parallel_efficiency, 8 / 30)
        spans = {s.task_id: s for s in parallel.schedule}
        self.assertEqual((spans["b"].start, spans["c"].start), (1.0, 1.0))
        self.assertEqual(spans["d"].start, 5.0)

    def test_longest_remaining_path_starts_first(self) -> None:
        tasks = [task("a", 1), task("b", 1), task("c", 1), task("d", 5, "c")]
        report = simulate_swarm_schedule(tasks, max_workers=2)
        spans = {s.task_id: s for s in report.schedule}
        self.assertEqual(spans["c"].start, 0.0)
        self.assertEqual(spans["d"].start, 1.0)
        self.assertEqual(report.wall_time, 6.0)
        self.assertEqual(report.wall_time, report.critical_path_time)

    def test_ties_break_by_id_and_lowest_worker(self) -> None:
        report = simulate_swarm_schedule(independent(3, 1.0), max_workers=2)
        self.assertEqual(
            report.schedule,
            (
                TaskSpan("t00", 0, 0.0, 1.0),
                TaskSpan("t01", 1, 0.0, 1.0),
                TaskSpan("t02", 0, 1.0, 2.0),
            ),
        )

    def test_zero_duration_tasks(self) -> None:
        tasks = [task("a", 0), task("b", 0, "a"), task("c", 0)]
        report = simulate_swarm_schedule(tasks, max_workers=1)
        self.assertEqual(report.wall_time, 0.0)
        self.assertEqual(report.speedup, 1.0)
        self.assertEqual(report.task_count, 3)
        self.assertEqual(len(report.schedule), 3)

    def test_schedule_invariants_on_layered_dag(self) -> None:
        tasks = layered_dag()
        by_id = {t.id: t for t in tasks}
        for workers in DEFAULT_WORKER_LEVELS:
            with self.subTest(workers=workers):
                report = simulate_swarm_schedule(tasks, max_workers=workers)
                spans = {s.task_id: s for s in report.schedule}
                self.assertEqual(sorted(spans), sorted(by_id))
                for span in report.schedule:
                    self.assertTrue(0 <= span.worker < workers)
                    self.assertAlmostEqual(span.finish - span.start, by_id[span.task_id].duration)
                    for dep in by_id[span.task_id].depends_on:
                        self.assertGreaterEqual(span.start, spans[dep].finish)
                by_worker: dict[int, list[TaskSpan]] = {}
                for span in report.schedule:
                    by_worker.setdefault(span.worker, []).append(span)
                for worker_spans in by_worker.values():
                    for earlier, later in zip(worker_spans, worker_spans[1:]):
                        self.assertLessEqual(earlier.finish, later.start)
                lower_bound = max(report.critical_path_time, report.serial_time / workers)
                self.assertGreaterEqual(report.wall_time, lower_bound - 1e-9)
                self.assertLessEqual(report.parallel_efficiency, 1.0 + 1e-9)
                self.assertEqual(
                    report.bottleneck_spans, tuple(spans[t] for t in report.critical_path)
                )

    def test_critical_path_on_layered_dag(self) -> None:
        report = simulate_swarm_schedule(layered_dag(), max_workers=25)
        self.assertEqual(report.critical_path, ("core19", "api19", "integration"))
        self.assertEqual(report.critical_path_time, 8.0)

    def test_input_order_does_not_change_report(self) -> None:
        tasks = layered_dag()
        shuffled = list(tasks)
        random.Random(1234).shuffle(shuffled)
        for workers in DEFAULT_WORKER_LEVELS:
            with self.subTest(workers=workers):
                self.assertEqual(
                    simulate_swarm_schedule(tasks, max_workers=workers),
                    simulate_swarm_schedule(shuffled, max_workers=workers),
                )

    def test_accepts_generator(self) -> None:
        report = simulate_swarm_schedule((t for t in independent(4)), max_workers=2)
        self.assertEqual(report.wall_time, 4.0)

    def test_to_dict_is_json_serializable(self) -> None:
        report = simulate_swarm_schedule([task("a", 1), task("b", 2, "a")], max_workers=5)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["critical_path"], ["a", "b"])
        self.assertEqual(data["wall_time"], 3.0)
        self.assertEqual(
            data["bottleneck_spans"][1], {"task_id": "b", "worker": 0, "start": 1.0, "finish": 3.0}
        )
        self.assertEqual(len(data["schedule"]), 2)

    def test_rejects_invalid_max_workers(self) -> None:
        for value, error in ((0, ValueError), (-3, ValueError), (True, TypeError), (2.0, TypeError)):
            with self.subTest(value=value), self.assertRaises(error):
                simulate_swarm_schedule([task("a", 1)], max_workers=value)

    def test_rejects_invalid_dags(self) -> None:
        cases = {
            "duplicate": [task("a", 1), task("a", 2)],
            "shared file": [DagTask("a", 1, (), ("src/x.py",)), DagTask("b", 1, (), ("src/x.py",))],
            "unknown dependency": [task("a", 1, "ghost")],
            "cycle": [task("a", 1, "c"), task("b", 1, "a"), task("c", 1, "b")],
        }
        for name, tasks in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                simulate_swarm_schedule(tasks, max_workers=5)

    def test_cycle_message_names_stuck_tasks(self) -> None:
        tasks = [task("root", 1), task("x", 1, "y"), task("y", 1, "x")]
        with self.assertRaisesRegex(ValueError, "cycle among tasks: x, y"):
            simulate_swarm_schedule(tasks, max_workers=1)

    def test_rejects_non_task_items(self) -> None:
        with self.assertRaises(TypeError):
            simulate_swarm_schedule([task("a", 1), {"id": "b"}], max_workers=1)
        with self.assertRaises(TypeError):
            simulate_swarm_schedule("abc", max_workers=1)


class TestCompareWorkerLevels(unittest.TestCase):
    def test_default_levels(self) -> None:
        reports = compare_worker_levels(layered_dag())
        self.assertEqual(tuple(r.max_workers for r in reports), (1, 5, 10, 25))
        self.assertEqual(reports[0].wall_time, reports[0].serial_time)
        self.assertEqual(reports[0].parallel_efficiency, 1.0)
        walls = [r.wall_time for r in reports]
        self.assertEqual(walls, sorted(walls, reverse=True))
        self.assertGreater(reports[-1].speedup, reports[0].speedup)

    def test_custom_levels_and_generator_input(self) -> None:
        reports = compare_worker_levels((t for t in independent(6)), levels=(2, 3))
        self.assertEqual([r.wall_time for r in reports], [6.0, 4.0])


if __name__ == "__main__":
    unittest.main()
