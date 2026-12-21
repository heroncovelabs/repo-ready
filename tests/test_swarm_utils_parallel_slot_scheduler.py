import itertools
import unittest

from repo_ready.swarm_utils_parallel_slot_scheduler import (
    ScheduledTask,
    SlotSchedule,
    SlotSchedulerError,
    SlotTask,
    makespan_lower_bound,
    schedule_slots,
)


def _tasks(*durations: float) -> list[SlotTask]:
    return [SlotTask(f"t{index}", duration) for index, duration in enumerate(durations)]


def _brute_force_makespan(durations: list[float], slot_count: int) -> float:
    best = float("inf")
    for assignment in itertools.product(range(slot_count), repeat=len(durations)):
        loads = [0.0] * slot_count
        for duration, slot in zip(durations, assignment):
            loads[slot] += duration
        best = min(best, max(loads))
    return best


class TestSlotTask(unittest.TestCase):
    def test_normalizes_duration_to_float(self) -> None:
        task = SlotTask("public repo lint", 3)
        self.assertEqual(task.duration, 3.0)
        self.assertIsInstance(task.duration, float)

    def test_zero_duration_allowed(self) -> None:
        self.assertEqual(SlotTask("noop", 0).duration, 0.0)

    def test_rejects_bad_ids(self) -> None:
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(SlotSchedulerError):
                SlotTask(bad, 1.0)  # type: ignore[arg-type]

    def test_rejects_bad_durations(self) -> None:
        for bad in (-1, -0.5, float("nan"), float("inf"), True, "3", None):
            with self.subTest(bad=bad), self.assertRaises(SlotSchedulerError):
                SlotTask("t", bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SlotSchedulerError, ValueError))


class TestMakespanLowerBound(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(makespan_lower_bound([], 3), 0.0)

    def test_longest_task_dominates(self) -> None:
        self.assertEqual(makespan_lower_bound([10, 1, 1], 3), 10.0)

    def test_average_load_dominates(self) -> None:
        self.assertEqual(makespan_lower_bound([4, 4, 4, 4], 2), 8.0)

    def test_pigeonhole_pair_dominates(self) -> None:
        # Three tasks of 5 on two slots: two must share, average is only 7.5.
        self.assertEqual(makespan_lower_bound([5, 5, 5], 2), 10.0)

    def test_rejects_invalid_inputs(self) -> None:
        for slots in (0, -1, 1.5, True, "2"):
            with self.subTest(slots=slots), self.assertRaises(SlotSchedulerError):
                makespan_lower_bound([1], slots)  # type: ignore[arg-type]
        with self.assertRaises(SlotSchedulerError):
            makespan_lower_bound([1, -2], 2)


class TestScheduleSlots(unittest.TestCase):
    def test_empty_tasks(self) -> None:
        schedule = schedule_slots([], 3)
        self.assertEqual(schedule.placements, ())
        self.assertEqual(schedule.slot_loads, (0.0, 0.0, 0.0))
        self.assertEqual(schedule.makespan, 0.0)
        self.assertTrue(schedule.is_provably_optimal)

    def test_single_slot_runs_longest_first(self) -> None:
        schedule = schedule_slots(_tasks(1, 3, 2), 1)
        self.assertEqual(schedule.tasks_on(0), ("t1", "t2", "t0"))
        self.assertEqual(
            schedule.placements,
            (
                ScheduledTask("t1", 0, 0.0, 3.0),
                ScheduledTask("t2", 0, 3.0, 5.0),
                ScheduledTask("t0", 0, 5.0, 6.0),
            ),
        )
        self.assertEqual(schedule.makespan, 6.0)

    def test_more_slots_than_tasks(self) -> None:
        schedule = schedule_slots(_tasks(4, 2), 4)
        self.assertEqual(schedule.slot_loads, (4.0, 2.0, 0.0, 0.0))
        self.assertEqual(schedule.makespan, 4.0)
        self.assertTrue(schedule.is_provably_optimal)

    def test_longest_first_spreads_load(self) -> None:
        schedule = schedule_slots(_tasks(7, 5, 4, 3, 1), 2)
        self.assertEqual(schedule.makespan, 10.0)
        self.assertEqual(sorted(schedule.slot_loads), [10.0, 10.0])
        self.assertTrue(schedule.is_provably_optimal)

    def test_refinement_beats_plain_longest_first(self) -> None:
        # Plain longest-first yields 7 here; the optimum is 3+3 vs 2+2+2.
        schedule = schedule_slots(_tasks(3, 3, 2, 2, 2), 2)
        self.assertEqual(schedule.makespan, 6.0)
        self.assertEqual(schedule.slot_loads, (6.0, 6.0))
        self.assertTrue(schedule.is_provably_optimal)

    def test_ties_break_by_id_and_slot_index(self) -> None:
        tasks = [SlotTask(name, 2) for name in ("graded-c", "graded-a", "graded-b")]
        schedule = schedule_slots(tasks, 3)
        self.assertEqual(schedule.tasks_on(0), ("graded-a",))
        self.assertEqual(schedule.tasks_on(1), ("graded-b",))
        self.assertEqual(schedule.tasks_on(2), ("graded-c",))

    def test_deterministic_regardless_of_input_order(self) -> None:
        tasks = _tasks(9, 7, 6, 5, 5, 4, 3, 2, 2, 1)
        expected = schedule_slots(tasks, 3)
        for shift in range(1, len(tasks)):
            with self.subTest(shift=shift):
                rotated = tasks[shift:] + tasks[:shift]
                self.assertEqual(schedule_slots(rotated, 3), expected)

    def test_accepts_any_iterable(self) -> None:
        schedule = schedule_slots(iter(_tasks(2, 1)), 2)
        self.assertEqual(schedule.slot_loads, (2.0, 1.0))

    def test_every_task_placed_once_and_back_to_back(self) -> None:
        tasks = _tasks(8, 3, 3, 6, 1, 4, 2, 7)
        schedule = schedule_slots(tasks, 3)
        self.assertEqual(
            sorted(p.task_id for p in schedule.placements),
            sorted(t.task_id for t in tasks),
        )
        for slot in range(3):
            clock = 0.0
            for placement in schedule.placements:
                if placement.slot != slot:
                    continue
                self.assertEqual(placement.start, clock)
                clock = placement.end
            self.assertEqual(schedule.slot_loads[slot], clock)
        self.assertEqual(schedule.makespan, max(schedule.slot_loads))
        self.assertGreaterEqual(schedule.makespan, schedule.lower_bound)

    def test_near_optimal_against_brute_force(self) -> None:
        cases = [
            ([5, 5, 4, 4, 3, 3, 3], 3),
            ([8, 7, 6, 5, 4], 2),
            ([2, 2, 2, 3, 3], 2),
            ([10, 6, 6, 4, 4, 3, 1], 3),
            ([1, 1, 1, 1, 1, 1, 1], 3),
        ]
        for durations, slots in cases:
            with self.subTest(durations=durations, slots=slots):
                schedule = schedule_slots(_tasks(*durations), slots)
                optimum = _brute_force_makespan([float(d) for d in durations], slots)
                self.assertGreaterEqual(schedule.makespan, optimum)
                self.assertLessEqual(schedule.makespan, optimum * 4 / 3)
                self.assertLessEqual(schedule.lower_bound, optimum)

    def test_slot_of_and_tasks_on(self) -> None:
        tasks = [SlotTask("private repo audit", 5), SlotTask("public repo docs", 2)]
        schedule = schedule_slots(tasks, 2)
        self.assertEqual(schedule.slot_of("private repo audit"), 0)
        self.assertEqual(schedule.slot_of("public repo docs"), 1)
        with self.assertRaises(KeyError):
            schedule.slot_of("missing")
        for slot in (-1, 2):
            with self.subTest(slot=slot), self.assertRaises(SlotSchedulerError):
                schedule.tasks_on(slot)

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(SlotSchedulerError):
            schedule_slots([SlotTask("a", 1), SlotTask("a", 2)], 2)

    def test_rejects_non_task_items(self) -> None:
        with self.assertRaises(SlotSchedulerError):
            schedule_slots([("a", 1)], 2)  # type: ignore[list-item]

    def test_rejects_bad_slot_counts(self) -> None:
        for slots in (0, -3, 2.0, False, None):
            with self.subTest(slots=slots), self.assertRaises(SlotSchedulerError):
                schedule_slots(_tasks(1), slots)  # type: ignore[arg-type]

    def test_schedule_is_frozen(self) -> None:
        schedule = schedule_slots(_tasks(1), 1)
        self.assertIsInstance(schedule, SlotSchedule)
        with self.assertRaises(AttributeError):
            schedule.makespan = 0.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
