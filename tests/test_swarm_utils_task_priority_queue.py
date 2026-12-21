import random
import unittest

from repo_ready.swarm_utils_task_priority_queue import TaskPriorityQueue


class TestOrdering(unittest.TestCase):
    def test_pops_in_ascending_priority(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("private-repo-audit", 3)
        queue.push("public-repo-lint", 1)
        queue.push("graded-review", 2)
        self.assertEqual(
            queue.drain(),
            [("public-repo-lint", 1), ("graded-review", 2), ("private-repo-audit", 3)],
        )
        self.assertEqual(len(queue), 0)
        self.assertFalse(queue)

    def test_equal_priorities_are_fifo(self) -> None:
        queue = TaskPriorityQueue()
        for task_id in ["c", "a", "b"]:
            queue.push(task_id, 5)
        self.assertEqual([task for task, _ in queue.drain()], ["c", "a", "b"])

    def test_mixed_int_and_float_priorities(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1.5)
        queue.push("b", 1)
        queue.push("c", -2.25)
        self.assertEqual(queue.drain(), [("c", -2.25), ("b", 1), ("a", 1.5)])

    def test_peek_does_not_remove(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 2)
        queue.push("b", 1)
        self.assertEqual(queue.peek(), ("b", 1))
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue.pop(), ("b", 1))
        self.assertEqual(queue.peek(), ("a", 2))

    def test_reinsert_after_pop(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        self.assertEqual(queue.pop(), ("a", 1))
        queue.push("a", 4)
        self.assertEqual(queue.pop(), ("a", 4))


class TestUpdate(unittest.TestCase):
    def test_lower_priority_moves_task_forward(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        queue.push("b", 5)
        queue.update("b", 0)
        self.assertEqual(queue.priority("b"), 0)
        self.assertEqual(queue.drain(), [("b", 0), ("a", 1)])

    def test_higher_priority_moves_task_back(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        queue.push("b", 2)
        queue.update("a", 9)
        self.assertEqual(queue.drain(), [("b", 2), ("a", 9)])

    def test_update_places_task_behind_equal_priorities(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        queue.push("b", 1)
        queue.update("a", 1)
        self.assertEqual([task for task, _ in queue.drain()], ["b", "a"])

    def test_repeated_updates_keep_single_entry(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 0)
        for priority in range(100):
            queue.update("a", priority)
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue.drain(), [("a", 99)])
        with self.assertRaises(IndexError):
            queue.pop()

    def test_update_unknown_task_raises(self) -> None:
        queue = TaskPriorityQueue()
        with self.assertRaises(KeyError):
            queue.update("missing", 1)
        queue.push("a", 1)
        queue.pop()
        with self.assertRaises(KeyError):
            queue.update("a", 1)


class TestCancel(unittest.TestCase):
    def test_cancel_removes_task(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        queue.push("b", 2)
        self.assertEqual(queue.cancel("a"), 1)
        self.assertNotIn("a", queue)
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue.peek(), ("b", 2))
        self.assertEqual(queue.drain(), [("b", 2)])

    def test_cancel_then_push_again(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        queue.cancel("a")
        queue.push("a", 3)
        self.assertEqual(queue.drain(), [("a", 3)])

    def test_cancel_unknown_task_raises(self) -> None:
        queue = TaskPriorityQueue()
        with self.assertRaises(KeyError):
            queue.cancel("missing")
        queue.push("a", 1)
        queue.cancel("a")
        with self.assertRaises(KeyError):
            queue.cancel("a")

    def test_cancel_everything_leaves_empty_queue(self) -> None:
        queue = TaskPriorityQueue()
        for index in range(50):
            queue.push(f"task-{index}", index)
        for index in range(50):
            queue.cancel(f"task-{index}")
        self.assertEqual(len(queue), 0)
        with self.assertRaises(IndexError):
            queue.peek()
        self.assertEqual(queue.drain(), [])


class TestInvalidInput(unittest.TestCase):
    def test_duplicate_push_raises(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        with self.assertRaises(ValueError):
            queue.push("a", 2)
        self.assertEqual(queue.priority("a"), 1)

    def test_empty_queue_raises_index_error(self) -> None:
        queue = TaskPriorityQueue()
        with self.assertRaises(IndexError):
            queue.pop()
        with self.assertRaises(IndexError):
            queue.peek()

    def test_bad_task_ids(self) -> None:
        queue = TaskPriorityQueue()
        for task_id in [None, 1, b"a", ("a",)]:
            with self.subTest(task_id=task_id):
                with self.assertRaises(TypeError):
                    queue.push(task_id, 1)  # type: ignore[arg-type]
        for task_id in ["", "   "]:
            with self.subTest(task_id=task_id):
                with self.assertRaises(ValueError):
                    queue.push(task_id, 1)
        self.assertNotIn(None, queue)
        self.assertEqual(len(queue), 0)

    def test_bad_priorities(self) -> None:
        queue = TaskPriorityQueue()
        for priority in [True, None, "1", [1], 1j]:
            with self.subTest(priority=priority):
                with self.assertRaises(TypeError):
                    queue.push("a", priority)  # type: ignore[arg-type]
        for priority in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(priority=priority):
                with self.assertRaises(ValueError):
                    queue.push("a", priority)
        self.assertEqual(len(queue), 0)

    def test_invalid_update_leaves_task_unchanged(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 1)
        with self.assertRaises(ValueError):
            queue.update("a", float("nan"))
        with self.assertRaises(TypeError):
            queue.update("a", "0")  # type: ignore[arg-type]
        self.assertEqual(queue.drain(), [("a", 1)])

    def test_priority_of_unknown_task_raises(self) -> None:
        with self.assertRaises(KeyError):
            TaskPriorityQueue().priority("missing")


class TestDeterminism(unittest.TestCase):
    def _run_script(self, seed: int) -> list[tuple[str, float]]:
        rng = random.Random(seed)
        queue = TaskPriorityQueue()
        reference: dict[str, tuple[float, int]] = {}
        popped: list[tuple[str, float]] = []
        order = 0
        for step in range(2000):
            action = rng.randrange(4)
            if action == 0 or not reference:
                task_id = f"task-{step}"
                priority = rng.randrange(10)
                queue.push(task_id, priority)
                reference[task_id] = (priority, order)
            elif action == 1:
                task_id = rng.choice(sorted(reference))
                priority = rng.randrange(10)
                queue.update(task_id, priority)
                reference[task_id] = (priority, order)
            elif action == 2:
                task_id = rng.choice(sorted(reference))
                self.assertEqual(queue.cancel(task_id), reference.pop(task_id)[0])
            else:
                expected = min(reference, key=lambda key: reference[key])
                result = queue.pop()
                self.assertEqual(result, (expected, reference.pop(expected)[0]))
                popped.append(result)
            order += 1
            self.assertEqual(len(queue), len(reference))
        expected_rest = sorted(reference, key=lambda key: reference[key])
        self.assertEqual(
            queue.drain(), [(task_id, reference[task_id][0]) for task_id in expected_rest]
        )
        return popped

    def test_matches_reference_model(self) -> None:
        for seed in range(5):
            with self.subTest(seed=seed):
                self._run_script(seed)

    def test_same_operations_give_same_order(self) -> None:
        self.assertEqual(self._run_script(42), self._run_script(42))

    def test_heap_is_compacted_after_many_updates(self) -> None:
        queue = TaskPriorityQueue()
        queue.push("a", 0)
        queue.push("b", 0)
        for priority in range(1000):
            queue.update("a", priority)
        self.assertLessEqual(len(queue._heap), 2 * len(queue) + 17)
        self.assertEqual(queue.drain(), [("b", 0), ("a", 999)])


if __name__ == "__main__":
    unittest.main()
