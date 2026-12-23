import unittest

from repo_ready.priority_task_queue_stable_a23p1 import (
    EmptyQueueError,
    StablePriorityQueue,
)


def _drain(queue: StablePriorityQueue) -> list:
    return [queue.pop() for _ in range(len(queue))]


class TestOrdering(unittest.TestCase):
    def test_lowest_priority_first(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("c", 3)
        queue.push("a", 1)
        queue.push("b", 2)
        self.assertEqual(_drain(queue), ["a", "b", "c"])

    def test_equal_priorities_are_fifo(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        for name in ["z", "y", "x", "w", "v"]:
            queue.push(name, 7)
        self.assertEqual(_drain(queue), ["z", "y", "x", "w", "v"])

    def test_mixed_priorities_keep_fifo_within_each(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        for name, priority in [("b1", 2), ("a1", 1), ("b2", 2), ("a2", 1), ("b3", 2)]:
            queue.push(name, priority)
        self.assertEqual(_drain(queue), ["a1", "a2", "b1", "b2", "b3"])

    def test_fifo_survives_interleaved_pops(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("first", 1)
        queue.push("second", 1)
        self.assertEqual(queue.pop(), "first")
        queue.push("third", 1)
        queue.push("urgent", 0)
        self.assertEqual(_drain(queue), ["urgent", "second", "third"])

    def test_int_and_float_equal_priorities_are_fifo(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("float", 1.0)
        queue.push("int", 1)
        queue.push("half", 0.5)
        self.assertEqual(_drain(queue), ["half", "float", "int"])

    def test_extreme_priorities(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("inf", float("inf"))
        queue.push("huge", 10**400)
        queue.push("negative", -5)
        queue.push("neg-inf", float("-inf"))
        self.assertEqual(_drain(queue), ["neg-inf", "negative", "huge", "inf"])

    def test_items_are_never_compared(self) -> None:
        queue: StablePriorityQueue[object] = StablePriorityQueue()
        items = [{"k": 1}, object(), None, {"k": 1}]
        for item in items:
            queue.push(item, 0)
        for expected in items:
            self.assertIs(queue.pop(), expected)


class TestPeekAndLength(unittest.TestCase):
    def test_peek_does_not_remove(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("b", 2)
        queue.push("a", 1)
        self.assertEqual(queue.peek(), "a")
        self.assertEqual(queue.peek(), "a")
        self.assertEqual(len(queue), 2)

    def test_length_and_truthiness(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        self.assertEqual(len(queue), 0)
        self.assertFalse(queue)
        queue.push("a", 1)
        self.assertEqual(len(queue), 1)
        self.assertTrue(queue)
        queue.pop()
        self.assertEqual(len(queue), 0)


class TestErrors(unittest.TestCase):
    def test_pop_empty(self) -> None:
        with self.assertRaises(EmptyQueueError):
            StablePriorityQueue().pop()

    def test_peek_empty(self) -> None:
        with self.assertRaises(EmptyQueueError):
            StablePriorityQueue().peek()

    def test_empty_error_is_index_error(self) -> None:
        self.assertTrue(issubclass(EmptyQueueError, IndexError))

    def test_queue_is_reusable_after_empty_error(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        with self.assertRaises(EmptyQueueError):
            queue.pop()
        queue.push("a", 1)
        self.assertEqual(queue.pop(), "a")

    def test_non_numeric_priority(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        for bad in ["1", None, True, False, 1j, [1]]:
            with self.subTest(priority=bad), self.assertRaises(TypeError):
                queue.push("a", bad)  # type: ignore[arg-type]
        self.assertEqual(len(queue), 0)

    def test_nan_priority_leaves_queue_unchanged(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("a", 1)
        with self.assertRaises(ValueError):
            queue.push("b", float("nan"))
        self.assertEqual(_drain(queue), ["a"])


if __name__ == "__main__":
    unittest.main()
