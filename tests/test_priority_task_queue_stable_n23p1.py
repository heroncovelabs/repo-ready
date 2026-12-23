import unittest

from repo_ready.priority_task_queue_stable_n23p1 import StablePriorityQueue


def drain(queue: StablePriorityQueue) -> list:
    return [queue.pop() for _ in range(len(queue))]


class TestOrdering(unittest.TestCase):
    def test_lowest_priority_first(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        for item, priority in (("c", 3), ("a", 1), ("b", 2)):
            queue.push(item, priority)
        self.assertEqual(drain(queue), ["a", "b", "c"])

    def test_equal_priorities_are_fifo(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        # Reverse alphabetical, so ordering by item value would fail.
        for item in ("e", "d", "c", "b", "a"):
            queue.push(item, 1)
        self.assertEqual(drain(queue), ["e", "d", "c", "b", "a"])

    def test_interleaved_priorities_match_stable_sort(self) -> None:
        entries = [(index, (index * 7) % 5) for index in range(200)]
        queue: StablePriorityQueue[int] = StablePriorityQueue()
        for item, priority in entries:
            queue.push(item, priority)
        expected = [item for item, _ in sorted(entries, key=lambda entry: entry[1])]
        self.assertEqual(drain(queue), expected)

    def test_fifo_survives_interleaved_push_and_pop(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("first", 1)
        queue.push("second", 1)
        self.assertEqual(queue.pop(), "first")
        queue.push("third", 1)
        queue.push("urgent", 0)
        self.assertEqual(drain(queue), ["urgent", "second", "third"])

    def test_fifo_continues_after_queue_empties(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("old", 1)
        queue.pop()
        queue.push("x", 1)
        queue.push("y", 1)
        self.assertEqual(drain(queue), ["x", "y"])

    def test_negative_float_and_infinite_priorities(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("last", float("inf"))
        queue.push("int-one", 1)
        queue.push("negative", -2.5)
        queue.push("float-one", 1.0)
        queue.push("first", float("-inf"))
        self.assertEqual(drain(queue), ["first", "negative", "int-one", "float-one", "last"])


class TestItems(unittest.TestCase):
    def test_unorderable_items_are_never_compared(self) -> None:
        items = [{"id": 1}, {"id": 2}, object(), None]
        queue: StablePriorityQueue[object] = StablePriorityQueue()
        for item in items:
            queue.push(item, 0)
        for expected in items:
            self.assertIs(queue.pop(), expected)

    def test_duplicate_items_are_kept(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("task", 2)
        queue.push("task", 1)
        self.assertEqual(len(queue), 2)
        self.assertEqual(drain(queue), ["task", "task"])


class TestStateAndErrors(unittest.TestCase):
    def test_length_and_truthiness(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        self.assertEqual(len(queue), 0)
        self.assertFalse(queue)
        queue.push("a", 1)
        self.assertEqual(len(queue), 1)
        self.assertTrue(queue)

    def test_peek_does_not_remove(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("a", 1)
        queue.push("b", 1)
        self.assertEqual(queue.peek(), "a")
        self.assertEqual(queue.peek(), "a")
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue.pop(), "a")

    def test_empty_pop_and_peek_raise(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        with self.assertRaisesRegex(IndexError, "pop from an empty"):
            queue.pop()
        with self.assertRaisesRegex(IndexError, "peek at an empty"):
            queue.peek()

    def test_non_numeric_priority_rejected_without_change(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("kept", 1)
        for priority in (None, "1", (1,), 1j):
            with self.subTest(priority=priority):
                with self.assertRaises(TypeError):
                    queue.push("bad", priority)  # type: ignore[arg-type]
        self.assertEqual(drain(queue), ["kept"])

    def test_nan_priority_rejected_without_change(self) -> None:
        queue: StablePriorityQueue[str] = StablePriorityQueue()
        queue.push("kept", 1)
        with self.assertRaises(ValueError):
            queue.push("bad", float("nan"))
        self.assertEqual(drain(queue), ["kept"])


if __name__ == "__main__":
    unittest.main()
