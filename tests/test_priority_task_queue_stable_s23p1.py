import unittest

from repo_ready.priority_task_queue_stable_s23p1 import StablePriorityQueue


def drain(queue):
    return [queue.pop() for _ in range(len(queue))]


class TestStablePriorityQueueOrdering(unittest.TestCase):
    def test_pops_lowest_priority_first(self) -> None:
        queue = StablePriorityQueue()
        for item, priority in (("c", 3), ("a", -1), ("d", 10), ("b", 0)):
            queue.push(item, priority)
        self.assertEqual(drain(queue), ["a", "b", "c", "d"])

    def test_equal_priorities_keep_insertion_order(self) -> None:
        queue = StablePriorityQueue()
        items = [f"task-{n}" for n in (5, 2, 9, 0, 7, 1, 8, 3, 6, 4)]
        for item in items:
            queue.push(item, 1)
        self.assertEqual(drain(queue), items)

    def test_fifo_within_interleaved_priorities(self) -> None:
        queue = StablePriorityQueue()
        for n in range(30):
            queue.push(n, n % 3)
        self.assertEqual(drain(queue), sorted(range(30), key=lambda n: n % 3))

    def test_fifo_survives_interleaved_push_and_pop(self) -> None:
        queue = StablePriorityQueue()
        queue.push("first", 1)
        queue.push("second", 1)
        self.assertEqual(queue.pop(), "first")
        queue.push("third", 1)
        queue.push("urgent", 0)
        self.assertEqual(drain(queue), ["urgent", "second", "third"])

    def test_fifo_survives_emptying_the_queue(self) -> None:
        queue = StablePriorityQueue()
        queue.push("old", 1)
        queue.pop()
        queue.push("b", 1)
        queue.push("a", 1)
        self.assertEqual(drain(queue), ["b", "a"])

    def test_equal_int_and_float_priorities_are_fifo(self) -> None:
        queue = StablePriorityQueue()
        queue.push("int", 1)
        queue.push("float", 1.0)
        queue.push("again", 1)
        self.assertEqual(drain(queue), ["int", "float", "again"])

    def test_infinite_priorities(self) -> None:
        queue = StablePriorityQueue()
        queue.push("last", float("inf"))
        queue.push("middle", 0)
        queue.push("first", float("-inf"))
        self.assertEqual(drain(queue), ["first", "middle", "last"])

    def test_items_are_never_compared(self) -> None:
        queue = StablePriorityQueue()
        items = [{"n": 2}, {"n": 1}, object(), None]
        for item in items:
            queue.push(item, 0)
        for expected in items:
            self.assertIs(queue.pop(), expected)

    def test_duplicate_items_are_kept(self) -> None:
        queue = StablePriorityQueue()
        queue.push("x", 2)
        queue.push("x", 1)
        self.assertEqual(len(queue), 2)
        self.assertEqual(drain(queue), ["x", "x"])


class TestStablePriorityQueueState(unittest.TestCase):
    def test_length_and_truthiness(self) -> None:
        queue = StablePriorityQueue()
        self.assertEqual(len(queue), 0)
        self.assertFalse(queue)
        queue.push("a", 0)
        self.assertEqual(len(queue), 1)
        self.assertTrue(queue)
        queue.pop()
        self.assertFalse(queue)

    def test_peek_does_not_remove(self) -> None:
        queue = StablePriorityQueue()
        queue.push("later", 2)
        queue.push("next", 1)
        self.assertEqual(queue.peek(), "next")
        self.assertEqual(queue.peek(), "next")
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue.pop(), "next")

    def test_empty_pop_and_peek_raise(self) -> None:
        queue = StablePriorityQueue()
        with self.assertRaisesRegex(IndexError, "pop from an empty"):
            queue.pop()
        with self.assertRaisesRegex(IndexError, "peek at an empty"):
            queue.peek()

    def test_instances_are_independent(self) -> None:
        first, second = StablePriorityQueue(), StablePriorityQueue()
        first.push("a", 0)
        self.assertEqual(len(second), 0)


class TestStablePriorityQueueValidation(unittest.TestCase):
    def test_rejects_non_numeric_priority(self) -> None:
        queue = StablePriorityQueue()
        for priority in (None, "1", (1,), 1j):
            with self.subTest(priority=priority), self.assertRaises(TypeError):
                queue.push("a", priority)
        self.assertEqual(len(queue), 0)

    def test_rejects_nan_priority(self) -> None:
        queue = StablePriorityQueue()
        queue.push("kept", 1)
        with self.assertRaises(ValueError):
            queue.push("bad", float("nan"))
        self.assertEqual(drain(queue), ["kept"])


if __name__ == "__main__":
    unittest.main()
