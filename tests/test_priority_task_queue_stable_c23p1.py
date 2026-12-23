import unittest

from repo_ready.priority_task_queue_stable_c23p1 import StablePriorityQueue, sort_stable


class TestStableQueue(unittest.TestCase):
    def test_priority_order(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("c", 3)
        q.push("a", 1)
        q.push("b", 2.5)
        self.assertEqual(q.drain(), ["a", "b", "c"])

    def test_fifo_ties(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue()
        for i in range(20):
            q.push(i, 1)
        self.assertEqual(q.drain(), list(range(20)))

    def test_unorderable_items(self) -> None:
        q: StablePriorityQueue[object] = StablePriorityQueue()
        a, b = {"x": 1}, {"y": 2}
        q.push(a, 0)
        q.push(b, 0)
        self.assertIs(q.pop(), a)
        self.assertIs(q.pop(), b)

    def test_peek_len_bool_clear(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        self.assertFalse(q)
        q.push("x", 2)
        q.push("y", 1)
        self.assertEqual(q.peek(), "y")
        self.assertEqual(len(q), 2)
        self.assertTrue(q)
        q.clear()
        self.assertEqual(len(q), 0)

    def test_iter_non_consuming(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("b", 1)
        q.push("a", 0)
        q.push("c", 1)
        self.assertEqual(list(q), ["a", "b", "c"])
        self.assertEqual(len(q), 3)

    def test_negative_and_infinite(self) -> None:
        self.assertEqual(
            sort_stable([("a", float("inf")), ("b", -5), ("c", 0)]), ["b", "c", "a"]
        )

    def test_empty_errors(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue()
        with self.assertRaises(IndexError):
            q.pop()
        with self.assertRaises(IndexError):
            q.peek()
        self.assertEqual(q.drain(), [])

    def test_invalid_priority(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue()
        for bad in ("1", None, True, [1]):
            with self.assertRaises(TypeError):
                q.push(1, bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            q.push(1, float("nan"))
        self.assertEqual(len(q), 0)

    def test_sort_stable(self) -> None:
        self.assertEqual(sort_stable([]), [])
        self.assertEqual(sort_stable([("a", 1), ("b", 0), ("c", 1)]), ["b", "a", "c"])


if __name__ == "__main__":
    unittest.main()
