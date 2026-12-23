import unittest

from repo_ready.priority_task_queue_stable_m23p1 import StablePriorityQueue


class TestPushPop(unittest.TestCase):
    def test_pops_lowest_priority_first(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("c", 3)
        q.push("a", 1)
        q.push("b", 2)
        self.assertEqual([q.pop(), q.pop(), q.pop()], ["a", "b", "c"])

    def test_equal_priorities_are_fifo(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        for name in ["first", "second", "third", "fourth"]:
            q.push(name, 5)
        self.assertEqual(list(q.drain()), ["first", "second", "third", "fourth"])

    def test_fifo_within_each_priority_band(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("b1", 2)
        q.push("a1", 1)
        q.push("b2", 2)
        q.push("a2", 1)
        q.push("c1", 3)
        q.push("a3", 1)
        self.assertEqual(list(q.drain()), ["a1", "a2", "a3", "b1", "b2", "c1"])

    def test_interleaved_push_and_pop_keeps_fifo(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("x1", 1)
        q.push("x2", 1)
        self.assertEqual(q.pop(), "x1")
        q.push("x3", 1)
        q.push("y", 0)
        self.assertEqual(q.pop(), "y")
        self.assertEqual(q.pop(), "x2")
        self.assertEqual(q.pop(), "x3")

    def test_fifo_is_not_broken_by_item_comparison(self) -> None:
        # Items that do not support ordering must still be queued safely.
        q: StablePriorityQueue[object] = StablePriorityQueue()
        a, b = object(), object()
        q.push(a, 1)
        q.push(b, 1)
        self.assertIs(q.pop(), a)
        self.assertIs(q.pop(), b)

    def test_mixed_int_and_float_priorities(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("half", 0.5)
        q.push("one", 1)
        q.push("one-float", 1.0)
        q.push("zero", 0)
        self.assertEqual(list(q.drain()), ["zero", "half", "one", "one-float"])

    def test_negative_and_infinite_priorities(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("inf", float("inf"))
        q.push("neg", -10)
        q.push("ninf", float("-inf"))
        q.push("zero", 0.0)
        self.assertEqual(list(q.drain()), ["ninf", "neg", "zero", "inf"])

    def test_none_is_a_valid_item(self) -> None:
        q: StablePriorityQueue[None] = StablePriorityQueue()
        q.push(None, 1)
        q.push(None, 0)
        self.assertEqual(len(q), 2)
        self.assertIsNone(q.pop())
        self.assertIsNone(q.pop())
        self.assertFalse(q)


class TestPeekAndSize(unittest.TestCase):
    def test_peek_does_not_remove(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("a", 2)
        q.push("b", 1)
        self.assertEqual(q.peek(), "b")
        self.assertEqual(q.peek_priority(), 1)
        self.assertEqual(len(q), 2)
        self.assertEqual(q.pop(), "b")

    def test_peek_returns_oldest_among_ties(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        q.push("older", 4)
        q.push("newer", 4)
        self.assertEqual(q.peek(), "older")
        self.assertEqual(q.pop(), "older")
        self.assertEqual(q.peek(), "newer")

    def test_len_and_bool_track_contents(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue()
        self.assertEqual(len(q), 0)
        self.assertFalse(q)
        q.push(1, 1)
        self.assertEqual(len(q), 1)
        self.assertTrue(q)
        q.pop()
        self.assertEqual(len(q), 0)
        self.assertFalse(q)

    def test_repr_shows_size(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue([(1, 1), (2, 2)])
        self.assertEqual(repr(q), "StablePriorityQueue(size=2)")


class TestConstructionAndDrain(unittest.TestCase):
    def test_constructor_from_pairs_keeps_fifo(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue(
            [(2, "b"), (1, "a1"), (1, "a2")]
        )
        self.assertEqual(list(q.drain()), ["a1", "a2", "b"])

    def test_empty_constructor(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue([])
        self.assertEqual(len(q), 0)

    def test_drain_empties_queue(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue([(1, "a")])
        self.assertEqual(list(q.drain()), ["a"])
        self.assertEqual(len(q), 0)
        self.assertEqual(list(q.drain()), [])

    def test_clear_removes_everything(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue([(1, "a"), (2, "b")])
        q.clear()
        self.assertEqual(len(q), 0)
        with self.assertRaises(IndexError):
            q.pop()

    def test_clear_then_push_restarts_correctly(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue([(1, "a")])
        q.clear()
        q.push("b", 1)
        q.push("c", 1)
        self.assertEqual(list(q.drain()), ["b", "c"])


class TestErrors(unittest.TestCase):
    def test_pop_empty_raises(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue()
        with self.assertRaises(IndexError):
            q.pop()

    def test_peek_empty_raises(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue()
        with self.assertRaises(IndexError):
            q.peek()
        with self.assertRaises(IndexError):
            q.peek_priority()

    def test_failed_pop_leaves_queue_usable(self) -> None:
        q: StablePriorityQueue[int] = StablePriorityQueue()
        with self.assertRaises(IndexError):
            q.pop()
        q.push(7, 1)
        self.assertEqual(q.pop(), 7)

    def test_non_numeric_priority_raises_type_error(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        for bad in ("1", None, [1], 1 + 0j):
            with self.subTest(priority=bad), self.assertRaises(TypeError):
                q.push("x", bad)  # type: ignore[arg-type]

    def test_bool_priority_raises_type_error(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        with self.assertRaises(TypeError):
            q.push("x", True)  # type: ignore[arg-type]

    def test_nan_priority_raises_value_error(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue()
        with self.assertRaises(ValueError):
            q.push("x", float("nan"))

    def test_invalid_push_does_not_modify_queue(self) -> None:
        q: StablePriorityQueue[str] = StablePriorityQueue([(1, "a")])
        with self.assertRaises(ValueError):
            q.push("bad", float("nan"))
        with self.assertRaises(TypeError):
            q.push("bad", "2")  # type: ignore[arg-type]
        self.assertEqual(len(q), 1)
        self.assertEqual(q.pop(), "a")

    def test_invalid_constructor_item_raises(self) -> None:
        with self.assertRaises(TypeError):
            StablePriorityQueue([("x", "a")])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
