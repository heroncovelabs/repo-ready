import unittest

from repo_ready.priority_task_queue_stable_a23p2 import StablePriorityQueue


def drain(queue: StablePriorityQueue) -> list[object]:
    out: list[object] = []
    while queue:
        out.append(queue.pop())
    return out


class TestStablePriorityQueueBasics(unittest.TestCase):
    def test_empty_queue(self) -> None:
        queue = StablePriorityQueue()
        self.assertEqual(len(queue), 0)
        self.assertFalse(queue)

    def test_pops_smallest_priority_first(self) -> None:
        queue = StablePriorityQueue()
        queue.push("c", 3)
        queue.push("a", 1)
        queue.push("b", 2)
        self.assertEqual(drain(queue), ["a", "b", "c"])

    def test_len_and_bool_track_contents(self) -> None:
        queue = StablePriorityQueue()
        queue.push("x", 1)
        queue.push("y", 2)
        self.assertEqual(len(queue), 2)
        self.assertTrue(queue)
        queue.pop()
        self.assertEqual(len(queue), 1)
        queue.pop()
        self.assertFalse(queue)

    def test_peek_does_not_remove(self) -> None:
        queue = StablePriorityQueue()
        queue.push("low", 5)
        queue.push("high", 1)
        self.assertEqual(queue.peek(), "high")
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue.pop(), "high")
        self.assertEqual(queue.peek(), "low")

    def test_clear_empties_queue(self) -> None:
        queue = StablePriorityQueue()
        queue.push("a", 1)
        queue.push("b", 2)
        queue.clear()
        self.assertEqual(len(queue), 0)
        with self.assertRaises(IndexError):
            queue.pop()

    def test_clear_on_empty_queue_is_noop(self) -> None:
        queue = StablePriorityQueue()
        queue.clear()
        self.assertEqual(len(queue), 0)

    def test_reuse_after_draining(self) -> None:
        queue = StablePriorityQueue()
        queue.push("first", 1)
        self.assertEqual(queue.pop(), "first")
        queue.push("second", 0)
        self.assertEqual(queue.pop(), "second")


class TestStability(unittest.TestCase):
    def test_equal_priorities_pop_in_insertion_order(self) -> None:
        queue = StablePriorityQueue()
        for name in ["t1", "t2", "t3", "t4"]:
            queue.push(name, 2)
        self.assertEqual(drain(queue), ["t1", "t2", "t3", "t4"])

    def test_ties_keep_order_across_priority_levels(self) -> None:
        queue = StablePriorityQueue()
        queue.push("a1", 1)
        queue.push("b1", 2)
        queue.push("a2", 1)
        queue.push("b2", 2)
        queue.push("a3", 1)
        self.assertEqual(drain(queue), ["a1", "a2", "a3", "b1", "b2"])

    def test_stable_after_interleaved_pops(self) -> None:
        queue = StablePriorityQueue()
        queue.push("x1", 1)
        queue.push("x2", 1)
        self.assertEqual(queue.pop(), "x1")
        queue.push("x3", 1)
        queue.push("y", 0)
        self.assertEqual(queue.pop(), "y")
        self.assertEqual(drain(queue), ["x2", "x3"])

    def test_identical_items_are_all_returned(self) -> None:
        queue = StablePriorityQueue()
        queue.push("same", 1)
        queue.push("same", 1)
        self.assertEqual(drain(queue), ["same", "same"])

    def test_items_are_never_compared(self) -> None:
        queue = StablePriorityQueue()
        queue.push({"id": 1}, 1)
        queue.push({"id": 2}, 1)
        queue.push(object(), 0)
        out = drain(queue)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[1], {"id": 1})
        self.assertEqual(out[2], {"id": 2})

    def test_order_is_deterministic_across_runs(self) -> None:
        def run() -> list[object]:
            queue = StablePriorityQueue()
            for i, prio in enumerate([3, 1, 2, 1, 3, 2, 1]):
                queue.push(f"item{i}", prio)
            return drain(queue)

        self.assertEqual(run(), run())
        self.assertEqual(
            run(),
            ["item1", "item3", "item6", "item2", "item5", "item0", "item4"],
        )


class TestNumericPriorities(unittest.TestCase):
    def test_float_and_negative_priorities(self) -> None:
        queue = StablePriorityQueue()
        queue.push("zero", 0)
        queue.push("neg", -2.5)
        queue.push("half", 0.5)
        queue.push("big", 1e9)
        self.assertEqual(drain(queue), ["neg", "zero", "half", "big"])

    def test_int_and_float_equal_values_tie(self) -> None:
        queue = StablePriorityQueue()
        queue.push("float-first", 1.0)
        queue.push("int-second", 1)
        self.assertEqual(drain(queue), ["float-first", "int-second"])

    def test_infinite_priorities_order(self) -> None:
        queue = StablePriorityQueue()
        queue.push("inf", float("inf"))
        queue.push("ninf", float("-inf"))
        queue.push("finite", 0)
        self.assertEqual(drain(queue), ["ninf", "finite", "inf"])


class TestErrors(unittest.TestCase):
    def test_pop_empty_raises(self) -> None:
        with self.assertRaises(IndexError):
            StablePriorityQueue().pop()

    def test_peek_empty_raises(self) -> None:
        with self.assertRaises(IndexError):
            StablePriorityQueue().peek()

    def test_pop_after_drain_raises(self) -> None:
        queue = StablePriorityQueue()
        queue.push("only", 1)
        queue.pop()
        with self.assertRaises(IndexError):
            queue.pop()

    def test_non_numeric_priority_raises_type_error(self) -> None:
        queue = StablePriorityQueue()
        for bad in ("1", None, [1], 1 + 0j):
            with self.subTest(priority=bad), self.assertRaises(TypeError):
                queue.push("x", bad)  # type: ignore[arg-type]
        self.assertEqual(len(queue), 0)

    def test_bool_priority_raises_type_error(self) -> None:
        queue = StablePriorityQueue()
        for bad in (True, False):
            with self.subTest(priority=bad), self.assertRaises(TypeError):
                queue.push("x", bad)
        self.assertEqual(len(queue), 0)

    def test_nan_priority_raises_value_error(self) -> None:
        queue = StablePriorityQueue()
        with self.assertRaises(ValueError):
            queue.push("x", float("nan"))
        self.assertEqual(len(queue), 0)

    def test_failed_push_does_not_disturb_order(self) -> None:
        queue = StablePriorityQueue()
        queue.push("a", 1)
        with self.assertRaises(ValueError):
            queue.push("bad", float("nan"))
        queue.push("b", 1)
        self.assertEqual(drain(queue), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
