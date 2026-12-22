import unittest

from repo_ready.priority_task_queue_stable import (
    StableMinPriorityQueue,
    validate_priority,
)


class TestStableMinPriorityQueueBasics(unittest.TestCase):
    def test_new_queue_is_empty(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        self.assertEqual(len(queue), 0)
        self.assertFalse(queue)

    def test_push_makes_queue_truthy_and_counts_items(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("a", 1)
        queue.push("b", 2)
        self.assertEqual(len(queue), 2)
        self.assertTrue(queue)

    def test_pop_returns_smallest_priority_first(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("low", 10)
        queue.push("high", 1)
        queue.push("mid", 5)
        self.assertEqual([queue.pop(), queue.pop(), queue.pop()], ["high", "mid", "low"])

    def test_pop_decreases_length_until_empty(self) -> None:
        queue: StableMinPriorityQueue[int] = StableMinPriorityQueue()
        for value in range(3):
            queue.push(value, value)
        queue.pop()
        self.assertEqual(len(queue), 2)
        queue.pop()
        queue.pop()
        self.assertEqual(len(queue), 0)
        self.assertFalse(queue)

    def test_peek_returns_next_item_without_removing_it(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("second", 2)
        queue.push("first", 1)
        self.assertEqual(queue.peek(), "first")
        self.assertEqual(queue.peek(), "first")
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue.pop(), "first")

    def test_peek_matches_pop_for_ties(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("x", 3)
        queue.push("y", 3)
        self.assertEqual(queue.peek(), queue.pop())

    def test_negative_and_zero_priorities_order_correctly(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("zero", 0)
        queue.push("negative", -5)
        queue.push("positive", 3)
        self.assertEqual([queue.pop(), queue.pop(), queue.pop()], ["negative", "zero", "positive"])

    def test_float_priorities_are_supported(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("b", 0.5)
        queue.push("a", 0.25)
        queue.push("c", 1.0)
        self.assertEqual([queue.pop(), queue.pop(), queue.pop()], ["a", "b", "c"])

    def test_int_and_float_priorities_interoperate(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("int-two", 2)
        queue.push("float-one-half", 1.5)
        queue.push("float-two", 2.0)
        self.assertEqual([queue.pop(), queue.pop(), queue.pop()], ["float-one-half", "int-two", "float-two"])

    def test_infinite_priorities_are_allowed_and_ordered(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("inf", float("inf"))
        queue.push("neg-inf", float("-inf"))
        queue.push("finite", 0)
        self.assertEqual([queue.pop(), queue.pop(), queue.pop()], ["neg-inf", "finite", "inf"])

    def test_any_object_can_be_queued_without_being_compared(self) -> None:
        class Opaque:
            # No ordering defined: the queue must never compare items.
            pass

        first = Opaque()
        second = Opaque()
        queue: StableMinPriorityQueue[Opaque] = StableMinPriorityQueue()
        queue.push(first, 1)
        queue.push(second, 1)
        self.assertIs(queue.pop(), first)
        self.assertIs(queue.pop(), second)

    def test_none_is_a_valid_item(self) -> None:
        queue: StableMinPriorityQueue[None] = StableMinPriorityQueue()
        queue.push(None, 1)
        queue.push(None, 0)
        self.assertEqual(len(queue), 2)
        self.assertIsNone(queue.pop())
        self.assertIsNone(queue.pop())
        self.assertEqual(len(queue), 0)

    def test_duplicate_items_are_kept_separately(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("same", 2)
        queue.push("same", 1)
        queue.push("same", 2)
        self.assertEqual(len(queue), 3)
        self.assertEqual([queue.pop(), queue.pop(), queue.pop()], ["same", "same", "same"])


class TestStableMinPriorityQueueFifoTies(unittest.TestCase):
    def test_equal_priorities_pop_in_insertion_order(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        for name in ["first", "second", "third", "fourth"]:
            queue.push(name, 7)
        self.assertEqual(
            [queue.pop() for _ in range(4)],
            ["first", "second", "third", "fourth"],
        )

    def test_ties_preserve_order_within_each_priority_level(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("b1", 2)
        queue.push("a1", 1)
        queue.push("b2", 2)
        queue.push("a2", 1)
        queue.push("b3", 2)
        queue.push("a3", 1)
        self.assertEqual(
            [queue.pop() for _ in range(6)],
            ["a1", "a2", "a3", "b1", "b2", "b3"],
        )

    def test_ties_stay_fifo_after_interleaved_pops(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("first", 5)
        queue.push("second", 5)
        self.assertEqual(queue.pop(), "first")
        queue.push("third", 5)
        self.assertEqual(queue.pop(), "second")
        self.assertEqual(queue.pop(), "third")

    def test_newer_item_with_higher_priority_does_not_jump_ahead(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("old", 1)
        queue.push("new", 2)
        self.assertEqual(queue.pop(), "old")
        self.assertEqual(queue.pop(), "new")

    def test_fifo_holds_for_float_ties(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("one", 1.0)
        queue.push("also-one", 1)
        queue.push("still-one", 1.0)
        self.assertEqual(
            [queue.pop(), queue.pop(), queue.pop()],
            ["one", "also-one", "still-one"],
        )

    def test_large_tie_group_is_fifo(self) -> None:
        queue: StableMinPriorityQueue[int] = StableMinPriorityQueue()
        for value in range(500):
            queue.push(value, 0)
        self.assertEqual([queue.pop() for _ in range(500)], list(range(500)))

    def test_output_is_deterministic_across_instances(self) -> None:
        operations = [(f"item{i}", i % 3) for i in range(30)]

        def run() -> list[str]:
            queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
            for item, priority in operations:
                queue.push(item, priority)
            return [queue.pop() for _ in range(len(operations))]

        self.assertEqual(run(), run())


class TestStableMinPriorityQueueErrors(unittest.TestCase):
    def test_pop_on_empty_queue_raises_index_error(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        with self.assertRaises(IndexError):
            queue.pop()

    def test_peek_on_empty_queue_raises_index_error(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        with self.assertRaises(IndexError):
            queue.peek()

    def test_pop_after_draining_raises_index_error(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("only", 1)
        self.assertEqual(queue.pop(), "only")
        with self.assertRaises(IndexError):
            queue.pop()

    def test_peek_after_draining_raises_index_error(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("only", 1)
        queue.pop()
        with self.assertRaises(IndexError):
            queue.peek()

    def test_string_priority_is_rejected(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        with self.assertRaises(TypeError):
            queue.push("x", "1")  # type: ignore[arg-type]

    def test_none_priority_is_rejected(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        with self.assertRaises(TypeError):
            queue.push("x", None)  # type: ignore[arg-type]

    def test_bool_priority_is_rejected(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        with self.assertRaises(TypeError):
            queue.push("x", True)  # type: ignore[arg-type]

    def test_nan_priority_is_rejected(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        with self.assertRaises(ValueError):
            queue.push("x", float("nan"))

    def test_rejected_push_does_not_change_queue(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("keep", 1)
        for bad in ("x", None, True, float("nan")):
            with self.assertRaises((TypeError, ValueError)):
                queue.push("bad", bad)  # type: ignore[arg-type]
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue.pop(), "keep")

    def test_rejected_push_does_not_consume_tie_order(self) -> None:
        queue: StableMinPriorityQueue[str] = StableMinPriorityQueue()
        queue.push("a", 1)
        with self.assertRaises(TypeError):
            queue.push("bad", "1")  # type: ignore[arg-type]
        queue.push("b", 1)
        self.assertEqual([queue.pop(), queue.pop()], ["a", "b"])


class TestValidatePriority(unittest.TestCase):
    def test_accepts_int_and_float(self) -> None:
        self.assertEqual(validate_priority(0), 0)
        self.assertEqual(validate_priority(-3), -3)
        self.assertEqual(validate_priority(2.5), 2.5)
        self.assertEqual(validate_priority(float("inf")), float("inf"))

    def test_returns_value_unchanged(self) -> None:
        value = 4.25
        self.assertIs(validate_priority(value), value)

    def test_rejects_non_numeric_types(self) -> None:
        for bad in ("1", b"1", [1], (1,), {"p": 1}, None, 1 + 0j):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    validate_priority(bad)

    def test_rejects_bool(self) -> None:
        for bad in (True, False):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    validate_priority(bad)

    def test_type_error_message_names_type_not_value(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            validate_priority("secret-value")
        self.assertIn("str", str(ctx.exception))
        self.assertNotIn("secret-value", str(ctx.exception))

    def test_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            validate_priority(float("nan"))


if __name__ == "__main__":
    unittest.main()
