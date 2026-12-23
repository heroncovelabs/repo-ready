"""Unit tests for the FIFO-stable min-priority queue."""

import pytest

from repo_ready.priority_task_queue_stable_a23p2_d23m2_106 import (
    EmptyQueueError,
    StablePriorityQueue,
)


def test_new_queue_is_empty() -> None:
    q = StablePriorityQueue()
    assert len(q) == 0
    assert not q


def test_push_makes_queue_truthy_and_counts_items() -> None:
    q = StablePriorityQueue()
    q.push("a", 1)
    q.push("b", 2)
    assert len(q) == 2
    assert bool(q)


def test_pop_returns_lowest_priority_first() -> None:
    q = StablePriorityQueue()
    q.push("mid", 5)
    q.push("low-value", 1)
    q.push("high", 9)
    assert q.pop() == "low-value"
    assert q.pop() == "mid"
    assert q.pop() == "high"


def test_equal_priorities_pop_in_insertion_order() -> None:
    q = StablePriorityQueue()
    for name in ["first", "second", "third", "fourth"]:
        q.push(name, 3)
    assert [q.pop() for _ in range(4)] == ["first", "second", "third", "fourth"]


def test_fifo_within_group_while_other_priorities_interleave() -> None:
    q = StablePriorityQueue()
    q.push("a1", 2)
    q.push("b1", 1)
    q.push("a2", 2)
    q.push("b2", 1)
    q.push("c1", 3)
    q.push("a3", 2)
    assert [q.pop() for _ in range(6)] == ["b1", "b2", "a1", "a2", "a3", "c1"]


def test_stability_holds_after_interleaved_pops() -> None:
    q = StablePriorityQueue()
    q.push("x1", 1)
    q.push("x2", 1)
    assert q.pop() == "x1"
    q.push("x3", 1)
    q.push("y", 0)
    assert q.pop() == "y"
    assert q.pop() == "x2"
    assert q.pop() == "x3"


def test_float_and_int_priorities_compare_numerically() -> None:
    q = StablePriorityQueue()
    q.push("two-point-five", 2.5)
    q.push("two", 2)
    q.push("two-again", 2)
    q.push("negative", -0.5)
    assert [q.pop() for _ in range(4)] == ["negative", "two", "two-again", "two-point-five"]


def test_int_and_float_equal_values_are_same_priority_fifo() -> None:
    q = StablePriorityQueue()
    q.push("int-one", 1)
    q.push("float-one", 1.0)
    assert q.pop() == "int-one"
    assert q.pop() == "float-one"


def test_items_are_never_compared() -> None:
    class Unorderable:
        pass

    q = StablePriorityQueue()
    q.push(Unorderable(), 1)
    q.push(Unorderable(), 1)
    q.push(None, 1)
    assert q.pop().__class__ is Unorderable
    assert q.pop().__class__ is Unorderable
    assert q.pop() is None


def test_none_and_falsy_items_are_stored_correctly() -> None:
    q = StablePriorityQueue()
    q.push(0, 1)
    q.push("", 1)
    q.push(None, 1)
    assert [q.pop(), q.pop(), q.pop()] == [0, "", None]


def test_peek_returns_next_item_without_removing() -> None:
    q = StablePriorityQueue()
    q.push("b", 2)
    q.push("a", 1)
    assert q.peek() == "a"
    assert len(q) == 2
    assert q.pop() == "a"
    assert q.peek() == "b"


def test_peek_respects_fifo_for_equal_priorities() -> None:
    q = StablePriorityQueue()
    q.push("first", 4)
    q.push("second", 4)
    assert q.peek() == "first"
    assert q.pop() == "first"
    assert q.peek() == "second"


def test_pop_empty_raises_empty_queue_error() -> None:
    q = StablePriorityQueue()
    with pytest.raises(EmptyQueueError, match="empty"):
        q.pop()


def test_peek_empty_raises_empty_queue_error() -> None:
    q = StablePriorityQueue()
    with pytest.raises(EmptyQueueError, match="empty"):
        q.peek()


def test_empty_queue_error_is_index_error() -> None:
    assert issubclass(EmptyQueueError, IndexError)


def test_pop_after_draining_raises() -> None:
    q = StablePriorityQueue()
    q.push("only", 1)
    assert q.pop() == "only"
    assert not q
    with pytest.raises(EmptyQueueError):
        q.pop()


def test_clear_removes_all_items() -> None:
    q = StablePriorityQueue()
    q.push("a", 1)
    q.push("b", 2)
    q.clear()
    assert len(q) == 0
    assert not q
    with pytest.raises(EmptyQueueError):
        q.peek()


def test_queue_works_after_clear_with_fifo_order() -> None:
    q = StablePriorityQueue()
    q.push("old", 1)
    q.clear()
    q.push("new1", 1)
    q.push("new2", 1)
    assert q.pop() == "new1"
    assert q.pop() == "new2"


def test_clear_on_empty_queue_is_noop() -> None:
    q = StablePriorityQueue()
    q.clear()
    assert len(q) == 0


def test_boundary_zero_and_negative_priorities() -> None:
    q = StablePriorityQueue()
    q.push("zero", 0)
    q.push("neg", -10)
    q.push("pos", 10)
    assert [q.pop(), q.pop(), q.pop()] == ["neg", "zero", "pos"]


def test_infinite_priorities_are_ordered() -> None:
    q = StablePriorityQueue()
    q.push("inf", float("inf"))
    q.push("ninf", float("-inf"))
    q.push("finite", 1e300)
    assert [q.pop(), q.pop(), q.pop()] == ["ninf", "finite", "inf"]


def test_large_number_of_equal_priority_items_stays_fifo() -> None:
    q = StablePriorityQueue()
    for i in range(500):
        q.push(i, 7)
    assert [q.pop() for _ in range(500)] == list(range(500))


def test_push_rejects_string_priority() -> None:
    q = StablePriorityQueue()
    with pytest.raises(TypeError, match="str"):
        q.push("x", "1")  # type: ignore[arg-type]


def test_push_rejects_none_priority() -> None:
    q = StablePriorityQueue()
    with pytest.raises(TypeError, match="NoneType"):
        q.push("x", None)  # type: ignore[arg-type]


def test_push_rejects_bool_priority() -> None:
    q = StablePriorityQueue()
    with pytest.raises(TypeError, match="bool"):
        q.push("x", True)  # type: ignore[arg-type]


def test_push_rejects_nan_priority() -> None:
    q = StablePriorityQueue()
    with pytest.raises(ValueError, match="NaN"):
        q.push("x", float("nan"))


def test_rejected_push_does_not_change_queue() -> None:
    q = StablePriorityQueue()
    q.push("keep", 1)
    with pytest.raises(TypeError):
        q.push("bad", "2")  # type: ignore[arg-type]
    assert len(q) == 1
    assert q.pop() == "keep"
    assert not q
