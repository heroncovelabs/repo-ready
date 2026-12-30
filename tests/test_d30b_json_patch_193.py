from __future__ import annotations

import copy

import pytest

from repo_ready.d30b_json_patch_193 import (
    JsonPatchError,
    Operation,
    PatchTestFailure,
    apply_patch,
    parse_operation,
    parse_patch,
    parse_pointer,
)


# --- pointers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("pointer", "tokens"),
    [
        ("", ()),
        ("/", ("",)),
        ("/a", ("a",)),
        ("/a/0/b", ("a", "0", "b")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("//", ("", "")),
    ],
)
def test_parse_pointer(pointer, tokens):
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "a/b", "/a~", "/a~2", "/~", "/x/~a", None, 1])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


# --- operation parsing ------------------------------------------------------


def test_parse_operation_round_trip():
    record = {"op": "add", "path": "/a", "value": [1, {"b": None}]}
    operation = parse_operation(record)
    assert operation == Operation("add", "/a", [1, {"b": None}])
    assert operation.tokens == ("a",)
    assert operation.to_dict() == record


def test_remove_to_dict_has_no_value():
    assert parse_operation({"op": "remove", "path": "/a"}).to_dict() == {"op": "remove", "path": "/a"}


def test_value_may_be_null():
    assert parse_operation({"op": "replace", "path": "/a", "value": None}).value is None


@pytest.mark.parametrize(
    "record",
    [
        None,
        [],
        "add",
        {},
        {"path": "/a"},
        {"op": "add"},
        {"op": "add", "path": "/a"},
        {"op": "replace", "path": "/a"},
        {"op": "test", "path": "/a"},
        {"op": "remove", "path": "/a", "value": 1},
        {"op": "move", "path": "/a", "from": "/b"},
        {"op": "copy", "path": "/a", "from": "/b"},
        {"op": "ADD", "path": "/a", "value": 1},
        {"op": "", "path": "/a", "value": 1},
        {"op": 1, "path": "/a", "value": 1},
        {"op": "add", "path": 3, "value": 1},
        {"op": "add", "path": "a", "value": 1},
        {"op": "add", "path": "/a", "value": 1, "extra": True},
        {"op": "add", "path": "/a", "value": float("nan")},
        {"op": "add", "path": "/a", "value": float("inf")},
        {"op": "add", "path": "/a", "value": {1: "x"}},
        {"op": "add", "path": "/a", "value": (1, 2)},
        {"op": "add", "path": "/a", "value": {1, 2}},
        {"op": "add", "path": "/a", "value": [b"bytes"]},
        {1: "add", "op": "add", "path": "/a", "value": 1},
    ],
)
def test_parse_operation_rejects_malformed(record):
    with pytest.raises(JsonPatchError):
        parse_operation(record)


def test_operation_constructor_validates():
    with pytest.raises(JsonPatchError):
        Operation("add", "/a")
    with pytest.raises(JsonPatchError):
        Operation("noop", "/a", 1)


@pytest.mark.parametrize("patch", [None, {"op": "add"}, "[]", 5])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(JsonPatchError):
        parse_patch(patch)


def test_parse_patch_reports_index():
    with pytest.raises(JsonPatchError, match="operation 1"):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


def test_parse_patch_empty_and_order():
    assert parse_patch([]) == ()
    ops = parse_patch(
        [
            {"op": "test", "path": "/a", "value": 1},
            Operation("remove", "/a"),
            {"op": "add", "path": "/b", "value": 2},
        ]
    )
    assert [op.op for op in ops] == ["test", "remove", "add"]


# --- apply: happy paths -----------------------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1, 2]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_add_object_member_and_overwrite():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_array_positions():
    doc = {"xs": [1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]) == {"xs": [0, 1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/1", "value": 9}]) == {"xs": [1, 9, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]) == {"xs": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]) == {"xs": [1, 2, 3]}


def test_add_to_empty_containers():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]) == ["x"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]) == ["x"]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_nested_and_escaped_keys():
    doc = {"a": {"b": {}}}
    patch = [
        {"op": "add", "path": "/a/b/c~1d", "value": 1},
        {"op": "add", "path": "/a/b/e~0f", "value": 2},
    ]
    assert apply_patch(doc, patch) == {"a": {"b": {"c/d": 1, "e~f": 2}}}


def test_remove_object_and_array():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]) == [1, 3]
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]) == [1, 2]
    assert apply_patch([1], [{"op": "remove", "path": "/0"}]) == []


def test_replace_object_and_array():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": [1]}]) == {"a": [1]}
    assert apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": None}]) == [1, None]


def test_root_operations():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]) == [1]
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": "s"}]) == "s"
    assert apply_patch(5, [{"op": "test", "path": "", "value": 5}]) == 5


def test_test_operation_passes():
    doc = {"a": [1, {"b": "c"}], "n": 1, "f": True, "z": None}
    patch = [
        {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
        {"op": "test", "path": "/a/1/b", "value": "c"},
        {"op": "test", "path": "/n", "value": 1.0},
        {"op": "test", "path": "/f", "value": True},
        {"op": "test", "path": "/z", "value": None},
    ]
    assert apply_patch(doc, patch) == doc


def test_operations_apply_sequentially():
    patch = [
        {"op": "add", "path": "/xs", "value": []},
        {"op": "add", "path": "/xs/-", "value": "a"},
        {"op": "add", "path": "/xs/0", "value": "b"},
        {"op": "test", "path": "/xs", "value": ["b", "a"]},
        {"op": "remove", "path": "/xs/1"},
        {"op": "replace", "path": "/xs/0", "value": "c"},
    ]
    assert apply_patch({}, patch) == {"xs": ["c"]}


def test_added_value_is_copied():
    value = {"k": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
    value["k"].append(2)
    assert result == {"a": {"k": [1]}}


def test_accepts_operation_objects():
    assert apply_patch({"a": 1}, [Operation("replace", "/a", 2)]) == {"a": 2}


# --- apply: failures and atomicity ------------------------------------------


@pytest.mark.parametrize(
    ("doc", "value"),
    [
        ({"a": 1}, True),
        ({"a": True}, 1),
        ({"a": 0}, False),
        ({"a": None}, 0),
        ({"a": "1"}, 1),
        ({"a": [1, 2]}, [2, 1]),
        ({"a": [1]}, [1, 1]),
        ({"a": {"x": 1}}, {"x": 1, "y": 2}),
        ({"a": {"x": 1}}, {"x": True}),
        ({"a": []}, {}),
    ],
)
def test_test_operation_type_strict_mismatch(doc, value):
    with pytest.raises(PatchTestFailure, match="operation 0"):
        apply_patch(doc, [{"op": "test", "path": "/a", "value": value}])


@pytest.mark.parametrize(
    ("doc", "operation"),
    [
        ({}, {"op": "remove", "path": "/missing"}),
        ({}, {"op": "replace", "path": "/missing", "value": 1}),
        ({}, {"op": "test", "path": "/missing", "value": 1}),
        ({}, {"op": "add", "path": "/a/b", "value": 1}),
        ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}),
        ({"a": "str"}, {"op": "add", "path": "/a/0", "value": 1}),
        ([1, 2], {"op": "add", "path": "/3", "value": 1}),
        ([1, 2], {"op": "add", "path": "/01", "value": 1}),
        ([1, 2], {"op": "add", "path": "/-1", "value": 1}),
        ([1, 2], {"op": "add", "path": "/+1", "value": 1}),
        ([1, 2], {"op": "add", "path": "/1.0", "value": 1}),
        ([1, 2], {"op": "add", "path": "/ 1", "value": 1}),
        ([1, 2], {"op": "add", "path": "/1\n", "value": 1}),
        ([1, 2], {"op": "add", "path": "/", "value": 1}),
        ([1, 2], {"op": "remove", "path": "/2"}),
        ([1, 2], {"op": "remove", "path": "/-"}),
        ([1, 2], {"op": "replace", "path": "/2", "value": 1}),
        ([1, 2], {"op": "replace", "path": "/-", "value": 1}),
        ([1, 2], {"op": "test", "path": "/-", "value": 1}),
        ([], {"op": "remove", "path": "/0"}),
        ([[1]], {"op": "add", "path": "/1/0", "value": 1}),
        ([[1]], {"op": "add", "path": "/-/0", "value": 1}),
        ({"a": 1}, {"op": "remove", "path": ""}),
    ],
)
def test_invalid_targets_raise(doc, operation):
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [operation])


@pytest.mark.parametrize("doc", [float("nan"), {"a": float("inf")}, {1: "x"}, (1,), object()])
def test_rejects_non_json_document(doc):
    with pytest.raises(JsonPatchError, match="document"):
        apply_patch(doc, [])


def test_failure_is_atomic_and_input_untouched():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "replace", "path": "/missing", "value": 0},
    ]
    with pytest.raises(JsonPatchError, match="operation 2"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failed_test_rolls_back():
    doc = {"version": 1, "items": []}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/items/-", "value": "x"},
        {"op": "test", "path": "/version", "value": 2},
    ]
    with pytest.raises(PatchTestFailure):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_malformed_later_operation_prevents_any_change():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}])
    assert doc == {"a": 1}


def test_success_does_not_mutate_input():
    doc = {"a": [1]}
    result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
    assert result == {"a": [1, 2]}
    assert doc == {"a": [1]}


def test_deterministic_repeated_application():
    doc = {"b": 1, "a": [3, 1, 2]}
    patch = [{"op": "add", "path": "/c", "value": {"y": 1, "x": 2}}, {"op": "remove", "path": "/a/0"}]
    results = [apply_patch(doc, patch) for _ in range(3)]
    assert all(r == results[0] for r in results)
    assert list(results[0]) == ["b", "a", "c"]
