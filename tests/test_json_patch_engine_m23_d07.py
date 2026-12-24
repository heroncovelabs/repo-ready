"""Tests for the RFC 6902 JSON Patch engine."""

from __future__ import annotations

import copy

import pytest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_json_patch,
    parse_json_pointer,
    resolve_pointer,
)


def _op(op: str, path: str, **extra: object) -> dict[str, object]:
    return {"op": op, "path": path, **extra}


@pytest.mark.parametrize(
    ("pointer", "tokens"),
    [
        ("", []),
        ("/", [""]),
        ("/a/0", ["a", "0"]),
        ("/a~1b/m~0n", ["a/b", "m~n"]),
        ("/~01", ["~1"]),
    ],
)
def test_parse_pointer(pointer: str, tokens: list[str]) -> None:
    assert parse_json_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "/~", "/~2", "/a~", None, 3])
def test_parse_pointer_rejects_malformed(pointer: object) -> None:
    with pytest.raises(JsonPointerError):
        parse_json_pointer(pointer)


def test_resolve_pointer_traverses_and_returns_a_copy() -> None:
    document = {"a/b": [{"m~n": [1]}]}
    found = resolve_pointer(document, "/a~1b/0/m~0n")
    assert found == [1]
    found.append(2)
    assert document == {"a/b": [{"m~n": [1]}]}


@pytest.mark.parametrize(
    ("document", "operation", "expected"),
    [
        ({"a": 1}, _op("add", "/b", value=2), {"a": 1, "b": 2}),
        ({"a": 1}, _op("add", "/a", value=2), {"a": 2}),
        ([1, 3], _op("add", "/1", value=2), [1, 2, 3]),
        ([1], _op("add", "/1", value=2), [1, 2]),
        ([1], _op("add", "/-", value=2), [1, 2]),
        ({"a": 1}, _op("add", "", value=[0]), [0]),
        ({"a": 1, "b": 2}, _op("remove", "/a"), {"b": 2}),
        ([1, 2, 3], _op("remove", "/1"), [1, 3]),
        ({"a": [1, 2]}, _op("replace", "/a/0", value=9), {"a": [9, 2]}),
        ({"a": 1}, _op("replace", "", value=None), None),
        ({"a": {"b": 1}, "c": {}}, _op("move", "/c/d", **{"from": "/a/b"}),
         {"a": {}, "c": {"d": 1}}),
        ([1, 2, 3], _op("move", "/-", **{"from": "/0"}), [2, 3, 1]),
        ({"a": {"b": 1}}, _op("move", "", **{"from": "/a"}), {"b": 1}),
        ({"a": 1}, _op("move", "/a", **{"from": "/a"}), {"a": 1}),
        ({"a": 1}, _op("move", "", **{"from": ""}), {"a": 1}),
        ({"ab": 1}, _op("move", "/abc", **{"from": "/ab"}), {"abc": 1}),
        ({"a": [1]}, _op("copy", "/b", **{"from": "/a"}), {"a": [1], "b": [1]}),
        ({"a": 1}, _op("copy", "/c", **{"from": ""}), {"a": 1, "c": {"a": 1}}),
        ({"a": [1, {"b": None}]}, _op("test", "/a", value=[1.0, {"b": None}]),
         {"a": [1, {"b": None}]}),
        ({"a/b": 1, "m~n": 2}, _op("remove", "/a~1b"), {"m~n": 2}),
        ({"m~n": 2}, _op("replace", "/m~0n", value=3), {"m~n": 3}),
    ],
)
def test_operations(document: object, operation: dict, expected: object) -> None:
    original = copy.deepcopy(document)
    assert apply_json_patch(document, [operation]) == expected
    assert document == original


def test_copied_and_added_values_are_independent() -> None:
    value = {"items": []}
    patch = [
        _op("add", "/a", value=value),
        _op("copy", "/b", **{"from": "/a"}),
        _op("add", "/b/items/-", value=1),
    ]
    assert apply_json_patch({}, patch) == {"a": {"items": []}, "b": {"items": [1]}}
    assert value == {"items": []}


def test_shared_input_objects_are_edited_independently() -> None:
    shared: list[int] = []
    result = apply_json_patch({"a": shared, "b": shared}, [_op("add", "/a/-", value=1)])
    assert result == {"a": [1], "b": []}
    assert shared == []


def test_failed_test_rolls_back() -> None:
    document = {"a": [1], "b": 2}
    patch = [
        _op("add", "/a/-", value=3),
        _op("remove", "/b"),
        _op("test", "/a/0", value=99),
    ]
    with pytest.raises(JsonPatchTestFailed, match="operation 2"):
        apply_json_patch(document, patch)
    assert document == {"a": [1], "b": 2}
    assert patch[0] == _op("add", "/a/-", value=3)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [(1, True), (True, 1), (0, False), ("1", 1), ([1], [1, 2]), ({"a": 1}, {"b": 1})],
)
def test_test_is_type_strict(actual: object, expected: object) -> None:
    with pytest.raises(JsonPatchTestFailed):
        apply_json_patch({"v": actual}, [_op("test", "/v", value=expected)])


@pytest.mark.parametrize("token", ["01", "-1", "+1", "1.0", "x", "", " 1", "\u0661"])
def test_invalid_array_index(token: str) -> None:
    for operation in (_op("add", f"/{token}", value=0), _op("remove", f"/{token}")):
        with pytest.raises(JsonPointerError, match="invalid array index"):
            apply_json_patch([1, 2], [operation])


@pytest.mark.parametrize(
    "operation",
    [
        _op("add", "/3", value=0),
        _op("add", "/" + "9" * 5000, value=0),
        _op("remove", "/2"),
        _op("remove", "/-"),
        _op("replace", "/2", value=0),
        _op("test", "/-", value=0),
        _op("copy", "/0", **{"from": "/2"}),
    ],
)
def test_out_of_range_index(operation: dict) -> None:
    with pytest.raises(JsonPointerError):
        apply_json_patch([1, 2], [operation])


@pytest.mark.parametrize(
    "operation",
    [
        _op("add", "/x/y", value=0),
        _op("add", "/s/y", value=0),
        _op("remove", "/x"),
        _op("remove", "/s/0"),
        _op("replace", "/x", value=0),
        _op("replace", "/x/y", value=0),
        _op("test", "/x", value=None),
        _op("move", "/y", **{"from": "/x"}),
        _op("move", "/x", **{"from": "/x"}),
        _op("move", "/x/y", **{"from": "/n"}),
        _op("copy", "/y", **{"from": "/x"}),
    ],
)
def test_missing_location_or_parent(operation: dict) -> None:
    document = {"s": "text", "n": 1}
    with pytest.raises(JsonPointerError):
        apply_json_patch(document, [operation])
    assert document == {"s": "text", "n": 1}


@pytest.mark.parametrize(("source", "path"), [("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a")])
def test_move_into_descendant(source: str, path: str) -> None:
    document = {"a": {"b": {}}}
    with pytest.raises(JsonPatchError, match="descendant"):
        apply_json_patch(document, [_op("move", path, **{"from": source})])
    assert document == {"a": {"b": {}}}


@pytest.mark.parametrize(
    "patch",
    [
        None,
        "[]",
        {"op": "remove", "path": "/a"},
        [1],
        [{"path": "/a"}],
        [{"op": "merge", "path": "/a"}],
        [{"op": "remove"}],
        [{"op": "add", "path": "/a"}],
        [{"op": "replace", "path": "/a"}],
        [{"op": "test", "path": "/a"}],
        [{"op": "move", "path": "/a"}],
        [{"op": "copy", "path": "/a"}],
        [{"op": "remove", "path": ""}],
    ],
)
def test_malformed_patch(patch: object) -> None:
    with pytest.raises(JsonPatchError):
        apply_json_patch({"a": 1}, patch)


def test_empty_patch_returns_a_copy() -> None:
    document = {"a": [1]}
    result = apply_json_patch(document, [])
    assert result == document
    assert result is not document
    assert result["a"] is not document["a"]
