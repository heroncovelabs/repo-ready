import copy

import pytest

from repo_ready.d30b_json_patch_213 import (
    MISSING,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- happy paths -----------------------------------------------------------


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_existing_member_replaces_value_keeping_order():
    result = apply_patch({"a": 1, "b": 2}, [{"op": "add", "path": "/a", "value": 9}])
    assert list(result.items()) == [("a", 9), ("b", 2)]


def test_add_array_insert_and_append():
    doc = {"xs": [1, 3]}
    patch = [
        {"op": "add", "path": "/xs/1", "value": 2},
        {"op": "add", "path": "/xs/3", "value": 4},
        {"op": "add", "path": "/xs/-", "value": 5},
        {"op": "add", "path": "/xs/0", "value": 0},
    ]
    assert apply_patch(doc, patch) == {"xs": [0, 1, 2, 3, 4, 5]}


def test_add_into_empty_containers():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]) == ["x"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]) == ["x"]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_remove_member_and_element():
    doc = {"a": 1, "b": [1, 2, 3]}
    patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
    assert apply_patch(doc, patch) == {"b": [1, 3]}


def test_replace_member_element_and_root():
    doc = {"a": {"b": [1, 2]}}
    patch = [
        {"op": "replace", "path": "/a/b/0", "value": None},
        {"op": "replace", "path": "/a/b", "value": {"c": True}},
    ]
    assert apply_patch(doc, patch) == {"a": {"b": {"c": True}}}
    assert apply_patch(doc, [{"op": "replace", "path": "", "value": [1]}]) == [1]
    assert apply_patch(doc, [{"op": "add", "path": "", "value": "s"}]) == "s"


def test_test_operation_passes():
    doc = {"a": {"x": 1, "y": [1.0, "s", None]}}
    patch = [
        {"op": "test", "path": "/a", "value": {"y": [1, "s", None], "x": 1.0}},
        {"op": "test", "path": "", "value": doc},
        {"op": "test", "path": "/a/y/2", "value": None},
    ]
    assert apply_patch(doc, patch) == doc


def test_nested_paths_and_escapes():
    doc = {"a/b": {"m~n": [0]}}
    result = apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n/0", "value": 7}])
    assert result == {"a/b": {"m~n": [7]}}


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1, {"b": 2}]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_accepts_patch_operation_instances_and_tuple():
    patch = (PatchOperation("add", "/a", 1), {"op": "test", "path": "/a", "value": 1})
    assert apply_patch({}, patch) == {"a": 1}


def test_operations_apply_in_order():
    patch = [
        {"op": "add", "path": "/a", "value": 1},
        {"op": "replace", "path": "/a", "value": 2},
        {"op": "test", "path": "/a", "value": 2},
        {"op": "remove", "path": "/a"},
    ]
    assert apply_patch({}, patch) == {}


def test_scalar_and_null_documents():
    assert apply_patch(None, [{"op": "test", "path": "", "value": None}]) is None
    assert apply_patch(5, [{"op": "replace", "path": "", "value": 6}]) == 6


# --- atomicity and isolation ----------------------------------------------


def test_input_document_never_mutated():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 2}])
    assert doc == snapshot


def test_failure_rolls_back_all_operations():
    doc = {"a": [1, 2], "b": 1}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "remove", "path": "/a/0"},
        {"op": "add", "path": "/c", "value": 3},
        {"op": "test", "path": "/b", "value": 2},
    ]
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(doc, patch)
    assert excinfo.value.index == 2
    assert "operation 2" in str(excinfo.value)
    assert doc == snapshot


def test_result_does_not_alias_patch_values():
    value = {"inner": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    value["inner"].append(2)
    assert result == {"v": {"inner": [1]}}


# --- test operation semantics ---------------------------------------------


@pytest.mark.parametrize(
    "actual, expected",
    [
        (True, 1),
        (1, True),
        (False, 0),
        (0, None),
        ("1", 1),
        ([1, 2], [2, 1]),
        ([1], [1, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": 1}, {"a": True}),
        ([], {}),
    ],
)
def test_test_operation_fails_on_mismatch(actual, expected):
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"x": actual}, [{"op": "test", "path": "/x", "value": expected}])


# --- pointers --------------------------------------------------------------


@pytest.mark.parametrize(
    "pointer, tokens",
    [
        ("", ()),
        ("/", ("",)),
        ("/a/b", ("a", "b")),
        ("/a//b", ("a", "", "b")),
        ("/~01", ("~1",)),
        ("/~1~0", ("/~",)),
        ("/a\n", ("a\n",)),
    ],
)
def test_parse_pointer(pointer, tokens):
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "a/b", "/~", "/~2", "/a~", "/~x", 1, None])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


# --- invalid patches -------------------------------------------------------


@pytest.mark.parametrize(
    "patch",
    [
        {"op": "add", "path": "/a", "value": 1},
        "add",
        None,
        iter([]),
    ],
)
def test_patch_must_be_a_list(patch):
    with pytest.raises(JsonPatchError, match="patch must be a list"):
        apply_patch({}, patch)


@pytest.mark.parametrize(
    "record, message",
    [
        ("op", "must be a mapping"),
        (["add", "/a"], "must be a mapping"),
        ({"path": "/a", "value": 1}, "missing 'op'"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "move", "path": "/a"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unknown member"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": None, "path": "/a"}, "unsupported op"),
        ({"op": "add", "path": 3, "value": 1}, "path must be a string"),
        ({"op": "add", "path": "a", "value": 1}, "must be empty or start"),
        ({"op": "add", "path": "/a"}, "requires a value"),
        ({"op": "replace", "path": "/a"}, "requires a value"),
        ({"op": "test", "path": "/a"}, "requires a value"),
        ({"op": "remove", "path": "/a", "value": 1}, "does not take a value"),
        ({"op": "remove", "path": ""}, "whole document"),
        ({"op": "add", "path": "/a", "value": 1, "extra": 2}, "unknown member"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": [float("inf")]}, "non-finite"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "non-JSON"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string key"),
        ({"op": "add", "path": "/a", "value": {"s": {1, 2}}}, "non-JSON"),
    ],
)
def test_malformed_records_rejected(record, message):
    with pytest.raises(JsonPatchError, match=message) as excinfo:
        parse_patch([{"op": "test", "path": "", "value": None}, record])
    assert excinfo.value.index == 1


def test_patch_operation_validates_directly():
    with pytest.raises(JsonPatchError, match="requires a value"):
        PatchOperation("add", "/a")
    assert PatchOperation("remove", "/a").value is MISSING


def test_validation_happens_before_any_operation_runs():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
    assert excinfo.value.index == 1
    assert doc == {"a": 1}


@pytest.mark.parametrize(
    "document",
    [float("nan"), {"a": float("-inf")}, {1: 2}, (1,), {"a": object()}, b"x"],
)
def test_invalid_document_rejected(document):
    with pytest.raises(JsonPatchError, match="document"):
        apply_patch(document, [])


# --- failing operations ----------------------------------------------------


@pytest.mark.parametrize(
    "document, operation, message",
    [
        ({}, {"op": "remove", "path": "/a"}, "does not exist"),
        ({}, {"op": "replace", "path": "/a", "value": 1}, "does not exist"),
        ({}, {"op": "test", "path": "/a", "value": 1}, "does not exist"),
        ({}, {"op": "add", "path": "/a/b", "value": 1}, "does not exist"),
        ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, "does not name a container"),
        ({"a": "s"}, {"op": "add", "path": "/a/b/c", "value": 1}, "does not exist"),
        ([1], {"op": "add", "path": "/2", "value": 1}, "out of range"),
        ([1], {"op": "remove", "path": "/1"}, "out of range"),
        ([], {"op": "remove", "path": "/0"}, "out of range"),
        ([1], {"op": "replace", "path": "/1", "value": 1}, "out of range"),
        ([1], {"op": "test", "path": "/1", "value": 1}, "out of range"),
        ([[1]], {"op": "add", "path": "/1/0", "value": 1}, "out of range"),
        ([1], {"op": "remove", "path": "/-"}, "invalid array index"),
        ([1], {"op": "replace", "path": "/-", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/01", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/-1", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/+1", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/ 1", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/1\n", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/١", "value": 1}, "invalid array index"),
        ([1], {"op": "add", "path": "/a", "value": 1}, "invalid array index"),
        ([[1]], {"op": "add", "path": "/x/0", "value": 1}, "invalid array index"),
    ],
)
def test_failing_operations(document, operation, message):
    snapshot = copy.deepcopy(document)
    with pytest.raises(JsonPatchError, match=message) as excinfo:
        apply_patch(document, [operation])
    assert excinfo.value.index == 0
    assert document == snapshot


def test_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
    assert JsonPatchError("boom").index is None
