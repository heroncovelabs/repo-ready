import copy

import pytest

from repo_ready.d28f_json_patch_233 import (
    PatchError,
    PatchOperation,
    PatchTestFailedError,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


def test_parse_pointer_root_and_escapes():
    assert parse_pointer("") == ()
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a/0") == ("a", "0")
    assert parse_pointer("/a~1b/m~0n") == ("a/b", "m~n")
    assert parse_pointer("/~01") == ("~1",)


@pytest.mark.parametrize("pointer", ["a", "/a~2", "/a~", 5, None])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(PatchError):
        parse_pointer(pointer)


def test_add_to_object_and_array():
    doc = {"a": [1, 3]}
    patch = [
        {"op": "add", "path": "/b", "value": {"c": 1}},
        {"op": "add", "path": "/a/1", "value": 2},
        {"op": "add", "path": "/a/-", "value": 4},
        {"op": "add", "path": "/a/0", "value": 0},
    ]
    assert apply_patch(doc, patch) == {"a": [0, 1, 2, 3, 4], "b": {"c": 1}}


def test_add_existing_key_replaces_and_keeps_order():
    result = apply_patch({"x": 1, "y": 2}, [{"op": "add", "path": "/x", "value": 9}])
    assert list(result.items()) == [("x", 9), ("y", 2)]


def test_add_new_keys_appended_in_patch_order():
    patch = [
        {"op": "add", "path": "/z", "value": 1},
        {"op": "add", "path": "/a", "value": 2},
    ]
    assert list(apply_patch({"m": 0}, patch)) == ["m", "z", "a"]


def test_add_at_array_end_index_is_allowed():
    assert apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2]


def test_add_empty_key():
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_remove_from_object_and_array():
    doc = {"a": [1, 2, 3], "b": 1}
    patch = [
        {"op": "remove", "path": "/b"},
        {"op": "remove", "path": "/a/0"},
    ]
    assert apply_patch(doc, patch) == {"a": [2, 3]}


def test_replace_object_member_and_array_element():
    doc = {"a": [1, 2], "b": "x"}
    patch = [
        {"op": "replace", "path": "/b", "value": None},
        {"op": "replace", "path": "/a/1", "value": [True]},
    ]
    assert apply_patch(doc, patch) == {"a": [1, [True]], "b": None}


def test_root_operations():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]) == [1]
    assert apply_patch(None, [{"op": "add", "path": "", "value": {}}]) == {}
    assert apply_patch([1], [{"op": "test", "path": "", "value": [1.0]}]) == [1]
    with pytest.raises(PatchError, match="root"):
        apply_patch({}, [{"op": "remove", "path": ""}])


def test_test_operation_success_and_escaped_path():
    doc = {"a/b": {"m~n": [1, {"k": "v"}]}}
    patch = [{"op": "test", "path": "/a~1b/m~0n", "value": [1, {"k": "v"}]}]
    assert apply_patch(doc, patch) == doc


def test_test_operation_failure_raises_specific_error():
    with pytest.raises(PatchTestFailedError, match="operation 0"):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


def test_test_missing_path_is_patch_error():
    with pytest.raises(PatchError, match="not found"):
        apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_input_document_and_values_never_mutated():
    doc = {"a": [1, 2]}
    value = {"nested": [1]}
    original = copy.deepcopy(doc)
    result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
    result["b"]["nested"].append(2)
    assert doc == original
    assert value == {"nested": [1]}


def test_atomic_rollback_on_failure():
    doc = {"a": 1, "list": [1, 2]}
    original = copy.deepcopy(doc)
    patch = [
        {"op": "replace", "path": "/a", "value": 2},
        {"op": "remove", "path": "/list/0"},
        {"op": "test", "path": "/a", "value": 99},
    ]
    with pytest.raises(PatchTestFailedError, match="operation 2"):
        apply_patch(doc, patch)
    assert doc == original


def test_test_guards_following_operations():
    patch = [
        {"op": "test", "path": "/version", "value": 1},
        {"op": "replace", "path": "/version", "value": 2},
    ]
    assert apply_patch({"version": 1}, patch) == {"version": 2}
    with pytest.raises(PatchTestFailedError):
        apply_patch({"version": 3}, patch)


@pytest.mark.parametrize(
    "left, right, expected",
    [
        (1, 1.0, True),
        (True, 1, False),
        (0, False, False),
        (None, None, True),
        (None, 0, False),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        ([1, 2], [2, 1], False),
        ([1, [True]], [1.0, [True]], True),
        ("1", 1, False),
    ],
)
def test_json_equal(left, right, expected):
    assert json_equal(left, right) is expected


@pytest.mark.parametrize(
    "doc, patch, message",
    [
        ({}, [{"op": "remove", "path": "/a"}], "not found"),
        ({}, [{"op": "replace", "path": "/a", "value": 1}], "not found"),
        ({}, [{"op": "add", "path": "/a/b", "value": 1}], "not found"),
        ([1], [{"op": "add", "path": "/2", "value": 1}], "out of range"),
        ([1], [{"op": "remove", "path": "/1"}], "not found"),
        ([1], [{"op": "remove", "path": "/-"}], "invalid array index"),
        ([1, 2], [{"op": "replace", "path": "/01", "value": 0}], "invalid array index"),
        ([1], [{"op": "remove", "path": "/-1"}], "invalid array index"),
        ([[1]], [{"op": "test", "path": "/x/0", "value": 1}], "invalid array index"),
        ({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], "not a container"),
        ({"a": "s"}, [{"op": "test", "path": "/a/0/b", "value": 1}], "not found"),
    ],
)
def test_apply_errors(doc, patch, message):
    original = copy.deepcopy(doc)
    with pytest.raises(PatchError, match=message):
        apply_patch(doc, patch)
    assert doc == original


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"op": "add"}, "must be a list"),
        ("[]", "must be a list"),
        (None, "must be a list"),
        ([42], "must be an object"),
        ([{"path": "/a"}], "'op' must be a string"),
        ([{"op": "move", "path": "/a", "from": "/b"}], "unsupported operation"),
        ([{"op": "add", "value": 1}], "missing 'path'"),
        ([{"op": "add", "path": "/a"}], "missing 'value'"),
        ([{"op": "test", "path": "/a"}], "missing 'value'"),
        ([{"op": "remove", "path": "/a", "value": 1}], "unexpected members"),
        ([{"op": "add", "path": "/a", "value": 1, "extra": 0}], "unexpected members"),
        ([{"op": "add", "path": "a", "value": 1}], "start with '/'"),
        ([{"op": "add", "path": 3, "value": 1}], "pointer must be a string"),
        ([{"op": "add", "path": "/a", "value": float("nan")}], "non-finite"),
        ([{"op": "add", "path": "/a", "value": {1: "x"}}], "non-string object key"),
        ([{"op": "add", "path": "/a", "value": {"s": {1, 2}}}], "unsupported type"),
    ],
)
def test_parse_patch_rejects_malformed(patch, message):
    with pytest.raises(PatchError, match=message):
        parse_patch(patch)


def test_malformed_operation_reports_index():
    patch = [{"op": "test", "path": "", "value": 1}, {"op": "bogus", "path": ""}]
    with pytest.raises(PatchError, match="operation 1"):
        parse_patch(patch)


def test_parse_patch_returns_ordered_operations():
    ops = parse_patch(
        [
            {"op": "remove", "path": "/a"},
            {"op": "add", "path": "/b", "value": (1, 2)},
        ]
    )
    assert ops == (
        PatchOperation("remove", "/a"),
        PatchOperation("add", "/b", (1, 2)),
    )
    assert ops[1].tokens == ("b",)
    assert parse_patch([]) == ()


def test_apply_accepts_patch_operations():
    ops = [PatchOperation("add", "/a", 1), PatchOperation("test", "/a", 1)]
    assert apply_patch({}, ops) == {"a": 1}


def test_patch_operation_validates_fields():
    with pytest.raises(PatchError):
        PatchOperation("copy", "/a")
    with pytest.raises(PatchError):
        PatchOperation("add", "a", 1)
    with pytest.raises(PatchError):
        PatchOperation("remove", "/a", 1)
    with pytest.raises(PatchError):
        PatchOperation("add", "/a", object())


def test_invalid_document_is_rejected():
    with pytest.raises(PatchError, match="document"):
        apply_patch({"a": float("inf")}, [])
    with pytest.raises(PatchError, match="document"):
        apply_patch({1: "a"}, [])


def test_patch_error_is_value_error():
    assert issubclass(PatchError, ValueError)
    assert issubclass(PatchTestFailedError, PatchError)
