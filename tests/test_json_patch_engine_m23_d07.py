"""Tests for the RFC 6902 JSON Patch applier."""

import copy

import pytest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


def _op(op, path, **members):
    return {"op": op, "path": path, **members}


def test_escaping():
    assert unescape_token("a~1b~0c") == "a/b~c"
    assert unescape_token("~01") == "~1"
    assert escape_token("a/b~c") == "a~1b~0c"
    assert parse_pointer("") == []
    assert parse_pointer("/") == [""]
    assert parse_pointer("/a~1b/m~0n/0") == ["a/b", "m~n", "0"]
    document = {"a/b": 1, "m~n": 2, "": 3}
    assert resolve_pointer(document, "/a~1b") == 1
    assert resolve_pointer(document, "/m~0n") == 2
    assert resolve_pointer(document, "/") == 3


@pytest.mark.parametrize("pointer", ["a", "/a~", "/a~2b", "/~~0", None, 1])
def test_invalid_pointer_syntax(pointer):
    with pytest.raises(JsonPointerError):
        parse_pointer(pointer)


def test_resolve_traverses_and_returns_copy():
    document = {"a": [{"b": [1]}]}
    value = resolve_pointer(document, "/a/0/b")
    value.append(2)
    assert document == {"a": [{"b": [1]}]}
    assert resolve_pointer(document, "") == document


@pytest.mark.parametrize(
    "pointer",
    ["/list/-", "/list/1", "/list/01", "/list/-1", "/list/+0", "/list/x", "/list/\u0660",
     "/list/" + "9" * 5000, "/missing", "/text/0", "/list/0/a"],
)
def test_resolve_errors(pointer):
    with pytest.raises(JsonPointerError):
        resolve_pointer({"list": [1], "text": "abc"}, pointer)


@pytest.mark.parametrize(
    ("document", "operation", "expected"),
    [
        ({"a": 1}, _op("add", "/b", value=2), {"a": 1, "b": 2}),
        ({"a": 1}, _op("add", "/a", value=2), {"a": 2}),
        ([1, 3], _op("add", "/1", value=2), [1, 2, 3]),
        ([1], _op("add", "/1", value=2), [1, 2]),
        ([1], _op("add", "/-", value=[2]), [1, [2]]),
        ({"a": 1}, _op("add", "", value=[0]), [0]),
        ({"a": 1, "b": 2}, _op("remove", "/a"), {"b": 2}),
        ([1, 2, 3], _op("remove", "/1"), [1, 3]),
        ({"a": [1, 2]}, _op("replace", "/a/1", value=9), {"a": [1, 9]}),
        ({"a": 1}, _op("replace", "", value=None), None),
        ({"a": {"b": 1}, "c": {}}, _op("move", "/c/d", **{"from": "/a/b"}),
         {"a": {}, "c": {"d": 1}}),
        ([1, 2, 3], _op("move", "/2", **{"from": "/0"}), [2, 3, 1]),
        ({"a": {"b": 1}}, _op("move", "", **{"from": "/a"}), {"b": 1}),
        ({"a": 1}, _op("move", "/a", **{"from": "/a"}), {"a": 1}),
        ({"a": 1}, _op("move", "/ab", **{"from": "/a"}), {"ab": 1}),
        ({"a": [1]}, _op("copy", "/b", **{"from": "/a"}), {"a": [1], "b": [1]}),
        ({"a": 1}, _op("copy", "/b", **{"from": ""}), {"a": 1, "b": {"a": 1}}),
        ({"a": [1, {"b": None}]}, _op("test", "/a", value=[1.0, {"b": None}]),
         {"a": [1, {"b": None}]}),
    ],
)
def test_operations(document, operation, expected):
    original = copy.deepcopy(document)
    assert apply_patch(document, [operation]) == expected
    assert document == original


def test_inputs_are_not_mutated_and_copies_are_independent():
    shared = [1]
    document = {"a": shared, "b": shared}
    patch = [
        _op("add", "/c", value={"d": []}),
        _op("add", "/c/d/-", value=1),
        _op("copy", "/e", **{"from": "/c"}),
        _op("add", "/e/d/-", value=2),
        _op("add", "/a/-", value=3),
    ]
    original_patch = copy.deepcopy(patch)
    result = apply_patch(document, patch)
    assert result == {"a": [1, 3], "b": [1], "c": {"d": [1]}, "e": {"d": [1, 2]}}
    assert shared == [1]
    assert patch == original_patch


def test_failed_test_rolls_back_atomically():
    document = {"a": [1, 2], "b": {"c": 3}}
    patch = [
        _op("remove", "/a/0"),
        _op("replace", "/b/c", value=4),
        _op("test", "/b/c", value=3),
    ]
    with pytest.raises(JsonPatchTestError, match="^operation 2: "):
        apply_patch(document, patch)
    assert document == {"a": [1, 2], "b": {"c": 3}}


@pytest.mark.parametrize(
    ("actual", "expected"),
    [(1, True), (False, 0), ("1", 1), ([1], [1, 2]), ({"a": 1}, {"b": 1}), (None, False)],
)
def test_test_uses_json_equality(actual, expected):
    with pytest.raises(JsonPatchTestError):
        apply_patch({"v": actual}, [_op("test", "/v", value=expected)])


@pytest.mark.parametrize(
    "operation",
    [
        _op("add", "/x/y", value=1),
        _op("add", "/list/2", value=1),
        _op("add", "/list/01", value=1),
        _op("add", "/n/y", value=1),
        _op("remove", "/x"),
        _op("remove", "/list/-"),
        _op("replace", "/x", value=1),
        _op("replace", "/list/1", value=1),
        _op("test", "/x", value=1),
        _op("copy", "/y", **{"from": "/x"}),
        _op("move", "/y", **{"from": "/x"}),
        _op("move", "/x/y", **{"from": "/n"}),
    ],
)
def test_pointer_errors_leave_document_unchanged(operation):
    document = {"list": [0], "n": 1}
    with pytest.raises(JsonPointerError):
        apply_patch(document, [_op("add", "/list/-", value=5), _op("remove", "/list/1"), operation])
    assert document == {"list": [0], "n": 1}


@pytest.mark.parametrize(
    ("source", "path"), [("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")]
)
def test_move_into_own_descendant_is_rejected(source, path):
    document = {"a": {"b": {}}, "l": [{}, {}]}
    with pytest.raises(JsonPatchError, match="descendant"):
        apply_patch(document, [_op("move", path, **{"from": source})])
    assert document == {"a": {"b": {}}, "l": [{}, {}]}


@pytest.mark.parametrize(
    "patch",
    [
        {"op": "remove", "path": "/a"},
        ["remove"],
        [{"path": "/a"}],
        [{"op": "merge", "path": "/a"}],
        [{"op": ["add"], "path": "/a"}],
        [{"op": "remove"}],
        [{"op": "add", "path": "/b"}],
        [{"op": "replace", "path": "/a"}],
        [{"op": "test", "path": "/a"}],
        [{"op": "move", "path": "/b"}],
        [{"op": "copy", "path": "/b"}],
        [{"op": "remove", "path": ""}],
    ],
)
def test_malformed_patches(patch):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, patch)


def test_empty_patch_returns_equal_copy():
    document = {"a": []}
    result = apply_patch(document, [])
    assert result == document
    assert result is not document
    assert result["a"] is not document["a"]
