import copy

import pytest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


def _unchanged_apply(document, patch):
    """Apply ``patch`` and check that neither argument was mutated."""
    before = copy.deepcopy((document, patch))
    result = apply_patch(document, patch)
    assert (document, patch) == before
    return result


@pytest.mark.parametrize(
    ("token", "expected"),
    [("a~1b", "a/b"), ("m~0n", "m~n"), ("~01", "~1"), ("~10", "/0"), ("", "")],
)
def test_unescape_token(token, expected):
    assert unescape_token(token) == expected


def test_parse_and_resolve_pointer():
    document = {"a/b": [{"m~n": 1}], "": {"x": None}}
    assert parse_pointer("") == []
    assert parse_pointer("/") == [""]
    assert resolve_pointer(document, "/a~1b/0/m~0n") == 1
    assert resolve_pointer(document, "//x") is None
    assert resolve_pointer(document, "") == document


def test_resolved_value_is_a_copy():
    document = {"a": [1]}
    resolve_pointer(document, "/a").append(2)
    assert document == {"a": [1]}


@pytest.mark.parametrize("pointer", ["a", "/~", "/~2", "/a~", None, 1])
def test_malformed_pointer(pointer):
    with pytest.raises(JsonPointerError):
        parse_pointer(pointer)


@pytest.mark.parametrize(
    "pointer",
    ["/a/-", "/a/01", "/a/-1", "/a/+1", "/a/1.0", "/a/ 1", "/a/\u0661", "/a/2",
     "/a/" + "9" * 5000, "/missing", "/a/0/x", "/s/0"],
)
def test_resolve_invalid_location(pointer):
    with pytest.raises(JsonPointerError):
        resolve_pointer({"a": [1, 2], "s": "text"}, pointer)


@pytest.mark.parametrize(
    ("document", "operation", "expected"),
    [
        ({}, {"op": "add", "path": "/a", "value": 1}, {"a": 1}),
        ({"a": 0}, {"op": "add", "path": "/a", "value": None}, {"a": None}),
        ([1, 3], {"op": "add", "path": "/1", "value": 2}, [1, 2, 3]),
        ([1], {"op": "add", "path": "/1", "value": 2}, [1, 2]),
        ([1], {"op": "add", "path": "/-", "value": 2}, [1, 2]),
        ({"a": 1}, {"op": "add", "path": "", "value": [2]}, [2]),
        ({"a": 1, "b": 2}, {"op": "remove", "path": "/a"}, {"b": 2}),
        ([1, 2, 3], {"op": "remove", "path": "/1"}, [1, 3]),
        ({"a": 1}, {"op": "replace", "path": "/a", "value": 2}, {"a": 2}),
        ([1, 2], {"op": "replace", "path": "/0", "value": 9}, [9, 2]),
        (1, {"op": "replace", "path": "", "value": {}}, {}),
        ({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/c"}, {"a": {}, "c": 1}),
        ([1, 2, 3], {"op": "move", "from": "/0", "path": "/-"}, [2, 3, 1]),
        ({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/a"}, {"a": 1}),
        ({"a": 1}, {"op": "move", "from": "/a", "path": "/a"}, {"a": 1}),
        ({"a": 1, "ab": {}}, {"op": "move", "from": "/a", "path": "/ab/c"}, {"ab": {"c": 1}}),
        ({"a": [1]}, {"op": "copy", "from": "/a", "path": "/b"}, {"a": [1], "b": [1]}),
        ([1, 2], {"op": "copy", "from": "/0", "path": "/-"}, [1, 2, 1]),
        ({"a/b": 1}, {"op": "test", "path": "/a~1b", "value": 1.0}, {"a/b": 1}),
    ],
)
def test_operations(document, operation, expected):
    assert _unchanged_apply(document, [operation]) == expected


def test_empty_patch_returns_independent_copy():
    document = {"a": []}
    result = apply_patch(document, [])
    assert result == document
    assert result["a"] is not document["a"]


def test_copies_and_values_are_independent():
    shared = []
    patch = [
        {"op": "add", "path": "/v", "value": []},
        {"op": "copy", "from": "/v", "path": "/w"},
        {"op": "add", "path": "/v/-", "value": 1},
        {"op": "add", "path": "/x/-", "value": 2},
    ]
    result = _unchanged_apply({"x": shared, "y": shared}, patch)
    assert result == {"x": [2], "y": [], "v": [1], "w": []}


@pytest.mark.parametrize(
    ("actual", "expected"),
    [(1, True), (True, 1), (0, False), ([1], [True]), ({"a": 1}, {"a": "1"}),
     ([1, 2], [2, 1]), ({}, []), (None, 0), ({"a": 1}, {"a": 1, "b": 2})],
)
def test_test_is_type_strict(actual, expected):
    with pytest.raises(JsonPatchTestFailed):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_failed_test_rolls_back_earlier_operations():
    document = {"a": [1], "b": {"c": 2}}
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "test", "path": "/a/0", "value": 100},
    ]
    with pytest.raises(JsonPatchTestFailed, match="operation 2:"):
        apply_patch(document, patch)
    assert document == {"a": [1], "b": {"c": 2}}


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "add", "path": "/missing/x", "value": 1},
        {"op": "add", "path": "/list/3", "value": 1},
        {"op": "add", "path": "/list/01", "value": 1},
        {"op": "add", "path": "/n/x", "value": 1},
        {"op": "remove", "path": "/list/-"},
        {"op": "remove", "path": "/list/2"},
        {"op": "remove", "path": "/missing"},
        {"op": "remove", "path": ""},
        {"op": "replace", "path": "/missing", "value": 1},
        {"op": "replace", "path": "/list/-", "value": 1},
        {"op": "test", "path": "/missing", "value": None},
        {"op": "copy", "from": "/missing", "path": "/x"},
        {"op": "move", "from": "/missing", "path": "/missing"},
        {"op": "move", "from": "/obj", "path": "/obj/child"},
        {"op": "move", "from": "", "path": "/x"},
        {"op": "move", "from": "/n", "path": "/missing/x"},
    ],
)
def test_location_errors_leave_input_untouched(operation):
    document = {"list": [1, 2], "obj": {}, "n": 1}
    with pytest.raises(JsonPointerError, match="operation 1:"):
        apply_patch(document, [{"op": "remove", "path": "/list/0"}, operation])
    assert document == {"list": [1, 2], "obj": {}, "n": 1}


@pytest.mark.parametrize(
    "operation",
    [
        "add",
        {},
        {"op": "merge", "path": ""},
        {"op": ["add"], "path": ""},
        {"op": "add", "value": 1},
        {"op": "add", "path": "/a"},
        {"op": "replace", "path": "/a"},
        {"op": "test", "path": "/a"},
        {"op": "move", "path": "/a"},
        {"op": "copy", "path": "/a"},
    ],
)
def test_malformed_operation(operation):
    with pytest.raises(JsonPatchError, match="operation 0:"):
        apply_patch({"a": 1}, [operation])


@pytest.mark.parametrize("patch", [None, {}, "[]"])
def test_patch_must_be_a_list(patch):
    with pytest.raises(JsonPatchError):
        apply_patch({}, patch)
