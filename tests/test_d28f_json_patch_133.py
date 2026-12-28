"""Tests for the JSON Patch subset in repo_ready.d28f_json_patch_133."""

from __future__ import annotations

import copy

import pytest

from repo_ready.d28f_json_patch_133 import (
    JsonPatchError,
    JsonPatchTestFailed,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- parse_pointer -----------------------------------------------------------


@pytest.mark.parametrize(
    ("pointer", "tokens"),
    [
        ("", ()),
        ("/", ("",)),
        ("/a/b", ("a", "b")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("/0/-", ("0", "-")),
    ],
)
def test_parse_pointer_decodes_tokens(pointer, tokens):
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "a/b", "/~", "/a~2", "/~x"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


def test_parse_pointer_rejects_non_string():
    with pytest.raises(JsonPatchError, match="string"):
        parse_pointer(5)  # type: ignore[arg-type]


# --- parse_patch -------------------------------------------------------------


def test_parse_patch_empty_patch():
    assert parse_patch([]) == ()


def test_parse_patch_returns_operations_in_order():
    ops = parse_patch(
        [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b"},
        ]
    )
    assert ops == (
        PatchOperation(op="add", path="/a", tokens=("a",), value=1),
        PatchOperation(op="remove", path="/b", tokens=("b",)),
    )


def test_parse_patch_copies_values():
    value = {"x": [1]}
    (operation,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
    value["x"].append(2)
    assert operation.value == {"x": [1]}


@pytest.mark.parametrize("patch", [None, "[]", b"[]", {"op": "add"}, 3])
def test_parse_patch_rejects_non_sequence(patch):
    with pytest.raises(JsonPatchError, match="sequence"):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("add", "must be a mapping"),
        ({"path": "/a"}, "'op' must be a string"),
        ({"op": 1, "path": "/a"}, "'op' must be a string"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "add", "path": "/a"}, r"missing member\(s\) \['value'\]"),
        ({"op": "remove"}, r"missing member\(s\) \['path'\]"),
        ({"op": "remove", "path": "/a", "value": 1}, r"unexpected member\(s\) \['value'\]"),
        ({"op": "add", "path": "/a", "value": 1, "z": 0, "b": 0}, r"\['b', 'z'\]"),
        ({"op": "add", "path": "a", "value": 1}, "start with '/'"),
        ({"op": "add", "path": None, "value": 1}, "path must be a string"),
        ({"op": "remove", "path": ""}, "cannot remove the document root"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string object key"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "test", "path": "/a", "value": float("inf")}, "non-finite"),
        ({"op": "replace", "path": "/a", "value": {1, 2}}, "unsupported type set"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "unsupported type tuple"),
    ],
)
def test_parse_patch_rejects_malformed_operations(operation, message):
    with pytest.raises(JsonPatchError, match=message):
        parse_patch([{"op": "test", "path": "", "value": None}, operation])


def test_parse_patch_error_names_operation_index():
    with pytest.raises(JsonPatchError, match="^operation 1:"):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


def test_parse_patch_rejects_cyclic_value():
    value: list = []
    value.append(value)
    with pytest.raises(JsonPatchError, match="cyclic"):
        parse_patch([{"op": "add", "path": "/a", "value": value}])


def test_parse_patch_accepts_shared_non_cyclic_value():
    shared = [1]
    (operation,) = parse_patch([{"op": "add", "path": "/a", "value": [shared, shared]}])
    assert operation.value == [[1], [1]]


def test_patch_operation_is_frozen():
    operation = PatchOperation(op="remove", path="/a", tokens=("a",))
    with pytest.raises(AttributeError):
        operation.op = "add"  # type: ignore[misc]


# --- apply_patch: add --------------------------------------------------------


def test_empty_patch_returns_equal_copy():
    document = {"a": [1, 2]}
    result = apply_patch(document, [])
    assert result == document
    assert result is not document
    assert result["a"] is not document["a"]


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_replaces_existing_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [2]}]) == {"a": [2]}


def test_add_empty_key():
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_escaped_key():
    result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
    assert result == {"a/b~c": 1}


def test_add_nested():
    document = {"a": {"b": [1, {"c": 2}]}}
    result = apply_patch(document, [{"op": "add", "path": "/a/b/1/d", "value": 3}])
    assert result == {"a": {"b": [1, {"c": 2, "d": 3}]}}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/0", ["x", 1, 2]),
        ("/1", [1, "x", 2]),
        ("/2", [1, 2, "x"]),
        ("/-", [1, 2, "x"]),
    ],
)
def test_add_array_insert_positions(path, expected):
    assert apply_patch([1, 2], [{"op": "add", "path": path, "value": "x"}]) == expected


def test_add_to_empty_array():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": 1}]) == [1]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": 1}]) == [1]


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/3", "out of range"),
        ("/01", "invalid array index"),
        ("/-1", "invalid array index"),
        ("/a", "invalid array index"),
        ("/ 1", "invalid array index"),
        ("/١", "invalid array index"),
    ],
)
def test_add_array_invalid_index(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch([1, 2], [{"op": "add", "path": path, "value": 0}])


def test_add_missing_parent():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_into_scalar_parent():
    with pytest.raises(JsonPatchError, match="not a container"):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_traversal_through_scalar():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b/c", "value": 1}])


def test_dash_is_not_valid_for_traversal():
    with pytest.raises(JsonPatchError, match="invalid array index"):
        apply_patch({"a": [{}]}, [{"op": "add", "path": "/a/-/b", "value": 1}])


def test_added_value_is_not_aliased_to_patch():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
    value["x"].append(2)
    assert result == {"a": {"x": [1]}}


def test_same_value_added_twice_is_independent():
    patch = [
        {"op": "add", "path": "/a", "value": []},
        {"op": "add", "path": "/b", "value": []},
        {"op": "add", "path": "/a/-", "value": 1},
    ]
    assert apply_patch({}, patch) == {"a": [1], "b": []}


# --- apply_patch: remove -----------------------------------------------------


def test_remove_object_member():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}


def test_remove_array_element_shifts():
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]) == [2, 3]
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]) == [1, 2]


@pytest.mark.parametrize(
    ("document", "path", "message"),
    [
        ({}, "/a", "does not exist"),
        ([], "/0", "out of range"),
        ([1], "/1", "out of range"),
        ([1], "/-", "invalid array index"),
        ({"a": "s"}, "/a/0", "not a container"),
    ],
)
def test_remove_errors(document, path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(document, [{"op": "remove", "path": path}])


# --- apply_patch: replace ----------------------------------------------------


def test_replace_object_member():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]) == {"a": None}


def test_replace_array_element():
    assert apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]) == [1, 9]


def test_replace_root():
    assert apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]) == "x"


@pytest.mark.parametrize(
    ("document", "path", "message"),
    [
        ({}, "/a", "does not exist"),
        ([1], "/1", "out of range"),
        ([1], "/-", "invalid array index"),
    ],
)
def test_replace_errors(document, path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(document, [{"op": "replace", "path": path, "value": 0}])


# --- apply_patch: test -------------------------------------------------------


@pytest.mark.parametrize(
    ("document", "path", "value"),
    [
        ({"a": 1}, "/a", 1),
        ({"a": 1}, "/a", 1.0),
        ({"a": [1, {"b": "c"}]}, "/a", [1, {"b": "c"}]),
        ({"a": {"x": 1, "y": 2}}, "/a", {"y": 2, "x": 1}),
        ({"a": None}, "/a", None),
        ({"a": True}, "/a", True),
        ([], "", []),
        ({"": "e"}, "/", "e"),
    ],
)
def test_test_op_passes(document, path, value):
    assert apply_patch(document, [{"op": "test", "path": path, "value": value}]) == document


@pytest.mark.parametrize(
    ("document", "value"),
    [
        ({"a": 1}, True),
        ({"a": True}, 1),
        ({"a": 0}, False),
        ({"a": 1}, "1"),
        ({"a": None}, 0),
        ({"a": [1, 2]}, [2, 1]),
        ({"a": [1]}, [1, 1]),
        ({"a": {"x": 1}}, {"x": 1, "y": 2}),
        ({"a": [True]}, [1]),
    ],
)
def test_test_op_fails(document, value):
    with pytest.raises(JsonPatchTestFailed, match="test failed at '/a'"):
        apply_patch(document, [{"op": "test", "path": "/a", "value": value}])


def test_test_op_missing_path_is_error_not_test_failure():
    with pytest.raises(JsonPatchError, match="does not exist") as excinfo:
        apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])
    assert not isinstance(excinfo.value, JsonPatchTestFailed)


def test_test_failed_is_json_patch_error_and_value_error():
    assert issubclass(JsonPatchTestFailed, JsonPatchError)
    assert issubclass(JsonPatchError, ValueError)


# --- atomicity and sequencing ------------------------------------------------


def test_operations_apply_sequentially():
    patch = [
        {"op": "add", "path": "/list", "value": []},
        {"op": "add", "path": "/list/-", "value": "a"},
        {"op": "add", "path": "/list/0", "value": "b"},
        {"op": "replace", "path": "/list/1", "value": "c"},
        {"op": "test", "path": "/list", "value": ["b", "c"]},
        {"op": "remove", "path": "/list/0"},
    ]
    assert apply_patch({}, patch) == {"list": ["c"]}


def test_failed_patch_leaves_document_untouched():
    document = {"a": [1, 2], "b": {"c": 3}}
    snapshot = copy.deepcopy(document)
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "replace", "path": "/a/0", "value": 0},
        {"op": "remove", "path": "/missing"},
    ]
    with pytest.raises(JsonPatchError, match="^operation 3: path does not exist"):
        apply_patch(document, patch)
    assert document == snapshot


def test_failed_test_rolls_back_earlier_operations():
    document = {"version": 1, "items": []}
    snapshot = copy.deepcopy(document)
    patch = [
        {"op": "add", "path": "/items/-", "value": "x"},
        {"op": "replace", "path": "/version", "value": 2},
        {"op": "test", "path": "/version", "value": 1},
    ]
    with pytest.raises(JsonPatchTestFailed, match="^operation 2: test failed"):
        apply_patch(document, patch)
    assert document == snapshot


def test_malformed_operation_rejected_before_any_change():
    document = {"a": 1}
    patch = [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}]
    with pytest.raises(JsonPatchError, match="^operation 1: missing member"):
        apply_patch(document, patch)
    assert document == {"a": 1}


def test_successful_patch_does_not_mutate_input():
    document = {"a": {"b": [1]}}
    apply_patch(document, [{"op": "add", "path": "/a/b/-", "value": 2}])
    assert document == {"a": {"b": [1]}}


def test_result_is_deterministic():
    patch = [
        {"op": "add", "path": "/z", "value": 1},
        {"op": "add", "path": "/a", "value": 2},
    ]
    first = apply_patch({"m": 0}, patch)
    second = apply_patch({"m": 0}, patch)
    assert first == second
    assert list(first) == ["m", "z", "a"]


# --- document validation -----------------------------------------------------


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"a": object()}, "unsupported type object"),
        ({1: "a"}, "a non-string object key"),
        ([float("-inf")], "a non-finite number"),
        ((1, 2), "unsupported type tuple"),
    ],
)
def test_invalid_document_rejected(document, message):
    with pytest.raises(JsonPatchError, match=f"^document contains {message}"):
        apply_patch(document, [])


@pytest.mark.parametrize("document", [None, 0, -1.5, "", True, [], {}])
def test_scalar_and_empty_documents(document):
    assert apply_patch(document, [{"op": "test", "path": "", "value": document}]) == document
