import copy

import pytest

from repo_ready.d30a_json_patch_153 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- parse_pointer -----------------------------------------------------------


def test_parse_pointer_root_is_empty_tuple():
    assert parse_pointer("") == ()


def test_parse_pointer_unescapes_tokens_in_order():
    assert parse_pointer("/a~1b/m~0n/~01/") == ("a/b", "m~n", "~1", "")


@pytest.mark.parametrize("path", ["a", "a/b", "/a~", "/a~2", "/~~1", "/x/~"])
def test_parse_pointer_rejects_malformed(path):
    with pytest.raises(JsonPatchError):
        parse_pointer(path)


@pytest.mark.parametrize("path", [None, 0, ["/a"], b"/a"])
def test_parse_pointer_rejects_non_string(path):
    with pytest.raises(JsonPatchError, match="path must be a string"):
        parse_pointer(path)


# --- parse_patch -------------------------------------------------------------


def test_parse_patch_empty_list():
    assert parse_patch([]) == ()


def test_parse_patch_builds_operations_in_order():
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
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


@pytest.mark.parametrize("patch", [None, "[]", b"[]", {"op": "add"}, 3])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(JsonPatchError, match="must be a list"):
        parse_patch(patch)


@pytest.mark.parametrize(
    "record, message",
    [
        ("add", "must be an object"),
        (None, "must be an object"),
        ({"path": "/a"}, "unsupported op"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": 1, "path": "/a"}, "unsupported op"),
        ({"op": "remove"}, "missing 'path'"),
        ({"op": "add", "path": "/a"}, "missing 'value'"),
        ({"op": "replace", "path": "/a"}, "missing 'value'"),
        ({"op": "test", "path": "/a"}, "missing 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected members"),
        ({"op": "add", "path": "/a", "value": 1, "from": "/b"}, "unexpected members"),
        ({"op": "add", "path": "a", "value": 1}, "must be empty or start"),
        ({"op": "add", "path": None, "value": 1}, "path must be a string"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": [float("inf")]}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string object key"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "non-JSON value"),
        ({"op": "add", "path": "/a", "value": {"s": {1, 2}}}, "non-JSON value"),
    ],
)
def test_parse_patch_rejects_malformed_records(record, message):
    with pytest.raises(JsonPatchError, match=message) as excinfo:
        parse_patch([{"op": "test", "path": "", "value": None}, record])
    assert excinfo.value.index == 1
    assert str(excinfo.value).startswith("operation 1: ")


# --- add ---------------------------------------------------------------------


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {
        "a": 1,
        "b": 2,
    }


def test_add_replaces_existing_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [9]}]) == {
        "a": [9]
    }


def test_add_preserves_key_insertion_order():
    result = apply_patch({"z": 1, "a": 2}, [{"op": "add", "path": "/m", "value": 3}])
    assert list(result) == ["z", "a", "m"]


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/0", ["x", 1, 2]),
        ("/1", [1, "x", 2]),
        ("/2", [1, 2, "x"]),
        ("/-", [1, 2, "x"]),
    ],
)
def test_add_array_positions(path, expected):
    assert apply_patch([1, 2], [{"op": "add", "path": path, "value": "x"}]) == expected


def test_add_to_empty_array_and_object():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": 1}]) == [1]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": 1}]) == [1]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_nested_with_escaped_keys():
    doc = {"a/b": {"m~n": {}}}
    patch = [{"op": "add", "path": "/a~1b/m~0n/k", "value": True}]
    assert apply_patch(doc, patch) == {"a/b": {"m~n": {"k": True}}}


@pytest.mark.parametrize("path", ["/3", "/01", "/-1", "/+1", "/1.0", "/ 1", "/1 ", "/", "/x"])
def test_add_rejects_bad_array_index(path):
    with pytest.raises(JsonPatchError, match="array index"):
        apply_patch([1, 2], [{"op": "add", "path": path, "value": 0}])


def test_add_rejects_missing_parent():
    with pytest.raises(JsonPatchError, match="not found"):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_rejects_scalar_parent():
    with pytest.raises(JsonPatchError, match="not a container"):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
    with pytest.raises(JsonPatchError, match="scalar"):
        apply_patch({"a": "s"}, [{"op": "add", "path": "/a/b/c", "value": 1}])


def test_added_value_is_copied():
    value = {"inner": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["inner"].append(2)
    assert value == {"inner": [1]}


# --- remove ------------------------------------------------------------------


def test_remove_object_member_and_array_item():
    doc = {"a": [1, 2, 3], "b": 0}
    patch = [{"op": "remove", "path": "/b"}, {"op": "remove", "path": "/a/1"}]
    assert apply_patch(doc, patch) == {"a": [1, 3]}


def test_remove_last_array_item():
    assert apply_patch([1, 2], [{"op": "remove", "path": "/1"}]) == [1]


@pytest.mark.parametrize(
    "doc, path, message",
    [
        ({"a": 1}, "/b", "not found"),
        ([1, 2], "/2", "out of range"),
        ([1, 2], "/-", "invalid array index"),
        ([], "/0", "out of range"),
        ({"a": 1}, "", "cannot remove the document root"),
    ],
)
def test_remove_errors(doc, path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(doc, [{"op": "remove", "path": path}])


# --- replace -----------------------------------------------------------------


def test_replace_member_item_and_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]) == {
        "a": None
    }
    assert apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]) == [1, 5]
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


@pytest.mark.parametrize(
    "doc, path, message",
    [
        ({"a": 1}, "/b", "not found"),
        ([1], "/1", "out of range"),
        ([1], "/-", "invalid array index"),
        ("scalar", "/a", "not a container"),
    ],
)
def test_replace_errors(doc, path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


# --- test --------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, value",
    [
        ("", {"a": [1, {"b": "c"}], "n": 1, "f": 1.5, "t": True, "z": None}),
        ("/a/1/b", "c"),
        ("/n", 1.0),
        ("/f", 1.5),
        ("/t", True),
        ("/z", None),
        ("/a", [1, {"b": "c"}]),
    ],
)
def test_test_op_passes(path, value):
    doc = {"a": [1, {"b": "c"}], "n": 1, "f": 1.5, "t": True, "z": None}
    assert apply_patch(doc, [{"op": "test", "path": path, "value": value}]) == doc


@pytest.mark.parametrize(
    "path, value",
    [
        ("/n", True),
        ("/t", 1),
        ("/z", 0),
        ("/z", False),
        ("/s", "1"),
        ("/a", [1]),
        ("/a", [True, {"b": "c"}]),
        ("/o", {"x": 1, "y": 2}),
        ("/o", {}),
    ],
)
def test_test_op_fails_on_mismatch(path, value):
    doc = {"a": [1, {"b": "c"}], "n": 1, "t": True, "z": None, "s": 1, "o": {"x": 1}}
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch(doc, [{"op": "test", "path": path, "value": value}])


def test_test_op_on_missing_path():
    with pytest.raises(JsonPatchError, match="not found"):
        apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


def test_test_root_mismatch():
    with pytest.raises(JsonPatchError, match="document root"):
        apply_patch([], [{"op": "test", "path": "", "value": {}}])


# --- atomicity and general behaviour -----------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_input_document_is_never_mutated():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 2}])
    assert doc == snapshot


def test_failure_rolls_back_earlier_operations():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "test", "path": "/a/0", "value": 99},
    ]
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(doc, patch)
    assert excinfo.value.index == 2
    assert doc == snapshot


def test_validation_happens_before_any_operation():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
    assert excinfo.value.index == 1
    assert doc == {"a": 1}


def test_operations_apply_sequentially():
    patch = [
        {"op": "add", "path": "/list", "value": []},
        {"op": "add", "path": "/list/-", "value": "a"},
        {"op": "add", "path": "/list/0", "value": "b"},
        {"op": "test", "path": "/list", "value": ["b", "a"]},
        {"op": "replace", "path": "/list/1", "value": "c"},
        {"op": "remove", "path": "/list/0"},
    ]
    assert apply_patch({}, patch) == {"list": ["c"]}


def test_repeated_application_is_deterministic():
    doc = {"k": [3, 1, 2]}
    patch = [{"op": "add", "path": "/k/1", "value": 0}]
    assert apply_patch(doc, patch) == apply_patch(doc, patch) == {"k": [3, 0, 1, 2]}


@pytest.mark.parametrize(
    "doc, message",
    [
        ({"a": float("nan")}, "non-finite"),
        ({1: "a"}, "non-string object key"),
        ((1, 2), "non-JSON value"),
    ],
)
def test_rejects_non_json_document(doc, message):
    with pytest.raises(JsonPatchError, match=message) as excinfo:
        apply_patch(doc, [])
    assert excinfo.value.index is None


def test_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
