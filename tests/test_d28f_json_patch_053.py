import copy

import pytest

from repo_ready.d28f_json_patch_053 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- happy paths -----------------------------------------------------------


def test_supported_ops_are_the_rfc_subset():
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_replaces_existing_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [1]}]) == {"a": [1]}


def test_add_inserts_into_array():
    doc = {"xs": [1, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/1", "value": 2}]) == {"xs": [1, 2, 3]}


def test_add_appends_with_dash_and_at_length():
    patch = [
        {"op": "add", "path": "/xs/-", "value": 3},
        {"op": "add", "path": "/xs/3", "value": 4},
    ]
    assert apply_patch({"xs": [1, 2]}, patch) == {"xs": [1, 2, 3, 4]}


def test_remove_member_and_array_element():
    doc = {"a": 1, "xs": [1, 2, 3]}
    patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/xs/0"}]
    assert apply_patch(doc, patch) == {"xs": [2, 3]}


def test_replace_member_and_last_array_element():
    doc = {"a": 1, "xs": [1, 2]}
    patch = [
        {"op": "replace", "path": "/a", "value": None},
        {"op": "replace", "path": "/xs/1", "value": 9},
    ]
    assert apply_patch(doc, patch) == {"a": None, "xs": [1, 9]}


def test_test_operation_passes_and_leaves_document():
    doc = {"a": {"b": [1, 2.0]}}
    patch = [{"op": "test", "path": "/a", "value": {"b": [1.0, 2]}}]
    assert apply_patch(doc, patch) == doc


def test_operations_apply_in_order():
    patch = [
        {"op": "add", "path": "/xs", "value": []},
        {"op": "add", "path": "/xs/-", "value": "a"},
        {"op": "add", "path": "/xs/0", "value": "b"},
        {"op": "test", "path": "/xs", "value": ["b", "a"]},
    ]
    assert apply_patch({}, patch) == {"xs": ["b", "a"]}


def test_root_operations():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]) == [1]
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": 5}]) == 5
    assert apply_patch([1], [{"op": "test", "path": "", "value": [1]}]) == [1]


def test_escaped_pointer_tokens():
    doc = {"a/b": 1, "m~n": 2, "": 3}
    patch = [
        {"op": "test", "path": "/a~1b", "value": 1},
        {"op": "remove", "path": "/m~0n"},
        {"op": "replace", "path": "/", "value": 4},
    ]
    assert apply_patch(doc, patch) == {"a/b": 1, "": 4}


def test_patch_operation_instances_accepted():
    patch = [PatchOperation("add", "/a", 1), PatchOperation("remove", "/b")]
    assert apply_patch({"b": 0}, patch) == {"a": 1}


def test_unknown_members_ignored():
    patch = [{"op": "remove", "path": "/a", "value": object(), "extra": True}]
    assert apply_patch({"a": 1}, patch) == {}


def test_result_preserves_key_order():
    result = apply_patch({"b": 1, "a": 2}, [{"op": "add", "path": "/c", "value": 3}])
    assert list(result) == ["b", "a", "c"]


# --- empty inputs and boundaries -------------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc and result["a"] is not doc["a"]


def test_empty_containers():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": 1}]) == [1]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": 1}]) == [1]
    assert apply_patch({}, ()) == {}


def test_added_value_is_copied():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["x"].append(2)
    assert value == {"x": [1]}


def test_parse_pointer():
    assert parse_pointer("") == ()
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a/0/~01") == ("a", "0", "~1")


def test_parse_patch_returns_ordered_operations():
    ops = parse_patch([{"op": "test", "path": "/a", "value": 1}, {"op": "remove", "path": "/a"}])
    assert ops == (PatchOperation("test", "/a", 1), PatchOperation("remove", "/a"))
    assert ops[0].has_value and not ops[1].has_value


# --- atomic rollback -------------------------------------------------------


def test_failure_leaves_document_untouched():
    doc = {"a": 1, "xs": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/xs/0"},
        {"op": "test", "path": "/a", "value": 2},
    ]
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(doc, patch)
    assert excinfo.value.index == 2
    assert doc == snapshot


def test_validation_failure_reports_first_bad_index():
    patch = [{"op": "add", "path": "/a", "value": 1}, {"op": "move", "path": "/a"}]
    with pytest.raises(JsonPatchError, match="operation 1") as excinfo:
        apply_patch({}, patch)
    assert excinfo.value.index == 1


# --- test operation semantics ----------------------------------------------


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (1, True),
        (0, False),
        (1, "1"),
        ([1, 2], [2, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        (None, False),
        ([True], [1]),
    ],
)
def test_test_operation_mismatches(actual, expected):
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_test_object_key_order_irrelevant():
    doc = {"v": {"a": 1, "b": 2}}
    assert apply_patch(doc, [{"op": "test", "path": "/v", "value": {"b": 2, "a": 1}}]) == doc


# --- invalid inputs --------------------------------------------------------


@pytest.mark.parametrize("patch", ["[]", b"[]", {"op": "add"}, None, 5])
def test_patch_must_be_sequence(patch):
    with pytest.raises(JsonPatchError, match="sequence"):
        apply_patch({}, patch)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ("add", "must be a mapping"),
        ({"path": "/a"}, "missing 'op'"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "move", "path": "/a"}, "unsupported op"),
        ({"op": ["add"], "path": "/a"}, "unsupported op"),
        ({"op": "add", "path": 1, "value": 1}, "path must be a string"),
        ({"op": "add", "path": "/a"}, "requires a value"),
        ({"op": "replace", "path": "/a"}, "requires a value"),
        ({"op": "test", "path": "/a"}, "requires a value"),
        ({"op": "add", "path": "a", "value": 1}, "must be empty or start with"),
        ({"op": "add", "path": "/a~2", "value": 1}, "invalid escape"),
        ({"op": "add", "path": "/a~", "value": 1}, "invalid escape"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: 2}}, "not a string"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "tuple is not a JSON value"),
        ({"op": "add", "path": "/a", "value": [set()]}, "set is not a JSON value"),
    ],
)
def test_malformed_operations(record, message):
    with pytest.raises(JsonPatchError, match=message) as excinfo:
        parse_patch([record])
    assert excinfo.value.index == 0


@pytest.mark.parametrize(
    ("doc", "operation", "message"),
    [
        ({}, {"op": "remove", "path": "/a"}, "does not exist"),
        ({}, {"op": "replace", "path": "/a", "value": 1}, "does not exist"),
        ({}, {"op": "test", "path": "/a", "value": 1}, "does not exist"),
        ({}, {"op": "add", "path": "/a/b", "value": 1}, "does not exist"),
        ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, "scalar parent"),
        ({"a": 1}, {"op": "add", "path": "/a/b/c", "value": 1}, "traverses a scalar"),
        ({"a": "s"}, {"op": "remove", "path": "/a/0"}, "scalar parent"),
        ([1], {"op": "add", "path": "/2", "value": 1}, "out of range"),
        ([1], {"op": "remove", "path": "/1"}, "out of range"),
        ([1], {"op": "replace", "path": "/1", "value": 0}, "out of range"),
        ([1], {"op": "remove", "path": "/-"}, "invalid array index"),
        ([1], {"op": "test", "path": "/-", "value": 1}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/01"}, "invalid array index"),
        ([1], {"op": "remove", "path": "/-1"}, "invalid array index"),
        ([1], {"op": "add", "path": "/a", "value": 1}, "invalid array index"),
        ([1], {"op": "remove", "path": "/١"}, "invalid array index"),
        ({"a": 1}, {"op": "remove", "path": ""}, "cannot remove the document root"),
    ],
)
def test_unapplicable_operations(doc, operation, message):
    snapshot = copy.deepcopy(doc)
    with pytest.raises(JsonPatchError, match=message) as excinfo:
        apply_patch(doc, [operation])
    assert excinfo.value.index == 0
    assert doc == snapshot


def test_document_must_be_json():
    with pytest.raises(JsonPatchError, match="not a JSON value"):
        apply_patch({"a": object()}, [])


def test_parse_pointer_rejects_non_string():
    with pytest.raises(JsonPatchError, match="must be a string"):
        parse_pointer(None)


def test_patch_operation_validates_directly():
    with pytest.raises(JsonPatchError, match="unsupported op"):
        PatchOperation("copy", "/a")
    with pytest.raises(JsonPatchError, match="requires a value"):
        PatchOperation("add", "/a")


def test_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
