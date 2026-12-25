import copy

import pytest

from repo_ready.json_patch_engine_d25o5_188 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailed,
    apply_patch,
    parse_pointer,
    unescape_token,
)


def test_unescape_tokens():
    assert unescape_token("a~1b") == "a/b"
    assert unescape_token("m~0n") == "m~n"
    assert unescape_token("~01") == "~1"
    assert unescape_token("~10") == "/0"


@pytest.mark.parametrize("token", ["~", "~2", "a~", "x~a"])
def test_unescape_rejects_bad_escape(token):
    with pytest.raises(JsonPointerError):
        unescape_token(token)


def test_parse_pointer():
    assert parse_pointer("") == []
    assert parse_pointer("/a/b") == ["a", "b"]
    assert parse_pointer("/") == [""]
    assert parse_pointer("/a~1b/m~0n") == ["a/b", "m~n"]


@pytest.mark.parametrize("pointer", ["a", "a/b", " /a", None, 3])
def test_parse_pointer_rejects_invalid(pointer):
    with pytest.raises(JsonPointerError):
        parse_pointer(pointer)


def test_add_object_member_and_array_insert():
    doc = {"a": [1, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]) == {"a": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]) == {"a": [1, 3, 4]}
    assert apply_patch(doc, [{"op": "add", "path": "/b", "value": None}]) == {"a": [1, 3], "b": None}


def test_add_root_replaces_document():
    assert apply_patch({"x": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_escaped_key():
    out = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
    assert out == {"a/b": 1}


def test_remove_member_and_element():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}
    assert apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/0"}]) == {"a": [2, 3]}


def test_remove_root_rejected():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_replace_member_element_and_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]) == {"a": 9}
    assert apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/1", "value": 5}]) == {"a": [1, 5]}
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_replace_missing_member_rejected():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])


def test_move_member_and_element():
    assert apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]) == {"b": 1}
    assert apply_patch({"a": [1, 2]}, [{"op": "move", "from": "/a/0", "path": "/a/-"}]) == {"a": [2, 1]}


def test_move_into_own_descendant_rejected():
    doc = {"a": {"b": 1}}
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
    assert doc == {"a": {"b": 1}}


def test_move_onto_same_location_is_noop():
    assert apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]) == {"a": 1}


def test_copy_is_deep():
    doc = {"a": {"x": [1]}}
    out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
    assert out == {"a": {"x": [1]}, "b": {"x": [1]}}
    out["b"]["x"].append(2)
    assert out["a"] == {"x": [1]}


def test_copy_missing_source_rejected():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])


def test_test_op_success_and_bool_vs_int():
    assert apply_patch({"a": [1, {"b": True}]}, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]) == {
        "a": [1, {"b": True}]
    }
    with pytest.raises(PatchTestFailed):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
    with pytest.raises(PatchTestFailed):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])


def test_test_op_numeric_equality():
    assert apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]) == {"a": 1}


def test_atomic_rollback_after_failed_test_op():
    doc = {"a": 1, "list": [1, 2]}
    original = copy.deepcopy(doc)
    patch = [
        {"op": "replace", "path": "/a", "value": 2},
        {"op": "add", "path": "/list/-", "value": 3},
        {"op": "test", "path": "/a", "value": 99},
    ]
    with pytest.raises(PatchTestFailed):
        apply_patch(doc, patch)
    assert doc == original


def test_input_patch_values_not_aliased():
    value = {"k": [1]}
    patch = [{"op": "add", "path": "/a", "value": value}]
    out = apply_patch({}, patch)
    out["a"]["k"].append(2)
    assert value == {"k": [1]}
    assert patch[0]["value"] is value


@pytest.mark.parametrize(
    "path",
    ["/a/01", "/a/-1", "/a/x", "/a/2", "/a/1.0", "/a/ 0"],
)
def test_invalid_array_indices_rejected(path):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1, 2]}, [{"op": "replace", "path": path, "value": 0}])


def test_add_index_past_end_rejected():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "add", "path": "/a/3", "value": 0}])


def test_dash_not_allowed_for_remove_or_replace():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/-", "value": 0}])


def test_missing_parent_rejected():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_traverse_scalar_rejected():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_input_document_not_mutated_on_success():
    doc = {"a": [1, {"b": 2}]}
    original = copy.deepcopy(doc)
    out = apply_patch(doc, [{"op": "replace", "path": "/a/1/b", "value": 3}])
    assert out == {"a": [1, {"b": 3}]}
    assert doc == original


@pytest.mark.parametrize(
    "op",
    [
        "not-an-object",
        {"op": "frobnicate", "path": "/a"},
        {"path": "/a"},
        {"op": "add", "path": "/a"},
        {"op": "replace", "path": "/a"},
        {"op": "test", "path": "/a"},
        {"op": "move", "path": "/a"},
        {"op": "copy", "from": 1, "path": "/a"},
        {"op": "remove", "path": 5},
    ],
)
def test_malformed_operations_rejected(op):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [op])


def test_patch_must_be_list():
    with pytest.raises(JsonPatchError):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})


def test_error_message_names_failing_operation():
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/a"}])


def test_empty_patch_returns_copy():
    doc = {"a": [1]}
    out = apply_patch(doc, [])
    assert out == doc and out is not doc
