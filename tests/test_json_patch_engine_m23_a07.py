import copy

import pytest

from repo_ready.json_patch_engine_m23_a07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


def test_parse_pointer_unescapes_tokens():
    assert parse_pointer("") == []
    assert parse_pointer("/a~1b/m~0n") == ["a/b", "m~n"]
    assert parse_pointer("/~01") == ["~1"]


@pytest.mark.parametrize("bad", ["a", "/a~", "/a~2", "/~"])
def test_parse_pointer_rejects_malformed(bad):
    with pytest.raises(JsonPatchError):
        parse_pointer(bad)


def test_parse_pointer_rejects_non_string():
    with pytest.raises(JsonPatchError):
        parse_pointer(None)


def test_resolve_pointer_traverses_dicts_and_lists():
    doc = {"a/b": [{"c": 1}, {"d~e": 2}]}
    assert resolve_pointer(doc, "/a~1b/0/c") == 1
    assert resolve_pointer(doc, "/a~1b/1/d~0e") == 2
    assert resolve_pointer(doc, "") is doc


@pytest.mark.parametrize(
    "pointer", ["/missing", "/a/5", "/a/-", "/a/01", "/a/x", "/a/0/b/c"]
)
def test_resolve_pointer_errors(pointer):
    with pytest.raises(JsonPatchError):
        resolve_pointer({"a": [{"b": 1}]}, pointer)


def test_add_object_member_and_array_insert_and_append():
    doc = {"a": [1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/b", "value": 3}]) == {
        "a": [1, 2],
        "b": 3,
    }
    assert apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 9}])["a"] == [
        1,
        9,
        2,
    ]
    assert apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 9}])["a"] == [
        1,
        2,
        9,
    ]
    assert apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 9}])["a"] == [
        1,
        2,
        9,
    ]


def test_add_replaces_existing_member_and_root():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]) == {"a": 2}
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_errors_on_missing_parent_and_bad_index():
    doc = {"a": [1]}
    for path in ["/x/y", "/a/2", "/a/-1", "/a/01", "/a/x"]:
        with pytest.raises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": path, "value": 0}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])


def test_remove_member_and_element():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}
    assert apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]) == {
        "a": [1, 3]
    }


def test_remove_errors():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_replace_member_element_and_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]) == {
        "a": 5
    }
    assert apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 7}]) == {
        "a": [7, 2]
    }
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_replace_requires_existing_target():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/1", "value": 5}])


def test_move_member_and_element():
    assert apply_patch(
        {"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]
    ) == {"a": {}, "b": {"y": 1}}
    assert apply_patch(
        {"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/-"}]
    ) == {"a": [2, 3, 1]}


def test_move_into_own_descendant_is_rejected():
    doc = {"a": {"b": 1}}
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])


def test_move_errors_on_missing_source():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])


def test_copy_duplicates_value_without_aliasing():
    doc = {"a": {"x": [1]}}
    result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
    assert result == {"a": {"x": [1]}, "b": {"x": [1]}}
    result["b"]["x"].append(2)
    assert doc == {"a": {"x": [1]}}
    assert result["a"] == {"x": [1]}


def test_copy_errors_on_missing_source():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])


def test_test_op_passes_and_fails():
    doc = {"a": [1, {"b": "x"}]}
    assert apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]) == doc
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "y"}])


def test_test_op_uses_json_type_semantics():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])
    assert apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]) == {"a": 1}


def test_atomic_rollback_after_failed_test_op():
    doc = {"a": 1, "list": [1, 2]}
    original = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": {"nested": True}},
        {"op": "replace", "path": "/a", "value": 99},
        {"op": "test", "path": "/a", "value": 1},
    ]
    with pytest.raises(JsonPatchError, match="operation 2"):
        apply_patch(doc, patch)
    assert doc == original


def test_failure_mid_patch_leaves_input_unchanged():
    doc = {"a": [1]}
    original = copy.deepcopy(doc)
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/zz"}])
    assert doc == original


def test_add_value_is_copied_not_aliased():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
    result["a"]["x"].append(2)
    assert value == {"x": [1]}


def test_escaped_keys_in_patch_paths():
    result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1},
                              {"op": "add", "path": "/m~0n", "value": 2}])
    assert result == {"a/b": 1, "m~n": 2}


@pytest.mark.parametrize(
    "op",
    [
        "not-an-object",
        {"op": "add", "path": "/a"},
        {"op": "replace", "path": "/a"},
        {"op": "test", "path": "/a"},
        {"op": "copy", "path": "/b"},
        {"op": "move", "path": "/b", "from": 3},
        {"op": "add", "path": 5, "value": 1},
        {"op": "frobnicate", "path": "/a"},
        {"path": "/a"},
    ],
)
def test_invalid_operations_raise(op):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [op])


def test_patch_must_be_a_list():
    with pytest.raises(JsonPatchError):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})


def test_empty_patch_returns_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_json_patch_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
