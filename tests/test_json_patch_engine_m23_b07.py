import copy

import pytest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


def test_parse_pointer_root_and_tokens():
    assert parse_pointer("") == []
    assert parse_pointer("/a/0/b") == ["a", "0", "b"]
    assert parse_pointer("/") == [""]


def test_parse_pointer_unescapes_in_order():
    assert parse_pointer("/a~1b") == ["a/b"]
    assert parse_pointer("/m~0n") == ["m~n"]
    # "~01" must become "~1" (not "/"): ~0 is decoded after ~1.
    assert parse_pointer("/~01") == ["~1"]


@pytest.mark.parametrize("bad", ["a", "/a~", "/a~2", "/~"])
def test_parse_pointer_rejects_malformed(bad):
    with pytest.raises(JsonPatchError):
        parse_pointer(bad)


def test_parse_pointer_rejects_non_string():
    with pytest.raises(JsonPatchError):
        parse_pointer(None)


def test_resolve_pointer_dicts_and_lists():
    doc = {"a": [{"b": 1}, 2], "c/d": {"e~f": True}}
    assert resolve_pointer(doc, "") is doc
    assert resolve_pointer(doc, "/a/0/b") == 1
    assert resolve_pointer(doc, "/a/1") == 2
    assert resolve_pointer(doc, "/c~1d/e~0f") is True


@pytest.mark.parametrize(
    "pointer",
    ["/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/a/0/b/c", "/a/-1"],
)
def test_resolve_pointer_errors(pointer):
    with pytest.raises(JsonPatchError):
        resolve_pointer({"a": [{"b": 1}]}, pointer)


def test_add_object_member_and_array_insert_and_append():
    doc = {"a": [1, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/b", "value": "x"}]) == {
        "a": [1, 3],
        "b": "x",
    }
    assert apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]) == {"a": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]) == {"a": [1, 3, 4]}
    assert apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 9}]) == {"a": [1, 3, 9]}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_rejects_bad_index_and_missing_parent():
    doc = {"a": [1]}
    for path in ["/a/5", "/a/-1", "/a/01", "/a/x", "/missing/child", "/a/0/x"]:
        with pytest.raises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": path, "value": 0}])


def test_remove_object_member_and_array_element():
    doc = {"a": [1, 2, 3], "b": 1}
    assert apply_patch(doc, [{"op": "remove", "path": "/b"}]) == {"a": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/a/0"}]) == {"a": [2, 3], "b": 1}


def test_remove_errors():
    doc = {"a": [1]}
    for path in ["", "/missing", "/a/1", "/a/-", "/a/0/x"]:
        with pytest.raises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": path}])


def test_replace_object_array_and_root():
    doc = {"a": [1, 2]}
    assert apply_patch(doc, [{"op": "replace", "path": "/a/1", "value": 5}]) == {"a": [1, 5]}
    assert apply_patch(doc, [{"op": "replace", "path": "/a", "value": "s"}]) == {"a": "s"}
    assert apply_patch(doc, [{"op": "replace", "path": "", "value": None}]) is None


def test_replace_requires_existing_target():
    for path in ["/missing", "/a/2", "/a/-", "/a/0/x"]:
        with pytest.raises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": path, "value": 0}])


def test_move_object_member_and_array_element():
    doc = {"a": {"x": 1}, "b": [1, 2]}
    assert apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/c"}]) == {
        "a": {},
        "b": [1, 2],
        "c": 1,
    }
    assert apply_patch(doc, [{"op": "move", "from": "/b/0", "path": "/b/1"}]) == {
        "a": {"x": 1},
        "b": [2, 1],
    }


def test_move_into_own_descendant_is_rejected():
    doc = {"a": {"b": 1}}
    for src, dst in [("/a", "/a/c"), ("/a", "/a/b/c"), ("", "/a")]:
        with pytest.raises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": src, "path": dst}])


def test_move_missing_source_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "move", "from": "/nope", "path": "/b"}])


def test_copy_duplicates_value_without_aliasing():
    doc = {"a": {"x": [1]}}
    result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
    assert result == {"a": {"x": [1]}, "b": {"x": [1]}}
    result["b"]["x"].append(2)
    assert doc == {"a": {"x": [1]}}
    assert result["a"] == {"x": [1]}


def test_copy_missing_source_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "copy", "from": "/nope", "path": "/b"}])


def test_test_op_passes_and_fails():
    doc = {"a": [1, {"b": "x"}]}
    assert apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]) == doc
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "y"}])


def test_test_op_is_json_typed():
    doc = {"t": True, "n": 1, "f": 1.0, "z": None}
    assert apply_patch(doc, [{"op": "test", "path": "/f", "value": 1}]) == doc
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/n", "value": [1]}])
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/z", "value": {}}])


def test_test_op_missing_path_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


def test_failed_test_rolls_back_earlier_operations():
    doc = {"a": 1, "list": [1, 2]}
    original = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/list/0"},
        {"op": "test", "path": "/a", "value": 999},
        {"op": "replace", "path": "/a", "value": 0},
    ]
    with pytest.raises(JsonPatchError, match="operation 2"):
        apply_patch(doc, patch)
    assert doc == original


def test_failure_in_any_operation_leaves_input_untouched():
    doc = {"a": [1, {"k": 1}]}
    original = copy.deepcopy(doc)
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "move", "from": "/a/1", "path": "/z"}, {"op": "remove", "path": "/q"}])
    assert doc == original


def test_input_patch_values_are_not_aliased():
    value = {"x": [1]}
    patch = [{"op": "add", "path": "/a", "value": value}]
    result = apply_patch({}, patch)
    result["a"]["x"].append(2)
    assert value == {"x": [1]}
    assert patch[0]["value"] is value


def test_escaped_keys_in_operations():
    doc = {"a/b": {"m~n": 1}}
    assert apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n", "value": 2}]) == {
        "a/b": {"m~n": 2}
    }
    assert apply_patch(doc, [{"op": "add", "path": "/x~1y", "value": 0}]) == {
        "a/b": {"m~n": 1},
        "x/y": 0,
    }


def test_invalid_patch_structures_raise():
    doc = {"a": 1}
    bad_patches = [
        {"op": "add", "path": "/b", "value": 1},  # not a list
        [42],
        [{"path": "/b", "value": 1}],
        [{"op": "explode", "path": "/b"}],
        [{"op": "add", "value": 1}],
        [{"op": "add", "path": "/b"}],
        [{"op": "replace", "path": "/a"}],
        [{"op": "test", "path": "/a"}],
        [{"op": "move", "path": "/b"}],
        [{"op": "copy", "path": "/b"}],
        [{"op": "copy", "from": "/a"}],
        [{"op": "add", "path": 5, "value": 1}],
    ]
    for patch in bad_patches:
        with pytest.raises(JsonPatchError):
            apply_patch(doc, patch)


def test_scalar_traversal_errors():
    doc = {"a": 1}
    for patch in [
        [{"op": "add", "path": "/a/b", "value": 1}],
        [{"op": "remove", "path": "/a/b"}],
        [{"op": "replace", "path": "/a/b", "value": 1}],
        [{"op": "test", "path": "/a/b", "value": 1}],
    ]:
        with pytest.raises(JsonPatchError):
            apply_patch(doc, patch)


def test_empty_patch_returns_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
