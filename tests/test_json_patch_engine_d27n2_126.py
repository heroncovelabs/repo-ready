import copy

import pytest

from repo_ready.json_patch_engine_d27n2_126 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


def test_parse_pointer_unescapes_tokens():
    assert parse_pointer("") == []
    assert parse_pointer("/") == [""]
    assert parse_pointer("/a~1b/m~0n/~01") == ["a/b", "m~n", "~1"]


@pytest.mark.parametrize("pointer", ["a", "/a~", "/a~2", "/~x"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


def test_resolve_pointer_rfc6901_examples():
    doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
    snapshot = copy.deepcopy(doc)
    assert resolve_pointer(doc, "") == doc
    assert resolve_pointer(doc, "/foo/0") == "bar"
    assert resolve_pointer(doc, "/") == 0
    assert resolve_pointer(doc, "/a~1b") == 1
    assert resolve_pointer(doc, "/m~0n") == 8
    assert resolve_pointer(doc, "/ ") == 7
    assert doc == snapshot


@pytest.mark.parametrize("pointer", ["/foo/01", "/foo/-", "/foo/2", "/foo/x", "/missing", "/foo/0/x"])
def test_resolve_pointer_errors(pointer):
    with pytest.raises(JsonPatchError):
        resolve_pointer({"foo": ["bar", "baz"]}, pointer)


def test_add_object_member_array_insert_and_append():
    doc = {"a": [1, 3]}
    patch = [
        {"op": "add", "path": "/b", "value": {"c": 1}},
        {"op": "add", "path": "/a/1", "value": 2},
        {"op": "add", "path": "/a/-", "value": 4},
        {"op": "add", "path": "/a/4", "value": 5},
    ]
    assert apply_patch(doc, patch) == {"a": [1, 2, 3, 4, 5], "b": {"c": 1}}
    assert doc == {"a": [1, 3]}


def test_add_replaces_root():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_remove():
    doc = {"a": {"b": 1, "c": 2}, "l": [1, 2, 3]}
    patch = [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/l/1"}]
    assert apply_patch(doc, patch) == {"a": {"c": 2}, "l": [1, 3]}


def test_replace():
    doc = {"a": 1, "l": [1, 2]}
    patch = [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/l/0", "value": 9}]
    assert apply_patch(doc, patch) == {"a": "x", "l": [9, 2]}


def test_replace_missing_target_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])


def test_move():
    doc = {"a": {"b": 1}, "l": [1, 2, 3]}
    patch = [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/l/0", "path": "/l/-"}]
    assert apply_patch(doc, patch) == {"a": {}, "c": 1, "l": [2, 3, 1]}


def test_move_to_same_path_is_noop():
    assert apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]) == {"a": 1}


def test_move_into_own_descendant_rejected():
    doc = {"a": {"b": {}}}
    with pytest.raises(JsonPatchError, match="descendant"):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
    with pytest.raises(JsonPatchError, match="descendant"):
        apply_patch(doc, [{"op": "move", "from": "", "path": "/x"}])


def test_move_to_sibling_with_shared_name_prefix_allowed():
    doc = {"a": 1}
    assert apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]) == {"ab": 1}


def test_copy_is_independent_deep_copy():
    doc = {"a": {"b": [1]}}
    result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
    assert result == {"a": {"b": [1]}, "c": {"b": [1]}}
    result["c"]["b"].append(2)
    assert result["a"] == {"b": [1]}


def test_test_op_passes_and_uses_json_equality():
    doc = {"a": [1, {"b": True}], "n": 1}
    patch = [
        {"op": "test", "path": "/a", "value": [1, {"b": True}]},
        {"op": "test", "path": "/n", "value": 1.0},
    ]
    assert apply_patch(doc, patch) == doc
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 1}])


def test_atomic_rollback_after_failed_test():
    doc = {"a": 1, "l": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/l/0"},
        {"op": "test", "path": "/a", "value": 99},
    ]
    with pytest.raises(JsonPatchError, match="operation 2"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_atomic_rollback_after_failed_later_op():
    doc = {"a": {"b": 1}}
    snapshot = copy.deepcopy(doc)
    patch = [{"op": "replace", "path": "/a/b", "value": 2}, {"op": "remove", "path": "/missing"}]
    with pytest.raises(JsonPatchError):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_added_value_is_not_shared_with_patch():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["x"].append(2)
    assert value == {"x": [1]}


def test_escaped_paths_in_operations():
    doc = {"a/b": 1, "m~n": 2}
    patch = [
        {"op": "move", "from": "/a~1b", "path": "/c~0d"},
        {"op": "replace", "path": "/m~0n", "value": 3},
    ]
    assert apply_patch(doc, patch) == {"c~d": 1, "m~n": 3}


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "add", "path": "/l/3", "value": 0},
        {"op": "add", "path": "/l/01", "value": 0},
        {"op": "add", "path": "/l/-1", "value": 0},
        {"op": "remove", "path": "/l/2"},
        {"op": "remove", "path": "/l/-"},
        {"op": "replace", "path": "/l/x", "value": 0},
    ],
)
def test_invalid_array_indices(operation):
    with pytest.raises(JsonPatchError):
        apply_patch({"l": [1, 2]}, [operation])


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "add", "path": "/missing/child", "value": 1},
        {"op": "add", "path": "/s/child", "value": 1},
        {"op": "copy", "from": "/missing", "path": "/x"},
        {"op": "move", "from": "/s", "path": "/missing/x"},
    ],
)
def test_missing_or_scalar_parent(operation):
    doc = {"s": "text"}
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [operation])
    assert doc == {"s": "text"}


@pytest.mark.parametrize(
    "patch",
    [
        {"op": "add", "path": "/a", "value": 1},
        ["not an object"],
        [{"op": "bogus", "path": "/a"}],
        [{"path": "/a"}],
        [{"op": "add", "path": "/a"}],
        [{"op": "move", "path": "/a"}],
        [{"op": "add", "path": "a", "value": 1}],
    ],
)
def test_malformed_patches(patch):
    with pytest.raises(JsonPatchError):
        apply_patch({}, patch)
