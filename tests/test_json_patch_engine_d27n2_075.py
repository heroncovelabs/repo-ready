import copy

import pytest

from repo_ready.json_patch_engine_d27n2_075 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
)


@pytest.fixture
def doc():
    return {"a": {"b": [1, 2, 3]}, "c": "x"}


def test_parse_pointer_unescapes_tokens():
    assert parse_pointer("") == []
    assert parse_pointer("/") == [""]
    assert parse_pointer("/a~1b/m~0n/~01") == ["a/b", "m~n", "~1"]


@pytest.mark.parametrize("pointer", ["a", "/a~", "/a~2", 5])
def test_parse_pointer_rejects_invalid(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


def test_escaped_keys_are_addressable():
    document = {"a/b": 1, "m~n": 2}
    result = apply_patch(
        document,
        [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "test", "path": "/m~0n", "value": 2},
        ],
    )
    assert result == {"a/b": 10, "m~n": 2}


def test_add_object_member_and_array_positions(doc):
    result = apply_patch(
        doc,
        [
            {"op": "add", "path": "/d", "value": True},
            {"op": "add", "path": "/a/b/0", "value": 0},
            {"op": "add", "path": "/a/b/-", "value": 4},
            {"op": "add", "path": "/a/b/5", "value": 5},
        ],
    )
    assert result == {"a": {"b": [0, 1, 2, 3, 4, 5]}, "c": "x", "d": True}


def test_add_replaces_root():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_remove(doc):
    result = apply_patch(
        doc,
        [{"op": "remove", "path": "/c"}, {"op": "remove", "path": "/a/b/1"}],
    )
    assert result == {"a": {"b": [1, 3]}}


def test_replace(doc):
    result = apply_patch(
        doc,
        [
            {"op": "replace", "path": "/c", "value": {"y": 1}},
            {"op": "replace", "path": "/a/b/2", "value": 30},
        ],
    )
    assert result == {"a": {"b": [1, 2, 30]}, "c": {"y": 1}}


def test_move(doc):
    result = apply_patch(
        doc,
        [
            {"op": "move", "from": "/c", "path": "/a/c"},
            {"op": "move", "from": "/a/b/0", "path": "/a/b/-"},
        ],
    )
    assert result == {"a": {"b": [2, 3, 1], "c": "x"}}


def test_move_to_same_location_is_noop(doc):
    assert apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]) == doc


def test_copy_is_independent(doc):
    result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/z"}])
    result["z"]["b"].append(9)
    assert result["a"] == {"b": [1, 2, 3]}


def test_test_operation(doc):
    patch = [
        {"op": "test", "path": "/a/b", "value": [1, 2, 3]},
        {"op": "test", "path": "/a/b/0", "value": 1.0},
    ]
    assert apply_patch(doc, patch) == doc


def test_test_distinguishes_booleans_from_numbers():
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


def test_input_is_not_mutated(doc):
    original = copy.deepcopy(doc)
    value = {"nested": []}
    result = apply_patch(doc, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["nested"].append(1)
    assert doc == original
    assert value == {"nested": []}


def test_failed_test_rolls_back_all_operations(doc):
    original = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/new", "value": 1},
        {"op": "remove", "path": "/a/b/0"},
        {"op": "test", "path": "/c", "value": "not x"},
    ]
    with pytest.raises(JsonPatchError, match="operation 2"):
        apply_patch(doc, patch)
    assert doc == original


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "add", "path": "/a/b/01", "value": 0},
        {"op": "add", "path": "/a/b/4", "value": 0},
        {"op": "add", "path": "/a/b/-1", "value": 0},
        {"op": "remove", "path": "/a/b/3"},
        {"op": "remove", "path": "/a/b/-"},
        {"op": "replace", "path": "/a/b/x", "value": 0},
    ],
)
def test_invalid_array_indices(doc, operation):
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [operation])


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "add", "path": "/missing/child", "value": 0},
        {"op": "add", "path": "/c/child", "value": 0},
        {"op": "remove", "path": "/missing"},
        {"op": "replace", "path": "/missing", "value": 0},
        {"op": "copy", "from": "/missing", "path": "/z"},
        {"op": "move", "from": "/missing", "path": "/z"},
        {"op": "test", "path": "/missing", "value": 0},
    ],
)
def test_missing_targets_and_parents(doc, operation):
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [operation])


def test_move_into_own_descendant_is_rejected(doc):
    with pytest.raises(JsonPatchError, match="descendants"):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/0"}])


def test_move_to_sibling_with_shared_prefix_is_allowed():
    result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
    assert result == {"ab": 1}


@pytest.mark.parametrize(
    "patch",
    [
        {"op": "add"},
        [{"op": "frobnicate", "path": "/a"}],
        [{"path": "/a"}],
        [{"op": "add", "path": "/a"}],
        [{"op": "copy", "path": "/a"}],
        [{"op": "remove", "path": ""}],
        ["not an object"],
    ],
)
def test_malformed_patches(patch):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, patch)
