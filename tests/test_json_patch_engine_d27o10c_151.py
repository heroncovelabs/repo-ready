import copy

import pytest

from repo_ready.json_patch_engine_d27o10c_151 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


def test_parse_pointer_unescapes_tilde_sequences():
    assert parse_pointer("") == []
    assert parse_pointer("/a~1b/c~0d/~01") == ["a/b", "c~d", "~1"]
    assert parse_pointer("/") == [""]


@pytest.mark.parametrize("pointer", ["a", "/a~", "/a~2", "/~", 5])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPointerError):
        parse_pointer(pointer)


def test_resolve_pointer_traverses_dicts_and_lists():
    doc = {"a": [{"b": 1}, {"c/d": [2, 3]}]}
    assert resolve_pointer(doc, "/a/0/b") == 1
    assert resolve_pointer(doc, "/a/1/c~1d/1") == 3
    assert resolve_pointer(doc, "") is doc


@pytest.mark.parametrize(
    "pointer",
    ["/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/a/0/b/c"],
)
def test_resolve_pointer_errors(pointer):
    with pytest.raises(JsonPointerError):
        resolve_pointer({"a": [{"b": 1}]}, pointer)


def test_apply_does_not_mutate_inputs():
    doc = {"a": [1, {"b": 2}]}
    patch = [
        {"op": "add", "path": "/a/1/c", "value": {"d": [1]}},
        {"op": "remove", "path": "/a/0"},
        {"op": "copy", "from": "/a/0", "path": "/e"},
    ]
    doc_before = copy.deepcopy(doc)
    patch_before = copy.deepcopy(patch)
    result = apply_patch(doc, patch)
    assert doc == doc_before
    assert patch == patch_before
    assert result == {"a": [{"b": 2, "c": {"d": [1]}}], "e": {"b": 2, "c": {"d": [1]}}}
    result["e"]["b"] = 99
    assert result["a"][0]["b"] == 2


def test_add_object_member_and_array_positions():
    assert apply_patch({}, [{"op": "add", "path": "/x", "value": 1}]) == {"x": 1}
    doc = {"l": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/l/1", "value": "n"}]) == {
        "l": [1, "n", 2, 3]
    }
    assert apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]) == {
        "l": [1, 2, 3, 4]
    }
    assert apply_patch(doc, [{"op": "add", "path": "/l/3", "value": 4}]) == {
        "l": [1, 2, 3, 4]
    }


def test_add_replaces_root_with_empty_pointer():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_remove_member_and_element():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}
    assert apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]) == {
        "l": [2, 3]
    }


def test_replace_member_element_and_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]) == {"a": 2}
    assert apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 9}]) == {
        "l": [1, 9]
    }
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_move_member_and_element():
    doc = {"a": {"x": 1}, "b": [1, 2]}
    assert apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/0"}]) == {
        "a": {},
        "b": [1, 1, 2],
    }
    assert apply_patch(doc, [{"op": "move", "from": "/b/0", "path": "/c"}]) == {
        "a": {"x": 1},
        "b": [2],
        "c": 1,
    }


def test_move_to_same_location_is_noop_but_requires_source():
    doc = {"a": 1}
    assert apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]) == {"a": 1}
    with pytest.raises(JsonPointerError):
        apply_patch(doc, [{"op": "move", "from": "/zz", "path": "/zz"}])


def test_move_into_own_descendant_is_rejected():
    doc = {"a": {"b": {}}}
    with pytest.raises(JsonPatchError, match="descendant"):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
    with pytest.raises(JsonPatchError, match="descendant"):
        apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])


def test_copy_deep_copies_value():
    doc = {"a": {"b": [1]}}
    result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
    assert result == {"a": {"b": [1]}, "c": {"b": [1]}}
    result["c"]["b"].append(2)
    assert result["a"]["b"] == [1]


def test_copy_missing_source_fails():
    with pytest.raises(JsonPointerError):
        apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/x"}])


def test_test_op_passes_and_uses_strict_json_equality():
    doc = {"a": [1, {"b": True}], "n": None}
    apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}])
    apply_patch(doc, [{"op": "test", "path": "/n", "value": None}])
    with pytest.raises(PatchTestError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
    with pytest.raises(PatchTestError):
        apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
    with pytest.raises(PatchTestError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.5}])
    with pytest.raises(PatchTestError):
        apply_patch({"a": {"b": 1}}, [{"op": "test", "path": "/a", "value": {"b": 1, "c": 2}}])


def test_failed_test_op_rolls_back_earlier_operations():
    doc = {"a": 1, "l": [1]}
    doc_before = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/l/0"},
        {"op": "replace", "path": "/a", "value": 5},
        {"op": "test", "path": "/a", "value": 1},
    ]
    with pytest.raises(PatchTestError):
        apply_patch(doc, patch)
    assert doc == doc_before


def test_failure_mid_patch_rolls_back_everything():
    doc = {"a": [1, 2]}
    with pytest.raises(JsonPointerError):
        apply_patch(
            doc,
            [
                {"op": "move", "from": "/a/0", "path": "/z"},
                {"op": "add", "path": "/a/5", "value": 0},
            ],
        )
    assert doc == {"a": [1, 2]}


@pytest.mark.parametrize(
    "path",
    ["/a/5", "/a/-", "/a/-1", "/a/01", "/a/x", "/a/1/x/y"],
)
def test_invalid_array_indices_are_rejected(path):
    with pytest.raises(JsonPointerError):
        apply_patch({"a": [1, {"x": 1}]}, [{"op": "replace", "path": path, "value": 0}])


def test_add_missing_parent_is_rejected():
    with pytest.raises(JsonPointerError):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_remove_and_replace_missing_targets_are_rejected():
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_escaped_keys_in_patch_paths():
    doc = {"a/b": 1, "c~d": 2}
    result = apply_patch(
        doc,
        [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/c~0d", "value": 20},
            {"op": "add", "path": "/e~1f", "value": 30},
        ],
    )
    assert result == {"a/b": 10, "c~d": 20, "e/f": 30}


@pytest.mark.parametrize(
    "op",
    [
        "not-an-object",
        {"path": "/a"},
        {"op": 1, "path": "/a"},
        {"op": "add", "path": 1, "value": 1},
        {"op": "add", "path": "/a"},
        {"op": "replace", "path": "/a"},
        {"op": "test", "path": "/a"},
        {"op": "move", "path": "/a"},
        {"op": "copy", "from": 1, "path": "/a"},
        {"op": "frobnicate", "path": "/a"},
    ],
)
def test_invalid_operations_are_rejected(op):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [op])


def test_patch_must_be_a_list():
    with pytest.raises(JsonPatchError):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})


def test_empty_patch_returns_copy_of_document():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    result["a"].append(2)
    assert doc == {"a": [1]}


def test_error_message_names_failing_operation_index():
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}])
