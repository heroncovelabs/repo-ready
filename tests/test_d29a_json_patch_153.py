import copy

import pytest

from repo_ready.d29a_json_patch_153 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- pointers -------------------------------------------------------------


@pytest.mark.parametrize(
    ("pointer", "tokens"),
    [
        ("", ()),
        ("/", ("",)),
        ("/a/b", ("a", "b")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("/a//b", ("a", "", "b")),
    ],
)
def test_parse_pointer(pointer, tokens):
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "a/b", "/~", "/a~2", "/~a", "/a~"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("pointer", [None, 1, b"/a", ["/a"]])
def test_parse_pointer_rejects_non_string(pointer):
    with pytest.raises(JsonPatchError, match="must be a string"):
        parse_pointer(pointer)


# --- add ------------------------------------------------------------------


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_replaces_existing_member_in_place():
    result = apply_patch({"a": 1, "b": 2}, [{"op": "add", "path": "/a", "value": 9}])
    assert list(result.items()) == [("a", 9), ("b", 2)]


def test_add_new_member_goes_last():
    result = apply_patch({"z": 1, "a": 2}, [{"op": "add", "path": "/m", "value": 3}])
    assert list(result) == ["z", "a", "m"]


def test_add_inserts_into_array():
    assert apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2, 3]


def test_add_at_array_start_and_end():
    patch = [
        {"op": "add", "path": "/0", "value": 0},
        {"op": "add", "path": "/3", "value": 3},
        {"op": "add", "path": "/-", "value": 4},
    ]
    assert apply_patch([1, 2], patch) == [0, 1, 2, 3, 4]


def test_add_to_empty_array():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]) == ["x"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]) == ["x"]


def test_add_past_array_end_fails():
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])


def test_add_nested_and_escaped_keys():
    doc = {"a/b": {"c~d": []}}
    patch = [{"op": "add", "path": "/a~1b/c~0d/-", "value": {"k": None}}]
    assert apply_patch(doc, patch) == {"a/b": {"c~d": [{"k": None}]}}


def test_add_empty_key():
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_with_missing_parent_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_into_scalar_fails():
    with pytest.raises(JsonPatchError, match="not a container"):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_added_value_is_copied():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["x"].append(2)
    assert value == {"x": [1]}


# --- remove ---------------------------------------------------------------


def test_remove_object_member():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}


def test_remove_array_element():
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]) == [1, 3]


def test_remove_last_array_element():
    assert apply_patch([1, 2], [{"op": "remove", "path": "/1"}]) == [1]


def test_remove_missing_member_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])


def test_remove_out_of_range_fails():
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([1], [{"op": "remove", "path": "/1"}])


def test_remove_from_empty_array_fails():
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([], [{"op": "remove", "path": "/0"}])


def test_remove_dash_fails():
    with pytest.raises(JsonPatchError, match="invalid array index"):
        apply_patch([1], [{"op": "remove", "path": "/-"}])


def test_remove_root_fails():
    with pytest.raises(JsonPatchError, match="root"):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


# --- replace --------------------------------------------------------------


def test_replace_member_and_element():
    doc = {"a": [1, 2], "b": "x"}
    patch = [
        {"op": "replace", "path": "/a/0", "value": 9},
        {"op": "replace", "path": "/b", "value": None},
    ]
    assert apply_patch(doc, patch) == {"a": [9, 2], "b": None}


def test_replace_root():
    assert apply_patch([1], [{"op": "replace", "path": "", "value": {}}]) == {}


def test_replace_missing_member_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])


def test_replace_at_array_length_fails():
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([1, 2], [{"op": "replace", "path": "/2", "value": 0}])


# --- test -----------------------------------------------------------------


def test_test_passes_on_equal_values():
    doc = {"a": {"b": [1, "x", None, True]}}
    patch = [{"op": "test", "path": "/a", "value": {"b": [1.0, "x", None, True]}}]
    assert apply_patch(doc, patch) == doc


def test_test_root():
    assert apply_patch([1], [{"op": "test", "path": "", "value": [1]}]) == [1]


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (1, True),
        (0, False),
        (True, 1),
        ("1", 1),
        ([1, 2], [2, 1]),
        ([1], [1, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": 1}, {"a": True}),
        (None, False),
    ],
)
def test_test_fails_on_unequal_values(actual, expected):
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_test_missing_path_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


# --- atomicity ------------------------------------------------------------


def test_failure_leaves_document_untouched():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "replace", "path": "/a/0", "value": 0},
        {"op": "test", "path": "/a/0", "value": 1},
    ]
    with pytest.raises(JsonPatchError) as info:
        apply_patch(doc, patch)
    assert info.value.index == 3
    assert str(info.value).startswith("operation 3: ")
    assert doc == snapshot


def test_success_does_not_mutate_input():
    doc = {"a": [1]}
    result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
    assert result == {"a": [1, 2]}
    assert doc == {"a": [1]}


def test_validation_error_rejects_before_applying():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError) as info:
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/a"}])
    assert info.value.index == 1
    assert doc == {"a": 1}


def test_operations_apply_in_order():
    patch = [
        {"op": "add", "path": "/x", "value": 1},
        {"op": "test", "path": "/x", "value": 1},
        {"op": "replace", "path": "/x", "value": 2},
        {"op": "test", "path": "/x", "value": 2},
        {"op": "remove", "path": "/x"},
    ]
    assert apply_patch({}, patch) == {}


def test_empty_patch_returns_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


@pytest.mark.parametrize("doc", [None, 0, "s", [], {}])
def test_empty_patch_on_any_json_document(doc):
    assert apply_patch(doc, ()) == doc


# --- array index validation -----------------------------------------------


@pytest.mark.parametrize("token", ["01", "00", "-1", "+1", "1.0", "1e0", " 1", "1 ", "1\n", "", "a"])
def test_invalid_array_index_rejected(token):
    with pytest.raises(JsonPatchError, match="invalid array index"):
        apply_patch([1, 2], [{"op": "replace", "path": "/" + token, "value": 0}])


def test_invalid_index_in_intermediate_path_rejected():
    with pytest.raises(JsonPatchError, match="invalid array index"):
        apply_patch([[1]], [{"op": "add", "path": "/-/0", "value": 0}])


def test_descend_into_scalar_fails():
    with pytest.raises(JsonPatchError, match="scalar"):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b/c", "value": 0}])


# --- patch validation -----------------------------------------------------


@pytest.mark.parametrize("patch", ["[]", b"[]", {"op": "add"}, None, 1])
def test_patch_must_be_a_list(patch):
    with pytest.raises(JsonPatchError, match="must be a list"):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("add", "must be an object"),
        (None, "must be an object"),
        ({"path": "/a", "value": 1}, "missing 'op'"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "move", "path": "/a"}, "unsupported op"),
        ({"op": "copy", "path": "/a"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": 1, "path": "/a"}, "unsupported op"),
        ({"op": "add", "path": "/a"}, "requires a value"),
        ({"op": "replace", "path": "/a"}, "requires a value"),
        ({"op": "test", "path": "/a"}, "requires a value"),
        ({"op": "remove", "path": "/a", "value": 1}, "does not take a value"),
        ({"op": "add", "path": "a", "value": 1}, "must be empty or start"),
        ({"op": "add", "path": None, "value": 1}, "must be a string"),
        ({"op": "remove", "path": "/a", "from": "/b"}, "unknown member"),
        ({"op": "add", "path": "/a", "value": 1, "extra": 0}, "unknown member"),
    ],
)
def test_malformed_operation_rejected(raw, message):
    with pytest.raises(JsonPatchError, match=message) as info:
        parse_patch([{"op": "test", "path": "", "value": None}, raw])
    assert info.value.index == 1


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -float("inf"), (1, 2), {1: "a"}, {"a": {1, 2}}, [object()], b"x"],
)
def test_non_json_value_rejected(value):
    with pytest.raises(JsonPatchError):
        parse_patch([{"op": "add", "path": "/a", "value": value}])


@pytest.mark.parametrize("doc", [float("nan"), (1,), {1: 2}, {"a": [b"x"]}, set()])
def test_non_json_document_rejected(doc):
    with pytest.raises(JsonPatchError, match="document"):
        apply_patch(doc, [])


def test_parse_patch_returns_typed_operations():
    ops = parse_patch([{"op": "add", "path": "/a~1b", "value": 1}, {"op": "remove", "path": "/c"}])
    assert ops == (PatchOperation("add", "/a~1b", 1), PatchOperation("remove", "/c"))
    assert ops[0].tokens == ("a/b",)
    assert ops[0].has_value
    assert not ops[1].has_value


def test_patch_operation_validates_directly():
    with pytest.raises(JsonPatchError, match="requires a value"):
        PatchOperation("add", "/a")


def test_null_value_is_a_value():
    assert apply_patch({}, [{"op": "add", "path": "/a", "value": None}]) == {"a": None}


def test_error_without_index_has_no_prefix():
    with pytest.raises(JsonPatchError) as info:
        apply_patch(float("inf"), [])
    assert info.value.index is None
    assert not str(info.value).startswith("operation")
