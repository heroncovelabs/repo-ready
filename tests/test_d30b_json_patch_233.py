import copy

import pytest

from repo_ready.d30b_json_patch_233 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


def test_operations_constant():
    assert OPERATIONS == ("add", "remove", "replace", "test")


# --- parse_pointer ---------------------------------------------------------


@pytest.mark.parametrize(
    ("pointer", "tokens"),
    [
        ("", ()),
        ("/", ("",)),
        ("/a", ("a",)),
        ("/a/0/b", ("a", "0", "b")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("//", ("", "")),
    ],
)
def test_parse_pointer_valid(pointer, tokens):
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "a/b", "/a~", "/a~2", "/~x", " /a"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("pointer", [None, 1, ["/a"], b"/a"])
def test_parse_pointer_rejects_non_string(pointer):
    with pytest.raises(JsonPatchError, match="string"):
        parse_pointer(pointer)


# --- parse_patch ------------------------------------------------------------


def test_parse_patch_happy_path_preserves_order():
    ops = parse_patch(
        [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "remove", "path": "/a"},
            {"op": "add", "path": "/b", "value": [1]},
            {"op": "replace", "path": "/b/0", "value": None},
        ]
    )
    assert ops == (
        PatchOperation("test", "/a", 1),
        PatchOperation("remove", "/a"),
        PatchOperation("add", "/b", [1]),
        PatchOperation("replace", "/b/0", None),
    )


def test_parse_patch_empty():
    assert parse_patch([]) == ()


@pytest.mark.parametrize("raw", [None, "[]", b"[]", {"op": "add"}, 5])
def test_parse_patch_rejects_non_list(raw):
    with pytest.raises(JsonPatchError, match="list"):
        parse_patch(raw)


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ("add", "must be an object"),
        (None, "must be an object"),
        ({"path": "/a", "value": 1}, "unsupported op"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": ["add"], "path": "/a", "value": 1}, "unsupported op"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "add", "path": "/a"}, "missing 'value'"),
        ({"op": "replace", "path": "/a"}, "missing 'value'"),
        ({"op": "test", "path": "/a"}, "missing 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected members"),
        ({"op": "add", "path": "/a", "value": 1, "from": "/b"}, "unexpected members"),
        ({"op": "add", "path": "a", "value": 1}, "must be empty or start"),
        ({"op": "add", "path": None, "value": 1}, "string"),
        ({"op": "add", "path": "/a~", "value": 1}, "escape"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": float("inf")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": [float("-inf")]}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string key"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "non-JSON"),
        ({"op": "add", "path": "/a", "value": {"s": {1}}}, "non-JSON"),
        ({"op": "add", "path": "/a", "value": b"x"}, "non-JSON"),
    ],
)
def test_parse_patch_rejects_malformed_operation(item, message):
    with pytest.raises(JsonPatchError, match=message):
        parse_patch([{"op": "test", "path": "", "value": None}, item])


def test_parse_patch_error_names_operation_index():
    with pytest.raises(JsonPatchError, match="operation 1"):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove"}])


def test_patch_operation_validates_directly():
    with pytest.raises(JsonPatchError):
        PatchOperation("move", "/a")
    with pytest.raises(JsonPatchError):
        PatchOperation("remove", "/a", 1)
    with pytest.raises(JsonPatchError):
        PatchOperation("add", "nope", 1)


# --- apply_patch: happy paths ----------------------------------------------


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_replaces_existing_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_array_insert_and_append():
    doc = {"xs": [1, 3]}
    patch = [
        {"op": "add", "path": "/xs/1", "value": 2},
        {"op": "add", "path": "/xs/0", "value": 0},
        {"op": "add", "path": "/xs/4", "value": 4},
        {"op": "add", "path": "/xs/-", "value": 5},
    ]
    assert apply_patch(doc, patch) == {"xs": [0, 1, 2, 3, 4, 5]}


def test_add_to_empty_array_and_object():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "a"}]) == ["a"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]) == ["a"]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_nested_and_escaped_keys():
    doc = {"a/b": {"m~n": {}}}
    patch = [{"op": "add", "path": "/a~1b/m~0n/k", "value": True}]
    assert apply_patch(doc, patch) == {"a/b": {"m~n": {"k": True}}}


def test_add_and_replace_root():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]
    assert apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_remove_member_and_element():
    doc = {"a": 1, "b": [1, 2, 3]}
    patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
    assert apply_patch(doc, patch) == {"b": [1, 3]}


def test_remove_last_element():
    assert apply_patch([1, 2], [{"op": "remove", "path": "/1"}]) == [1]


def test_replace_member_and_element():
    doc = {"a": 1, "b": [1, 2]}
    patch = [
        {"op": "replace", "path": "/a", "value": {"x": None}},
        {"op": "replace", "path": "/b/1", "value": 3.5},
    ]
    assert apply_patch(doc, patch) == {"a": {"x": None}, "b": [1, 3.5]}


def test_test_operation_passes():
    doc = {"a": [1, {"b": "c"}], "n": 1, "f": False, "z": None}
    patch = [
        {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
        {"op": "test", "path": "/a/1/b", "value": "c"},
        {"op": "test", "path": "/n", "value": 1.0},
        {"op": "test", "path": "/f", "value": False},
        {"op": "test", "path": "/z", "value": None},
        {"op": "test", "path": "", "value": copy.deepcopy(doc)},
    ]
    assert apply_patch(doc, patch) == doc


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_accepts_parsed_operations():
    ops = parse_patch([{"op": "add", "path": "/a", "value": 1}])
    assert apply_patch({}, ops) == {"a": 1}


def test_added_value_is_copied():
    value = {"k": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    value["k"].append(2)
    assert result == {"v": {"k": [1]}}


def test_new_members_appended_in_deterministic_order():
    patch = [{"op": "add", "path": f"/{key}", "value": 0} for key in ("z", "a", "m")]
    assert list(apply_patch({"b": 0}, patch)) == ["b", "z", "a", "m"]


def test_scalar_document():
    assert apply_patch(5, [{"op": "test", "path": "", "value": 5}]) == 5


# --- apply_patch: failures and atomic rollback -------------------------------


@pytest.mark.parametrize(
    ("doc", "operation", "message"),
    [
        ({"a": 1}, {"op": "remove", "path": "/b"}, "does not exist"),
        ({"a": 1}, {"op": "replace", "path": "/b", "value": 1}, "does not exist"),
        ({"a": 1}, {"op": "add", "path": "/x/y", "value": 1}, "does not exist"),
        ({"a": 1}, {"op": "test", "path": "/b", "value": 1}, "does not exist"),
        ({"a": 1}, {"op": "remove", "path": ""}, "root"),
        ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, "scalar"),
        ({"a": "s"}, {"op": "test", "path": "/a/0", "value": "s"}, "scalar"),
        ([1, 2], {"op": "add", "path": "/3", "value": 1}, "out of range"),
        ([1, 2], {"op": "remove", "path": "/2"}, "out of range"),
        ([1, 2], {"op": "replace", "path": "/2", "value": 0}, "out of range"),
        ([1, 2], {"op": "test", "path": "/2", "value": 0}, "out of range"),
        ([], {"op": "remove", "path": "/0"}, "out of range"),
        ([1, 2], {"op": "remove", "path": "/-"}, "invalid array index"),
        ([1, 2], {"op": "replace", "path": "/-", "value": 0}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/01", "value": 0}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/-1", "value": 0}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/+1", "value": 0}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/1 ", "value": 0}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/1\n", "value": 0}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/", "value": 0}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/1.0", "value": 0}, "invalid array index"),
        ([[1]], {"op": "add", "path": "/-/0", "value": 0}, "invalid array index"),
        ({"a": 1}, {"op": "test", "path": "/a", "value": 2}, "test failed"),
        ({"a": 1}, {"op": "test", "path": "/a", "value": True}, "test failed"),
        ({"a": True}, {"op": "test", "path": "/a", "value": 1}, "test failed"),
        ({"a": 0}, {"op": "test", "path": "/a", "value": False}, "test failed"),
        ({"a": None}, {"op": "test", "path": "/a", "value": False}, "test failed"),
        ({"a": "1"}, {"op": "test", "path": "/a", "value": 1}, "test failed"),
        ({"a": [1, 2]}, {"op": "test", "path": "/a", "value": [1]}, "test failed"),
        ({"a": [1]}, {"op": "test", "path": "/a", "value": {"0": 1}}, "test failed"),
        ({"a": {"x": 1}}, {"op": "test", "path": "/a", "value": {"y": 1}}, "test failed"),
        ({"a": {"x": 1}}, {"op": "test", "path": "/a", "value": {"x": True}}, "test failed"),
    ],
)
def test_failing_operation(doc, operation, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(doc, [operation])


def test_atomic_rollback_leaves_document_untouched():
    doc = {"a": 1, "xs": [1, 2], "nested": {"k": "v"}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "replace", "path": "/a", "value": 2},
        {"op": "add", "path": "/xs/-", "value": 3},
        {"op": "remove", "path": "/nested/k"},
        {"op": "test", "path": "/a", "value": 1},
    ]
    with pytest.raises(JsonPatchError, match=r"operation 3 \(test\)"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_successful_patch_does_not_mutate_input():
    doc = {"a": [1]}
    snapshot = copy.deepcopy(doc)
    result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
    assert result == {"a": [1, 2]}
    assert doc == snapshot


def test_malformed_patch_rejected_before_any_change():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
    assert doc == {"a": 1}


@pytest.mark.parametrize("patch", [None, "[]", {"op": "add"}])
def test_apply_rejects_non_list_patch(patch):
    with pytest.raises(JsonPatchError, match="list"):
        apply_patch({}, patch)


def test_apply_rejects_mixed_patch_items():
    with pytest.raises(JsonPatchError, match="must be an object"):
        apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, PatchOperation("remove", "/a")])


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        ({"a": (1,)}, "non-JSON"),
        ({1: "a"}, "non-string key"),
        ([float("nan")], "non-finite"),
        (object(), "non-JSON"),
    ],
)
def test_apply_rejects_non_json_document(doc, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(doc, [])


def test_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
