import copy
import math

import pytest

from repo_ready.d30a_json_patch_023 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


def _doc():
    return {"a": 1, "list": [1, 2, 3], "nested": {"x": {"y": "z"}}}


# --- parse_pointer ---------------------------------------------------------


def test_parse_pointer_root_and_tokens():
    assert parse_pointer("") == ()
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a/b") == ("a", "b")
    assert parse_pointer("/a//b") == ("a", "", "b")


def test_parse_pointer_decodes_escapes_in_order():
    assert parse_pointer("/a~1b") == ("a/b",)
    assert parse_pointer("/m~0n") == ("m~n",)
    assert parse_pointer("/~01") == ("~1",)


@pytest.mark.parametrize("pointer", ["a", "a/b", "/a~", "/a~2", "/~", "/~x/b", "~0"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("pointer", [None, 1, b"/a", ["/a"]])
def test_parse_pointer_rejects_non_string(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


# --- parse_patch -----------------------------------------------------------


def test_parse_patch_empty_list():
    assert parse_patch([]) == ()


def test_parse_patch_returns_operations_in_order():
    ops = parse_patch(
        [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "remove", "path": "/a"},
            {"op": "add", "path": "/b", "value": None},
            {"op": "replace", "path": "", "value": {}},
        ]
    )
    assert [op.op for op in ops] == ["test", "remove", "add", "replace"]
    assert ops[0].tokens == ("a",)
    assert ops[1].value is None
    assert ops[3].tokens == ()


def test_parse_patch_copies_values():
    value = {"k": [1]}
    (op,) = parse_patch([{"op": "add", "path": "/v", "value": value}])
    value["k"].append(2)
    assert op.value == {"k": [1]}


def test_supported_ops():
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


@pytest.mark.parametrize("patch", [None, "[]", b"[]", {"op": "add"}, 42, {}])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(JsonPatchError, match="patch must be a list"):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("add", "must be an object"),
        (["add", "/a"], "must be an object"),
        ({1: "add"}, "member names must be strings"),
        ({"path": "/a"}, "'op' must be one of"),
        ({"op": "move", "path": "/a", "from": "/b"}, "'op' must be one of"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "'op' must be one of"),
        ({"op": "ADD", "path": "/a", "value": 1}, "'op' must be one of"),
        ({"op": None, "path": "/a"}, "'op' must be one of"),
        ({"op": "add", "path": "/a"}, "missing members: value"),
        ({"op": "replace", "path": "/a"}, "missing members: value"),
        ({"op": "test", "path": "/a"}, "missing members: value"),
        ({"op": "remove"}, "missing members: path"),
        ({"op": "remove", "path": "/a", "value": 1}, "unsupported members: value"),
        ({"op": "add", "path": "/a", "value": 1, "from": "/b"}, "unsupported members"),
        ({"op": "add", "path": "a", "value": 1}, "'path'"),
        ({"op": "add", "path": None, "value": 1}, "'path'"),
        ({"op": "add", "path": "/a~2", "value": 1}, "'path'"),
        ({"op": "remove", "path": ""}, "cannot remove the root"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": [math.inf]}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {"k": -math.inf}}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string object key"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "unsupported type tuple"),
        ({"op": "add", "path": "/a", "value": {1, 2}}, "unsupported type set"),
        ({"op": "test", "path": "/a", "value": b"x"}, "unsupported type bytes"),
    ],
)
def test_parse_patch_rejects_malformed_operations(raw, message):
    with pytest.raises(JsonPatchError, match=message):
        parse_patch([raw])


def test_parse_patch_error_names_operation_index():
    with pytest.raises(JsonPatchError, match="operation 1"):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "nope", "path": "/a"}])


# --- PatchOperation --------------------------------------------------------


def test_patch_operation_validates_on_construction():
    assert PatchOperation("add", "/a~1b", 1).tokens == ("a/b",)
    with pytest.raises(JsonPatchError):
        PatchOperation("move", "/a")
    with pytest.raises(JsonPatchError):
        PatchOperation("add", "bad", 1)
    with pytest.raises(JsonPatchError):
        PatchOperation("remove", "/a", 1)
    with pytest.raises(JsonPatchError):
        PatchOperation("add", "/a", object())


def test_patch_operation_instances_are_accepted_by_apply():
    ops = parse_patch([{"op": "replace", "path": "/a", "value": 2}])
    assert apply_patch({"a": 1}, ops) == {"a": 2}
    assert apply_patch({"a": 1}, [PatchOperation("remove", "/a")]) == {}


# --- apply_patch: happy paths ----------------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = _doc()
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["list"] is not doc["list"]


def test_add_object_member_appends_key_in_order():
    result = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
    assert list(result) == ["a", "b"]


def test_add_existing_member_replaces_value_keeping_position():
    result = apply_patch({"a": 1, "b": 2}, [{"op": "add", "path": "/a", "value": 9}])
    assert list(result.items()) == [("a", 9), ("b", 2)]


def test_add_array_insert_boundaries():
    doc = {"l": [1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/l/0", "value": 0}]) == {"l": [0, 1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 9}]) == {"l": [1, 9, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 3}]) == {"l": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 3}]) == {"l": [1, 2, 3]}


def test_add_to_empty_array_and_object():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]) == ["x"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]) == ["x"]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_with_escaped_keys():
    result = apply_patch(
        {},
        [
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
        ],
    )
    assert result == {"a/b": 1, "m~n": 2}


def test_added_value_is_not_shared_with_patch():
    value = {"k": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["k"].append(2)
    assert value == {"k": [1]}


def test_remove_object_member_and_array_elements():
    doc = _doc()
    result = apply_patch(
        doc,
        [
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/list/0"},
            {"op": "remove", "path": "/list/1"},
            {"op": "remove", "path": "/nested/x/y"},
        ],
    )
    assert result == {"list": [2], "nested": {"x": {}}}


def test_replace_member_element_and_root():
    doc = _doc()
    result = apply_patch(
        doc,
        [
            {"op": "replace", "path": "/a", "value": None},
            {"op": "replace", "path": "/list/2", "value": [3]},
            {"op": "replace", "path": "/nested/x/y", "value": False},
        ],
    )
    assert result == {"a": None, "list": [1, 2, [3]], "nested": {"x": {"y": False}}}
    assert apply_patch(doc, [{"op": "replace", "path": "", "value": "s"}]) == "s"


def test_test_operation_success():
    doc = _doc()
    patch = [
        {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        {"op": "test", "path": "/a", "value": 1},
        {"op": "test", "path": "/a", "value": 1.0},
        {"op": "test", "path": "/list", "value": [1, 2, 3]},
        {"op": "test", "path": "/nested/x", "value": {"y": "z"}},
        {"op": "test", "path": "/list/2", "value": 3},
    ]
    assert apply_patch(doc, patch) == doc


def test_test_object_equality_ignores_key_order():
    doc = {"o": {"a": 1, "b": 2}}
    assert apply_patch(doc, [{"op": "test", "path": "/o", "value": {"b": 2, "a": 1}}]) == doc


def test_test_null_value():
    assert apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}]) == {
        "a": None
    }


def test_operations_apply_sequentially():
    result = apply_patch(
        {"l": []},
        [
            {"op": "add", "path": "/l/-", "value": 1},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "test", "path": "/l", "value": [1, 2]},
            {"op": "replace", "path": "/l/0", "value": 0},
            {"op": "remove", "path": "/l/1"},
        ],
    )
    assert result == {"l": [0]}


def test_apply_is_deterministic():
    patch = [
        {"op": "add", "path": "/z", "value": 1},
        {"op": "add", "path": "/a", "value": 2},
    ]
    first = apply_patch({"m": 0}, patch)
    second = apply_patch({"m": 0}, patch)
    assert first == second
    assert list(first) == list(second) == ["m", "z", "a"]


def test_scalar_documents():
    assert apply_patch(5, [{"op": "test", "path": "", "value": 5}]) == 5
    assert apply_patch(None, [{"op": "replace", "path": "", "value": 1}]) == 1


# --- apply_patch: failures and rollback ------------------------------------


@pytest.mark.parametrize(
    ("op", "message"),
    [
        ({"op": "add", "path": "/missing/x", "value": 1}, "does not exist"),
        ({"op": "add", "path": "/list/4", "value": 1}, "out of range"),
        ({"op": "add", "path": "/list/01", "value": 1}, "not a valid array index"),
        ({"op": "add", "path": "/list/-1", "value": 1}, "not a valid array index"),
        ({"op": "add", "path": "/list/+1", "value": 1}, "not a valid array index"),
        ({"op": "add", "path": "/list/1 ", "value": 1}, "not a valid array index"),
        ({"op": "add", "path": "/list/", "value": 1}, "not a valid array index"),
        ({"op": "add", "path": "/list/١", "value": 1}, "not a valid array index"),
        ({"op": "add", "path": "/a/b", "value": 1}, "scalar"),
        ({"op": "remove", "path": "/missing"}, "does not exist"),
        ({"op": "remove", "path": "/list/3"}, "out of range"),
        ({"op": "remove", "path": "/list/-"}, "only valid for add"),
        ({"op": "remove", "path": "/a/b"}, "scalar"),
        ({"op": "replace", "path": "/missing", "value": 1}, "does not exist"),
        ({"op": "replace", "path": "/list/3", "value": 1}, "out of range"),
        ({"op": "replace", "path": "/list/-", "value": 1}, "only valid for add"),
        ({"op": "replace", "path": "/a/b", "value": 1}, "scalar"),
        ({"op": "test", "path": "/missing", "value": 1}, "does not exist"),
        ({"op": "test", "path": "/list/3", "value": 1}, "out of range"),
        ({"op": "test", "path": "/list/-", "value": 1}, "only valid for add"),
        ({"op": "test", "path": "/a", "value": 2}, "test failed"),
        ({"op": "test", "path": "/a", "value": "1"}, "test failed"),
        ({"op": "test", "path": "/a", "value": True}, "test failed"),
        ({"op": "test", "path": "/list", "value": [1, 2]}, "test failed"),
        ({"op": "test", "path": "/list", "value": [3, 2, 1]}, "test failed"),
        ({"op": "test", "path": "/nested", "value": {}}, "test failed"),
        ({"op": "test", "path": "/nested/x", "value": {"y": "z", "w": 1}}, "test failed"),
        ({"op": "test", "path": "", "value": None}, "test failed"),
    ],
)
def test_apply_failures(op, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(_doc(), [op])


def test_bool_and_number_are_distinct_in_test():
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": False}])


def test_failure_rolls_back_all_operations():
    doc = _doc()
    before = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/new", "value": 1},
        {"op": "remove", "path": "/list/0"},
        {"op": "replace", "path": "/nested/x/y", "value": "changed"},
        {"op": "test", "path": "/a", "value": 999},
    ]
    with pytest.raises(JsonPatchError, match=r"operation 3 \(test\)"):
        apply_patch(doc, patch)
    assert doc == before


def test_malformed_later_operation_rejected_before_any_change():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "remove"}])
    assert doc == {"a": 1}


def test_success_does_not_mutate_input():
    doc = _doc()
    before = copy.deepcopy(doc)
    apply_patch(
        doc,
        [
            {"op": "remove", "path": "/nested/x"},
            {"op": "add", "path": "/list/0", "value": 0},
        ],
    )
    assert doc == before


@pytest.mark.parametrize(
    "document",
    [
        float("nan"),
        {"a": math.inf},
        {1: "a"},
        (1, 2),
        {"a": {1, 2}},
        [object()],
    ],
)
def test_apply_rejects_non_json_document(document):
    with pytest.raises(JsonPatchError, match="document"):
        apply_patch(document, [])


def test_apply_rejects_non_list_patch():
    with pytest.raises(JsonPatchError, match="patch must be a list"):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})


def test_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
