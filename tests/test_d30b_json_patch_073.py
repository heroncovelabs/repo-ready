import copy

import pytest

from repo_ready.d30b_json_patch_073 import (
    JsonPatchError,
    PatchOperation,
    PatchTestFailedError,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- parse_pointer ---------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("", ()),
        ("/", ("",)),
        ("/a/b", ("a", "b")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("/0/-", ("0", "-")),
        ("//", ("", "")),
    ],
)
def test_parse_pointer_valid(path, expected):
    assert parse_pointer(path) == expected


@pytest.mark.parametrize("path", ["a", "a/b", "/~", "/~2", "/a~", "/~a", "/x/~/y"])
def test_parse_pointer_rejects_malformed(path):
    with pytest.raises(JsonPatchError):
        parse_pointer(path)


@pytest.mark.parametrize("path", [None, 1, ["/a"], b"/a"])
def test_parse_pointer_rejects_non_string(path):
    with pytest.raises(JsonPatchError):
        parse_pointer(path)


# --- parse_patch -----------------------------------------------------------


def test_parse_patch_empty():
    assert parse_patch([]) == ()


def test_parse_patch_builds_operations_in_order():
    ops = parse_patch(
        [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "remove", "path": "/a"},
            {"op": "add", "path": "/b", "value": None},
            {"op": "replace", "path": "", "value": {}},
        ]
    )
    assert ops == (
        PatchOperation("test", "/a", 1),
        PatchOperation("remove", "/a"),
        PatchOperation("add", "/b", None),
        PatchOperation("replace", "", {}),
    )


@pytest.mark.parametrize("patch", ["[]", b"[]", {"op": "add"}, None, 5])
def test_parse_patch_rejects_non_sequence(patch):
    with pytest.raises(JsonPatchError, match="sequence"):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ("add", "must be an object"),
        ({"path": "/a"}, "unsupported op"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": 1, "path": "/a"}, "unsupported op"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "add", "path": "/a"}, "requires 'value'"),
        ({"op": "replace", "path": "/a"}, "requires 'value'"),
        ({"op": "test", "path": "/a"}, "requires 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected member"),
        ({"op": "add", "path": "/a", "value": 1, "from": "/b"}, "unexpected member"),
        ({"op": "add", "path": "a", "value": 1}, "start with '/'"),
        ({"op": "add", "path": "/~2", "value": 1}, "escape"),
        ({"op": "add", "path": None, "value": 1}, "must be a string"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": float("inf")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "not a string"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "not a JSON type"),
        ({"op": "add", "path": "/a", "value": {"s": {1}}}, "not a JSON type"),
    ],
)
def test_parse_patch_rejects_malformed_records(record, message):
    with pytest.raises(JsonPatchError, match=message):
        parse_patch([record])


def test_parse_patch_error_names_operation_index():
    with pytest.raises(JsonPatchError, match="operation 1"):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove"}])


def test_patch_operation_validates_directly():
    with pytest.raises(JsonPatchError):
        PatchOperation("move", "/a")
    with pytest.raises(JsonPatchError):
        PatchOperation("remove", "/a", 1)
    with pytest.raises(JsonPatchError):
        PatchOperation("add", "bad", 1)
    assert PatchOperation("add", "/a~1b", 1).tokens == ("a/b",)


# --- apply_patch: happy paths ----------------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1, 2]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_add_object_member_and_overwrite():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_array_insert_positions():
    doc = {"x": [1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/x/0", "value": 0}]) == {"x": [0, 1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/x/1", "value": 9}]) == {"x": [1, 9, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/x/2", "value": 3}]) == {"x": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/x/-", "value": 3}]) == {"x": [1, 2, 3]}


def test_add_to_empty_containers():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "a"}]) == ["a"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]) == ["a"]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_and_replace_root():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]
    assert apply_patch([1], [{"op": "replace", "path": "", "value": None}]) is None


def test_remove_object_member_and_array_element():
    doc = {"a": 1, "b": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/a"}]) == {"b": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/b/0"}]) == {"a": 1, "b": [2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/b/2"}]) == {"a": 1, "b": [1, 2]}


def test_replace_existing_values():
    doc = {"a": {"b": [1, 2]}}
    assert apply_patch(doc, [{"op": "replace", "path": "/a/b/1", "value": "z"}]) == {
        "a": {"b": [1, "z"]}
    }
    assert apply_patch(doc, [{"op": "replace", "path": "/a", "value": 0}]) == {"a": 0}


def test_escaped_keys():
    doc = {"a/b": 1, "m~n": 2}
    result = apply_patch(
        doc,
        [
            {"op": "test", "path": "/a~1b", "value": 1},
            {"op": "replace", "path": "/m~0n", "value": 3},
        ],
    )
    assert result == {"a/b": 1, "m~n": 3}


def test_test_operation_passes_for_equal_values():
    doc = {"a": [1, {"b": None}], "n": 1.0, "s": "x", "t": True}
    patch = [
        {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        {"op": "test", "path": "/a/1", "value": {"b": None}},
        {"op": "test", "path": "/n", "value": 1},
        {"op": "test", "path": "/t", "value": True},
    ]
    assert apply_patch(doc, patch) == doc


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (1, True),
        (True, 1),
        (0, False),
        (False, None),
        ("1", 1),
        ([1, 2], [2, 1]),
        ([1], [1, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": 1}, {"a": True}),
        ([0], [False]),
    ],
)
def test_test_operation_is_type_strict(actual, expected):
    with pytest.raises(PatchTestFailedError):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_operations_apply_sequentially_in_order():
    patch = [
        {"op": "add", "path": "/list", "value": []},
        {"op": "add", "path": "/list/-", "value": "first"},
        {"op": "add", "path": "/list/0", "value": "zeroth"},
        {"op": "test", "path": "/list", "value": ["zeroth", "first"]},
        {"op": "remove", "path": "/list/1"},
    ]
    assert apply_patch({}, patch) == {"list": ["zeroth"]}


def test_accepts_patch_operation_objects():
    ops = parse_patch([{"op": "add", "path": "/a", "value": [1]}])
    assert apply_patch({}, ops) == {"a": [1]}
    assert apply_patch({}, list(ops)) == {"a": [1]}


def test_added_value_is_not_aliased():
    value = {"inner": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
    value["inner"].append(2)
    assert result == {"a": {"inner": [1]}}


def test_deterministic_repeat_application():
    doc = {"b": 1, "a": [3, 2, 1]}
    patch = [{"op": "add", "path": "/c", "value": 0}, {"op": "remove", "path": "/a/0"}]
    first = apply_patch(doc, patch)
    second = apply_patch(doc, patch)
    assert first == second == {"b": 1, "a": [2, 1], "c": 0}
    assert list(first) == list(second) == ["b", "a", "c"]


# --- apply_patch: failures and atomic rollback ------------------------------


@pytest.mark.parametrize(
    ("doc", "op"),
    [
        ({"a": 1}, {"op": "remove", "path": "/missing"}),
        ({"a": 1}, {"op": "replace", "path": "/missing", "value": 1}),
        ({"a": 1}, {"op": "test", "path": "/missing", "value": 1}),
        ({"a": 1}, {"op": "add", "path": "/missing/child", "value": 1}),
        ({"a": 1}, {"op": "add", "path": "/a/child", "value": 1}),
        ({"a": "str"}, {"op": "test", "path": "/a/0", "value": "s"}),
        ([1, 2], {"op": "add", "path": "/3", "value": 0}),
        ([1, 2], {"op": "remove", "path": "/2"}),
        ([1, 2], {"op": "replace", "path": "/2", "value": 0}),
        ([1, 2], {"op": "remove", "path": "/-"}),
        ([1, 2], {"op": "replace", "path": "/-", "value": 0}),
        ([1, 2], {"op": "test", "path": "/-", "value": 0}),
        ([1, 2], {"op": "add", "path": "/01", "value": 0}),
        ([1, 2], {"op": "add", "path": "/-1", "value": 0}),
        ([1, 2], {"op": "add", "path": "/+1", "value": 0}),
        ([1, 2], {"op": "add", "path": "/1.0", "value": 0}),
        ([1, 2], {"op": "add", "path": "/ 1", "value": 0}),
        ([1, 2], {"op": "add", "path": "/1\n", "value": 0}),
        ([1, 2], {"op": "add", "path": "/", "value": 0}),
        ([], {"op": "remove", "path": "/0"}),
        ([], {"op": "test", "path": "/0", "value": 0}),
        ({}, {"op": "remove", "path": ""}),
        (5, {"op": "add", "path": "/a", "value": 0}),
    ],
)
def test_invalid_application_raises(doc, op):
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [op])


def test_failure_rolls_back_all_prior_operations():
    doc = {"a": 1, "list": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/list/0"},
        {"op": "replace", "path": "/a", "value": 100},
        {"op": "test", "path": "/a", "value": 1},
    ]
    with pytest.raises(PatchTestFailedError, match="/a"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_validation_error_mid_patch_leaves_document_untouched():
    doc = {"a": [1]}
    snapshot = copy.deepcopy(doc)
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}, {"op": "bogus", "path": ""}])
    assert doc == snapshot


@pytest.mark.parametrize(
    "doc",
    [float("nan"), {"a": float("-inf")}, {1: "x"}, (1, 2), {"a": {1, 2}}, object()],
)
def test_rejects_non_json_document(doc):
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [])


@pytest.mark.parametrize("patch", ["[]", None, {"op": "add", "path": "", "value": 1}])
def test_apply_rejects_non_sequence_patch(patch):
    with pytest.raises(JsonPatchError):
        apply_patch({}, patch)


def test_errors_are_value_errors():
    assert issubclass(JsonPatchError, ValueError)
    assert issubclass(PatchTestFailedError, JsonPatchError)
