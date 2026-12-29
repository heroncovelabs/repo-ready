import copy

import pytest

from repo_ready.d29a_json_patch_013 import (
    InvalidPatchError,
    JsonPatchError,
    PatchApplyError,
    PatchOperation,
    PatchTestError,
    apply_patch,
    format_pointer,
    parse_operation,
    parse_patch,
    parse_pointer,
)


# --- pointers -------------------------------------------------------------


@pytest.mark.parametrize(
    ("pointer", "tokens"),
    [
        ("", ()),
        ("/", ("",)),
        ("/foo", ("foo",)),
        ("/foo/0", ("foo", "0")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("/a//b", ("a", "", "b")),
        ("/ ", (" ",)),
    ],
)
def test_parse_pointer(pointer, tokens):
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["foo", "#/foo", "/a~", "/a~2", "/~x", "/ok/~"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(InvalidPatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("pointer", [None, 0, b"/foo", ["foo"]])
def test_parse_pointer_rejects_non_string(pointer):
    with pytest.raises(InvalidPatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("tokens", [(), ("",), ("a/b", "m~n"), ("x", "0", "-")])
def test_format_pointer_round_trips(tokens):
    assert parse_pointer(format_pointer(tokens)) == tokens


def test_format_pointer_escapes():
    assert format_pointer(["a/b", "m~n"]) == "/a~1b/m~0n"


@pytest.mark.parametrize("tokens", ["abc", [1], [None]])
def test_format_pointer_rejects_bad_tokens(tokens):
    with pytest.raises(InvalidPatchError):
        format_pointer(tokens)


# --- operation parsing ----------------------------------------------------


def test_parse_operation_builds_dataclass():
    operation = parse_operation({"op": "add", "path": "/a~1b", "value": [1]})
    assert operation == PatchOperation(op="add", path="/a~1b", tokens=("a/b",), value=[1])


def test_parse_operation_remove_has_no_value():
    operation = parse_operation({"op": "remove", "path": "/x"})
    assert operation.value is None
    assert operation.to_record() == {"op": "remove", "path": "/x"}


def test_parse_operation_copies_value():
    value = {"nested": [1, 2]}
    operation = parse_operation({"op": "add", "path": "/x", "value": value})
    value["nested"].append(3)
    assert operation.value == {"nested": [1, 2]}


@pytest.mark.parametrize(
    "record",
    [
        None,
        [],
        "add",
        {},
        {"path": "/a", "value": 1},
        {"op": "move", "path": "/a", "from": "/b"},
        {"op": "copy", "path": "/a", "from": "/b"},
        {"op": "ADD", "path": "/a", "value": 1},
        {"op": " add", "path": "/a", "value": 1},
        {"op": ["add"], "path": "/a", "value": 1},
        {"op": "add", "value": 1},
        {"op": "add", "path": "/a"},
        {"op": "replace", "path": "/a"},
        {"op": "test", "path": "/a"},
        {"op": "remove", "path": "/a", "value": 1},
        {"op": "add", "path": "/a", "value": 1, "from": "/b"},
        {"op": "add", "path": "a", "value": 1},
        {"op": "add", "path": None, "value": 1},
        {"op": "add", "path": "/a~", "value": 1},
        {"op": "add", "path": "/a", "value": float("nan")},
        {"op": "add", "path": "/a", "value": float("inf")},
        {"op": "add", "path": "/a", "value": [float("-inf")]},
        {"op": "add", "path": "/a", "value": {1: "x"}},
        {"op": "add", "path": "/a", "value": (1, 2)},
        {"op": "add", "path": "/a", "value": {"s": {1, 2}}},
        {"op": "add", "path": "/a", "value": b"bytes"},
        {"op": "add", "path": "/a", "value": object()},
    ],
)
def test_parse_operation_rejects_malformed_records(record):
    with pytest.raises(InvalidPatchError):
        parse_operation(record)


def test_parse_operation_rejects_cyclic_value():
    value = []
    value.append(value)
    with pytest.raises(InvalidPatchError, match="cycle"):
        parse_operation({"op": "add", "path": "/a", "value": value})


def test_shared_but_acyclic_value_is_accepted():
    shared = [1]
    operation = parse_operation({"op": "add", "path": "/a", "value": [shared, shared]})
    assert operation.value == [[1], [1]]


@pytest.mark.parametrize("patch", [None, "[]", b"[]", {"op": "add"}, 3])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(InvalidPatchError):
        parse_patch(patch)


def test_parse_patch_reports_failing_index():
    with pytest.raises(InvalidPatchError, match="operation 1"):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


def test_parse_patch_empty():
    assert parse_patch([]) == ()


def test_errors_share_base_class():
    assert issubclass(InvalidPatchError, JsonPatchError)
    assert issubclass(PatchTestError, PatchApplyError)
    assert issubclass(JsonPatchError, ValueError)


# --- add ------------------------------------------------------------------


def test_add_object_member_appends_key_in_order():
    result = apply_patch({"b": 1, "a": 2}, [{"op": "add", "path": "/c", "value": 3}])
    assert list(result) == ["b", "a", "c"]


def test_add_replaces_existing_member_in_place():
    result = apply_patch({"a": 1, "b": 2}, [{"op": "add", "path": "/a", "value": 9}])
    assert list(result.items()) == [("a", 9), ("b", 2)]


def test_add_empty_key():
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_nested():
    doc = {"a": {"b": [1, 3]}}
    result = apply_patch(doc, [{"op": "add", "path": "/a/b/1", "value": 2}])
    assert result == {"a": {"b": [1, 2, 3]}}


@pytest.mark.parametrize(
    ("path", "expected"),
    [("/0", [9, 1, 2]), ("/1", [1, 9, 2]), ("/2", [1, 2, 9]), ("/-", [1, 2, 9])],
)
def test_add_array_boundaries(path, expected):
    assert apply_patch([1, 2], [{"op": "add", "path": path, "value": 9}]) == expected


def test_add_to_empty_array():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]) == ["x"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]) == ["x"]


@pytest.mark.parametrize("path", ["/3", "/01", "/-1", "/+1", "/1.0", "/ 1", "/1 ", "/a", "/", "/١"])
def test_add_rejects_bad_array_index(path):
    with pytest.raises(PatchApplyError):
        apply_patch([1, 2], [{"op": "add", "path": path, "value": 9}])


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_missing_parent_fails():
    with pytest.raises(PatchApplyError, match="does not exist"):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


@pytest.mark.parametrize("doc", ["text", 5, None, True])
def test_add_into_scalar_fails(doc):
    with pytest.raises(PatchApplyError):
        apply_patch({"a": doc}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_added_value_is_not_aliased():
    value = {"k": [1]}
    operation = parse_operation({"op": "add", "path": "/x", "value": value})
    result = apply_patch({}, [operation, operation.to_record() | {"path": "/y"}])
    result["x"]["k"].append(2)
    assert result["y"] == {"k": [1]}
    assert operation.value == {"k": [1]}


# --- remove ---------------------------------------------------------------


def test_remove_object_member():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}


@pytest.mark.parametrize(("path", "expected"), [("/0", [2, 3]), ("/2", [1, 2])])
def test_remove_array_boundaries(path, expected):
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": path}]) == expected


@pytest.mark.parametrize("path", ["/3", "/-", "/01", "/-1"])
def test_remove_rejects_bad_array_index(path):
    with pytest.raises(PatchApplyError):
        apply_patch([1, 2, 3], [{"op": "remove", "path": path}])


def test_remove_missing_member_fails():
    with pytest.raises(PatchApplyError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])


def test_remove_from_empty_array_fails():
    with pytest.raises(PatchApplyError):
        apply_patch([], [{"op": "remove", "path": "/0"}])


def test_remove_root_fails():
    with pytest.raises(PatchApplyError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


# --- replace --------------------------------------------------------------


def test_replace_member_keeps_order():
    result = apply_patch({"a": 1, "b": 2}, [{"op": "replace", "path": "/a", "value": None}])
    assert list(result.items()) == [("a", None), ("b", 2)]


@pytest.mark.parametrize(("path", "expected"), [("/0", [9, 2]), ("/1", [1, 9])])
def test_replace_array_boundaries(path, expected):
    assert apply_patch([1, 2], [{"op": "replace", "path": path, "value": 9}]) == expected


@pytest.mark.parametrize("path", ["/2", "/-"])
def test_replace_rejects_out_of_range(path):
    with pytest.raises(PatchApplyError):
        apply_patch([1, 2], [{"op": "replace", "path": path, "value": 9}])


def test_replace_missing_member_fails():
    with pytest.raises(PatchApplyError):
        apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])


def test_replace_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "new"}]) == "new"


# --- test -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (1, 1.0),
        ("x", "x"),
        (None, None),
        ([1, {"a": True}], [1, {"a": True}]),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ({}, {}),
        ([], []),
    ],
)
def test_test_passes_on_equal_values(actual, expected):
    doc = {"v": actual}
    assert apply_patch(doc, [{"op": "test", "path": "/v", "value": expected}]) == doc


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (1, True),
        (0, False),
        (True, 1),
        ([1], [True]),
        ({"a": 0}, {"a": False}),
        (1, "1"),
        (None, False),
        ([1, 2], [2, 1]),
        ([1], [1, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({}, []),
    ],
)
def test_test_fails_on_different_values(actual, expected):
    with pytest.raises(PatchTestError):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_test_root_and_array_element():
    doc = [1, [2]]
    assert apply_patch(doc, [{"op": "test", "path": "", "value": [1, [2]]}]) == doc
    assert apply_patch(doc, [{"op": "test", "path": "/1/0", "value": 2}]) == doc


def test_test_missing_path_fails():
    with pytest.raises(PatchApplyError):
        apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


# --- whole patches and atomicity ------------------------------------------


def test_rfc_style_sequence():
    doc = {"foo": ["bar", "baz"], "x~y": {"a/b": 1}}
    patch = [
        {"op": "test", "path": "/foo/0", "value": "bar"},
        {"op": "add", "path": "/foo/1", "value": "qux"},
        {"op": "remove", "path": "/foo/0"},
        {"op": "replace", "path": "/x~0y/a~1b", "value": 2},
        {"op": "add", "path": "/foo/-", "value": {"k": []}},
        {"op": "add", "path": "/foo/2/k/0", "value": 0},
    ]
    assert apply_patch(doc, patch) == {"foo": ["qux", "baz", {"k": [0]}], "x~y": {"a/b": 2}}


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


@pytest.mark.parametrize("doc", [{}, [], None, 0, "", False])
def test_empty_patch_on_trivial_documents(doc):
    assert apply_patch(doc, ()) == doc


def test_input_document_is_never_mutated():
    doc = {"a": [1, 2], "b": {"c": 3}}
    snapshot = copy.deepcopy(doc)
    apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}, {"op": "remove", "path": "/b/c"}])
    assert doc == snapshot


def test_failure_rolls_back_all_operations():
    doc = {"a": [1, 2], "b": {"c": 3}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "test", "path": "/a/0", "value": 99},
    ]
    with pytest.raises(PatchTestError, match="operation 2"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_invalid_operation_is_rejected_before_any_is_applied():
    doc = {"a": 1}
    with pytest.raises(InvalidPatchError, match="operation 1"):
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}])
    assert doc == {"a": 1}


def test_apply_error_message_names_operation():
    with pytest.raises(PatchApplyError, match=r"operation 1 \(remove '/zz'\)"):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])


def test_apply_accepts_dataclass_operations():
    operations = parse_patch([{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}])
    assert apply_patch({"b": 0}, operations) == {"a": 1}


def test_apply_revalidates_hand_built_dataclass():
    bogus = PatchOperation(op="explode", path="/a", tokens=("a",))
    with pytest.raises(InvalidPatchError):
        apply_patch({}, [bogus])


@pytest.mark.parametrize(
    "doc",
    [{"a": float("nan")}, [object()], {1: "x"}, (1, 2), {"a": {1, 2}}],
)
def test_non_json_document_is_rejected(doc):
    with pytest.raises(InvalidPatchError):
        apply_patch(doc, [])


def test_deterministic_output():
    doc = {"z": 1, "a": {"m": [3, 1]}}
    patch = [{"op": "add", "path": "/b", "value": 2}, {"op": "add", "path": "/a/m/0", "value": 0}]
    results = [apply_patch(doc, patch) for _ in range(3)]
    assert all(list(r) == ["z", "a", "b"] for r in results)
    assert results[0] == results[1] == results[2] == {"z": 1, "a": {"m": [0, 3, 1]}, "b": 2}
