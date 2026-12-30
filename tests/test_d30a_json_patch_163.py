from __future__ import annotations

import copy
import math

import pytest

from repo_ready.d30a_json_patch_163 import (
    MISSING,
    OPERATIONS,
    InvalidDocumentError,
    InvalidPatchError,
    JsonPatchError,
    PatchConflictError,
    PatchOperation,
    PatchTestFailedError,
    apply_patch,
    parse_patch,
    parse_pointer,
)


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
        ("/a//b", ("a", "", "b")),
        ("/ ", (" ",)),
    ],
)
def test_parse_pointer_valid(pointer: str, tokens: tuple[str, ...]) -> None:
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "a/b", " /a", "/~", "/a~2", "/~a", "/a~"])
def test_parse_pointer_rejects_malformed(pointer: str) -> None:
    with pytest.raises(InvalidPatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("pointer", [None, 0, b"/a", ["a"]])
def test_parse_pointer_rejects_non_string(pointer: object) -> None:
    with pytest.raises(InvalidPatchError, match="must be a string"):
        parse_pointer(pointer)  # type: ignore[arg-type]


# --- PatchOperation / parse_patch -----------------------------------------


def test_operations_constant() -> None:
    assert OPERATIONS == ("add", "remove", "replace", "test")


def test_patch_operation_copies_value() -> None:
    value = {"k": [1, 2]}
    operation = PatchOperation("add", "/x", value)
    value["k"].append(3)
    assert operation.value == {"k": [1, 2]}
    assert operation.tokens == ("x",)


def test_patch_operation_is_frozen() -> None:
    operation = PatchOperation("remove", "/x")
    with pytest.raises(AttributeError):
        operation.path = "/y"  # type: ignore[misc]


def test_null_value_is_allowed() -> None:
    assert PatchOperation("add", "/x", None).value is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"op": "move", "path": "/a"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": 1, "path": "/a"}, "unsupported op"),
        ({"op": "add", "path": "/a"}, "requires a value"),
        ({"op": "replace", "path": "/a"}, "requires a value"),
        ({"op": "test", "path": "/a"}, "requires a value"),
        ({"op": "remove", "path": "/a", "value": 1}, "must not have a value"),
        ({"op": "remove", "path": ""}, "cannot remove the document root"),
        ({"op": "add", "path": "a", "value": 1}, "start with '/'"),
        ({"op": "add", "path": "/a", "value": math.nan}, "finite"),
        ({"op": "add", "path": "/a", "value": [math.inf]}, "finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "keys must be strings"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "unsupported JSON value"),
        ({"op": "add", "path": "/a", "value": {"s": {1}}}, "unsupported JSON value"),
    ],
)
def test_patch_operation_validation(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(InvalidPatchError, match=message):
        PatchOperation(**kwargs)  # type: ignore[arg-type]


def test_patch_operation_rejects_cyclic_value() -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(InvalidPatchError, match="cycles"):
        PatchOperation("add", "/a", cyclic)


def test_shared_non_cyclic_references_are_allowed() -> None:
    shared = [1]
    operation = PatchOperation("add", "/a", [shared, shared])
    assert operation.value == [[1], [1]]


def test_parse_patch_empty() -> None:
    assert parse_patch([]) == ()
    assert parse_patch(()) == ()


def test_parse_patch_preserves_order_and_accepts_instances() -> None:
    existing = PatchOperation("remove", "/b")
    operations = parse_patch(
        [{"op": "add", "path": "/a", "value": 1}, existing, {"op": "test", "path": "", "value": {}}]
    )
    assert [op.op for op in operations] == ["add", "remove", "test"]
    assert operations[1] is existing
    assert operations[0].value == 1


@pytest.mark.parametrize("patch", [None, {}, {"op": "add"}, "[]", b"[]", 3])
def test_parse_patch_rejects_non_list(patch: object) -> None:
    with pytest.raises(InvalidPatchError, match="must be a list"):
        parse_patch(patch)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (None, "must be an object"),
        ("add", "must be an object"),
        ([("op", "add")], "must be an object"),
        ({"path": "/a"}, "missing 'op'"),
        ({"op": "remove"}, "missing 'path'"),
        ({}, "missing 'op'"),
        ({"op": "remove", "path": "/a", "from": "/b"}, "unexpected member"),
        ({"op": "remove", "path": "/a", 1: 2}, "unexpected member"),
        ({"op": "copy", "path": "/a"}, "unsupported op"),
    ],
)
def test_parse_patch_rejects_malformed_operation(raw: object, message: str) -> None:
    with pytest.raises(InvalidPatchError, match=message) as info:
        parse_patch([{"op": "remove", "path": "/ok"}, raw])
    assert str(info.value).startswith("operation 1: ")


# --- apply_patch: happy paths ---------------------------------------------


def test_empty_patch_returns_equal_copy() -> None:
    document = {"a": [1, {"b": 2}]}
    result = apply_patch(document, [])
    assert result == document
    assert result is not document
    assert result["a"] is not document["a"]


def test_add_object_member() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_existing_member_replaces_in_place_order() -> None:
    result = apply_patch({"a": 1, "b": 2, "c": 3}, [{"op": "add", "path": "/b", "value": 9}])
    assert list(result.items()) == [("a", 1), ("b", 9), ("c", 3)]


def test_add_new_members_keep_insertion_order() -> None:
    patch = [
        {"op": "add", "path": "/z", "value": 1},
        {"op": "add", "path": "/a", "value": 2},
    ]
    assert list(apply_patch({"m": 0}, patch)) == ["m", "z", "a"]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/arr/0", ["x", 1, 2, 3]),
        ("/arr/1", [1, "x", 2, 3]),
        ("/arr/3", [1, 2, 3, "x"]),
        ("/arr/-", [1, 2, 3, "x"]),
    ],
)
def test_add_array_positions(path: str, expected: list[object]) -> None:
    result = apply_patch({"arr": [1, 2, 3]}, [{"op": "add", "path": path, "value": "x"}])
    assert result == {"arr": expected}


def test_add_to_empty_array() -> None:
    assert apply_patch([], [{"op": "add", "path": "/0", "value": 1}]) == [1]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": 1}]) == [1]


def test_add_and_replace_root() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]
    assert apply_patch([1], [{"op": "replace", "path": "", "value": None}]) is None


def test_scalar_document_root_operations() -> None:
    assert apply_patch(5, [{"op": "test", "path": "", "value": 5.0}]) == 5
    assert apply_patch("s", [{"op": "replace", "path": "", "value": "t"}]) == "t"


def test_escaped_and_empty_keys() -> None:
    document = {"a/b": 1, "m~n": 2, "": 3}
    patch = [
        {"op": "replace", "path": "/a~1b", "value": 10},
        {"op": "remove", "path": "/m~0n"},
        {"op": "replace", "path": "/", "value": 30},
    ]
    assert apply_patch(document, patch) == {"a/b": 10, "": 30}


def test_remove_object_member_and_array_items() -> None:
    document = {"a": 1, "b": [1, 2, 3]}
    patch = [
        {"op": "remove", "path": "/a"},
        {"op": "remove", "path": "/b/0"},
        {"op": "remove", "path": "/b/1"},
    ]
    assert apply_patch(document, patch) == {"b": [2]}


def test_replace_nested_values() -> None:
    document = {"a": {"b": [0, {"c": False}]}}
    patch = [{"op": "replace", "path": "/a/b/1/c", "value": True}]
    assert apply_patch(document, patch) == {"a": {"b": [0, {"c": True}]}}


def test_replace_last_array_item() -> None:
    assert apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 3}]) == [1, 3]


def test_operations_see_earlier_results() -> None:
    patch = [
        {"op": "add", "path": "/a", "value": {}},
        {"op": "add", "path": "/a/b", "value": [1]},
        {"op": "test", "path": "/a/b/0", "value": 1},
        {"op": "replace", "path": "/a/b/0", "value": 2},
    ]
    assert apply_patch({}, patch) == {"a": {"b": [2]}}


def test_digit_keys_address_object_members() -> None:
    assert apply_patch({"01": 1}, [{"op": "remove", "path": "/01"}]) == {}


def test_inserted_values_are_not_aliased() -> None:
    operation = PatchOperation("add", "/a", [1])
    first = apply_patch({}, [operation])
    first["a"].append(2)
    assert operation.value == [1]
    second = apply_patch({}, [operation, PatchOperation("add", "/b", [1])])
    assert second["a"] is not second["b"]


@pytest.mark.parametrize(
    ("document", "value"),
    [
        (1, 1.0),
        (0, -0.0),
        ("s", "s"),
        (None, None),
        (True, True),
        ([1, [2]], [1.0, [2]]),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ({}, {}),
        ([], []),
    ],
)
def test_test_operation_matches(document: object, value: object) -> None:
    assert apply_patch({"x": document}, [{"op": "test", "path": "/x", "value": value}]) == {
        "x": document
    }


@pytest.mark.parametrize(
    ("document", "value"),
    [
        (1, True),
        (True, 1),
        (0, False),
        (None, False),
        (None, 0),
        ("1", 1),
        ([1, 2], [2, 1]),
        ([1], [1, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": 1}, {"b": 1}),
        ({}, []),
        (2**53 + 1, float(2**53)),
    ],
)
def test_test_operation_mismatch(document: object, value: object) -> None:
    with pytest.raises(PatchTestFailedError, match="does not match") as info:
        apply_patch({"x": document}, [{"op": "test", "path": "/x", "value": value}])
    assert info.value.index == 0


# --- apply_patch: errors and atomicity ------------------------------------


@pytest.mark.parametrize(
    ("document", "operation", "message"),
    [
        ({}, {"op": "remove", "path": "/a"}, "does not exist"),
        ({}, {"op": "replace", "path": "/a", "value": 1}, "does not exist"),
        ({}, {"op": "test", "path": "/a", "value": 1}, "does not exist"),
        ({}, {"op": "add", "path": "/a/b", "value": 1}, "does not exist"),
        ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, "not a container"),
        ({"a": "s"}, {"op": "test", "path": "/a/0", "value": "s"}, "does not exist"),
        ([1], {"op": "add", "path": "/2", "value": 1}, "out of range"),
        ([1], {"op": "replace", "path": "/1", "value": 1}, "out of range"),
        ([1], {"op": "remove", "path": "/1"}, "out of range"),
        ([], {"op": "remove", "path": "/0"}, "out of range"),
        ([1], {"op": "remove", "path": "/-"}, "invalid array index"),
        ([1], {"op": "replace", "path": "/-", "value": 1}, "invalid array index"),
        ([1], {"op": "test", "path": "/-", "value": 1}, "invalid array index"),
        ([[1]], {"op": "add", "path": "/-/0", "value": 1}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/01"}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/-1"}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/+1"}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/ 1"}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/1 "}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/1\n"}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/1.0"}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/"}, "invalid array index"),
        ([1, 2], {"op": "remove", "path": "/١"}, "invalid array index"),
        ([1, 2], {"op": "add", "path": "/a", "value": 1}, "invalid array index"),
    ],
)
def test_conflicts(document: object, operation: dict[str, object], message: str) -> None:
    with pytest.raises(PatchConflictError, match=message) as info:
        apply_patch(document, [operation])
    assert info.value.index == 0
    assert str(info.value).startswith("operation 0: ")


def test_failure_rolls_back_earlier_operations() -> None:
    document = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(document)
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "replace", "path": "/a/0", "value": 0},
        {"op": "test", "path": "/a/0", "value": 99},
    ]
    with pytest.raises(PatchTestFailedError) as info:
        apply_patch(document, patch)
    assert info.value.index == 3
    assert document == snapshot


def test_invalid_patch_is_rejected_before_any_operation_runs() -> None:
    document = {"a": 1}
    patch = [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}]
    with pytest.raises(InvalidPatchError, match="operation 1"):
        apply_patch(document, patch)
    assert document == {"a": 1}


def test_success_does_not_mutate_input() -> None:
    document = {"a": [1]}
    result = apply_patch(document, [{"op": "add", "path": "/a/-", "value": 2}])
    assert document == {"a": [1]}
    assert result == {"a": [1, 2]}


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (math.nan, "finite"),
        ({"a": [math.inf]}, "finite"),
        ({1: "a"}, "keys must be strings"),
        ((1, 2), "unsupported JSON value"),
        ({"a": object()}, "unsupported JSON value"),
        (b"bytes", "unsupported JSON value"),
    ],
)
def test_invalid_document(document: object, message: str) -> None:
    with pytest.raises(InvalidDocumentError, match=message):
        apply_patch(document, [])


def test_cyclic_document_is_rejected() -> None:
    document: dict[str, object] = {}
    document["self"] = document
    with pytest.raises(InvalidDocumentError, match="cycles"):
        apply_patch(document, [])


def test_error_hierarchy() -> None:
    for error in (InvalidPatchError, InvalidDocumentError, PatchConflictError):
        assert issubclass(error, JsonPatchError)
        assert issubclass(error, ValueError)
    assert issubclass(PatchTestFailedError, PatchConflictError)


def test_error_messages_do_not_echo_values() -> None:
    secret = "hunter2"
    with pytest.raises(PatchTestFailedError) as info:
        apply_patch({"pw": secret}, [{"op": "test", "path": "/pw", "value": "nope"}])
    assert secret not in str(info.value)
    assert "nope" not in str(info.value)


def test_missing_sentinel_repr() -> None:
    assert repr(MISSING) == "MISSING"
    assert PatchOperation("remove", "/a").value is MISSING


def test_apply_is_deterministic() -> None:
    document = {"b": [3, 1], "a": {"x": None}}
    patch = [
        {"op": "add", "path": "/c", "value": {"z": 1, "y": 2}},
        {"op": "add", "path": "/b/1", "value": 2},
        {"op": "remove", "path": "/a/x"},
    ]
    results = [apply_patch(document, patch) for _ in range(3)]
    assert results[0] == results[1] == results[2]
    assert list(results[0]) == ["b", "a", "c"]
    assert list(results[0]["c"]) == ["z", "y"]
    assert results[0]["b"] == [3, 2, 1]
