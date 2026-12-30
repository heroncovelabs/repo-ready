from __future__ import annotations

import copy

import pytest

from repo_ready.d30a_json_patch_063 import (
    MISSING,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


def _doc() -> dict:
    return {"name": "svc", "tags": ["a", "b"], "meta": {"owner": "ops", "n": 1}}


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
def test_parse_pointer_decodes_tokens(pointer: str, tokens: tuple[str, ...]) -> None:
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", " /a", "/a~", "/a~2", "/~", "/a~/b", "#/a"])
def test_parse_pointer_rejects_malformed(pointer: str) -> None:
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


def test_parse_pointer_rejects_non_string() -> None:
    with pytest.raises(JsonPatchError):
        parse_pointer(None)  # type: ignore[arg-type]


# --- parsing --------------------------------------------------------------


def test_parse_patch_empty_and_order() -> None:
    assert parse_patch([]) == ()
    ops = parse_patch(
        [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "remove", "path": "/a"},
            PatchOperation("add", "/b", [1]),
        ]
    )
    assert [op.op for op in ops] == ["test", "remove", "add"]
    assert ops[1].value is MISSING
    assert ops[0].to_dict() == {"op": "test", "path": "/a", "value": 1}
    assert ops[1].to_dict() == {"op": "remove", "path": "/a"}


def test_add_with_null_value_is_allowed() -> None:
    assert parse_patch([{"op": "add", "path": "/a", "value": None}])[0].value is None


@pytest.mark.parametrize("patch", ["[]", b"[]", {"op": "add"}, None, 3, {1, 2}])
def test_parse_patch_rejects_non_list(patch: object) -> None:
    with pytest.raises(JsonPatchError, match="list of operations"):
        parse_patch(patch)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("add", "must be an object"),
        (["op", "add"], "must be an object"),
        ({"path": "/a", "value": 1}, "missing 'op'"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": 1, "path": "/a"}, "'op' must be a string"),
        ({"op": "add", "path": 5, "value": 1}, "'path' must be a string"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported members"),
        ({"op": "move", "path": "/a"}, "unsupported op"),
        ({"op": "copy", "path": "/a"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": "", "path": "/a"}, "unsupported op"),
        ({"op": "add", "path": "/a"}, "requires a 'value'"),
        ({"op": "replace", "path": "/a"}, "requires a 'value'"),
        ({"op": "test", "path": "/a"}, "requires a 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "must not have a 'value'"),
        ({"op": "add", "path": "a", "value": 1}, "start with '/'"),
        ({"op": "add", "path": "/a~", "value": 1}, "escape"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": float("inf")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "non-JSON type"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string object key"),
        ({"op": "add", "path": "/a", "value": [b"x"]}, "non-JSON type"),
    ],
)
def test_parse_patch_rejects_malformed_operation(raw: object, message: str) -> None:
    with pytest.raises(JsonPatchError, match=message):
        parse_patch([{"op": "test", "path": "", "value": 0}, raw])  # type: ignore[list-item]


def test_parse_patch_error_names_operation_index() -> None:
    with pytest.raises(JsonPatchError, match=r"^operation 1: "):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove"}])


def test_patch_operation_rejects_cyclic_value() -> None:
    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises(JsonPatchError, match="cycle"):
        PatchOperation("add", "/a", cyclic)


def test_patch_operation_allows_shared_non_cyclic_value() -> None:
    shared = [1]
    PatchOperation("add", "/a", [shared, shared])


# --- add ------------------------------------------------------------------


def test_add_object_member_and_overwrite() -> None:
    result = apply_patch(_doc(), [{"op": "add", "path": "/new", "value": 1}, {"op": "add", "path": "/name", "value": "x"}])
    assert result["new"] == 1
    assert result["name"] == "x"


def test_add_array_insert_boundaries() -> None:
    patch = [
        {"op": "add", "path": "/tags/0", "value": "first"},
        {"op": "add", "path": "/tags/3", "value": "end"},
        {"op": "add", "path": "/tags/-", "value": "appended"},
    ]
    assert apply_patch(_doc(), patch)["tags"] == ["first", "a", "b", "end", "appended"]


def test_add_to_empty_array_and_empty_key() -> None:
    assert apply_patch([], [{"op": "add", "path": "/0", "value": 1}]) == [1]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": 1}]) == [1]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_root_replaces_document() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_escaped_keys() -> None:
    result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/c~0d", "value": 2}])
    assert result == {"a/b": 1, "c~d": 2}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/tags/3", "out of range"),
        ("/tags/01", "leading zeros"),
        ("/tags/-1", "non-negative integer"),
        ("/tags/+1", "non-negative integer"),
        ("/tags/ 1", "non-negative integer"),
        ("/tags/1 ", "non-negative integer"),
        ("/tags/1.0", "non-negative integer"),
        ("/tags/١", "non-negative integer"),
        ("/tags/", "non-negative integer"),
        ("/missing/x", "does not exist"),
        ("/name/x", "not an object or array"),
        ("/name/x/y", "traverses a scalar"),
        ("/tags/-/x", "non-negative integer"),
    ],
)
def test_add_invalid_targets(path: str, message: str) -> None:
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(_doc(), [{"op": "add", "path": path, "value": 1}])


# --- remove ---------------------------------------------------------------


def test_remove_member_and_array_items() -> None:
    patch = [
        {"op": "remove", "path": "/meta/owner"},
        {"op": "remove", "path": "/tags/1"},
        {"op": "remove", "path": "/tags/0"},
    ]
    assert apply_patch(_doc(), patch) == {"name": "svc", "tags": [], "meta": {"n": 1}}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("", "whole document"),
        ("/absent", "does not exist"),
        ("/tags/2", "out of range"),
        ("/tags/-", "non-negative integer"),
        ("/name/0", "not an object or array"),
    ],
)
def test_remove_invalid_targets(path: str, message: str) -> None:
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(_doc(), [{"op": "remove", "path": path}])


def test_remove_from_empty_array_fails() -> None:
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([], [{"op": "remove", "path": "/0"}])


# --- replace --------------------------------------------------------------


def test_replace_member_item_and_root() -> None:
    patch = [
        {"op": "replace", "path": "/meta/n", "value": 2},
        {"op": "replace", "path": "/tags/1", "value": "z"},
    ]
    result = apply_patch(_doc(), patch)
    assert result["meta"]["n"] == 2
    assert result["tags"] == ["a", "z"]
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]) is None


@pytest.mark.parametrize(("path", "message"), [("/absent", "does not exist"), ("/tags/2", "out of range"), ("/tags/-", "non-negative")])
def test_replace_invalid_targets(path: str, message: str) -> None:
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(_doc(), [{"op": "replace", "path": path, "value": 1}])


# --- test -----------------------------------------------------------------


def test_test_operation_passes() -> None:
    patch = [
        {"op": "test", "path": "", "value": _doc()},
        {"op": "test", "path": "/meta/n", "value": 1.0},
        {"op": "test", "path": "/tags/1", "value": "b"},
    ]
    assert apply_patch(_doc(), patch) == _doc()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("/meta/n", True),
        ("/meta/n", "1"),
        ("/name", "SVC"),
        ("/tags", ["b", "a"]),
        ("/meta", {"owner": "ops"}),
        ("/tags/0", None),
    ],
)
def test_test_operation_mismatch(path: str, value: object) -> None:
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch(_doc(), [{"op": "test", "path": path, "value": value}])


def test_test_missing_target() -> None:
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch(_doc(), [{"op": "test", "path": "/absent", "value": None}])


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (1, 1.0, True),
        (True, 1, False),
        (0, False, False),
        (True, True, True),
        (None, None, True),
        (None, 0, False),
        ({"a": [1, {"b": 2}]}, {"a": [1.0, {"b": 2}]}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        ([1, 2], [1, 2, 3], False),
        ({}, [], False),
        ("", "", True),
    ],
)
def test_json_equal(left: object, right: object, expected: bool) -> None:
    assert json_equal(left, right) is expected


# --- atomicity and isolation ---------------------------------------------


def test_failed_patch_leaves_document_untouched() -> None:
    document = _doc()
    snapshot = copy.deepcopy(document)
    patch = [
        {"op": "add", "path": "/tags/-", "value": "c"},
        {"op": "remove", "path": "/meta/owner"},
        {"op": "replace", "path": "/name", "value": "changed"},
        {"op": "test", "path": "/name", "value": "svc"},
    ]
    with pytest.raises(JsonPatchError, match=r"^operation 3 \(test '/name'\): test failed"):
        apply_patch(document, patch)
    assert document == snapshot


def test_successful_patch_does_not_mutate_input() -> None:
    document = _doc()
    snapshot = copy.deepcopy(document)
    result = apply_patch(document, [{"op": "add", "path": "/meta/x", "value": 1}])
    assert document == snapshot
    assert result is not document
    assert result["meta"] is not document["meta"]


def test_result_does_not_alias_patch_values() -> None:
    value = {"inner": [1]}
    patch = [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/a/inner/-", "value": 2}]
    result = apply_patch({}, patch)
    assert result == {"a": {"inner": [1, 2]}}
    assert value == {"inner": [1]}


def test_empty_patch_returns_equal_copy() -> None:
    document = _doc()
    result = apply_patch(document, [])
    assert result == document
    assert result is not document


def test_malformed_later_operation_rejected_before_any_apply() -> None:
    document = _doc()
    with pytest.raises(JsonPatchError, match=r"^operation 1: "):
        apply_patch(document, [{"op": "remove", "path": "/name"}, {"op": "add", "path": "/x"}])
    assert document == _doc()


def test_apply_is_deterministic() -> None:
    patch = [{"op": "add", "path": f"/k{i}", "value": i} for i in range(5)]
    first = apply_patch({}, patch)
    second = apply_patch({}, patch)
    assert first == second
    assert list(first) == ["k0", "k1", "k2", "k3", "k4"]


@pytest.mark.parametrize("document", [{"a": float("nan")}, {1: "a"}, (1,), {"a": object()}])
def test_apply_rejects_non_json_document(document: object) -> None:
    with pytest.raises(JsonPatchError, match="document"):
        apply_patch(document, [])


def test_apply_scalar_documents() -> None:
    assert apply_patch("text", [{"op": "test", "path": "", "value": "text"}]) == "text"
    with pytest.raises(JsonPatchError, match="not an object or array"):
        apply_patch(5, [{"op": "add", "path": "/a", "value": 1}])
