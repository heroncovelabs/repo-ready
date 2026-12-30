from __future__ import annotations

import copy
import math

import pytest

from repo_ready.d30a_json_patch_143 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


def _doc():
    return {"name": "svc", "tags": ["a", "b", "c"], "meta": {"owner": "ops", "n": 1}}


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
        ("/ x ", (" x ",)),
    ],
)
def test_parse_pointer_decodes_tokens(pointer, tokens):
    assert parse_pointer(pointer) == tokens


@pytest.mark.parametrize("pointer", ["a", "a/b", "/~", "/~2", "/a~", "/~a", " /a", "#/a"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("pointer", [None, 1, b"/a", ["/a"]])
def test_parse_pointer_rejects_non_strings(pointer):
    with pytest.raises(JsonPatchError, match="string"):
        parse_pointer(pointer)


# --- parse_patch ----------------------------------------------------------


def test_parse_patch_empty_list_yields_no_operations():
    assert parse_patch([]) == ()


def test_parse_patch_builds_operations_in_order():
    ops = parse_patch(
        [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "", "value": None},
        ]
    )
    assert ops == (
        PatchOperation("add", "/a", ("a",), 1, True),
        PatchOperation("remove", "/b", ("b",)),
        PatchOperation("test", "", (), None, True),
    )


@pytest.mark.parametrize("patch", ["[]", b"[]", {"op": "add"}, None, 3])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(JsonPatchError, match="list"):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("add", "must be an object"),
        (["op", "add"], "must be an object"),
        ({"path": "/a", "value": 1}, "missing 'op'"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported 'op'"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported 'op'"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported 'op'"),
        ({"op": None, "path": "/a"}, "unsupported 'op'"),
        ({"op": ["add"], "path": "/a"}, "unsupported 'op'"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "add", "path": "a", "value": 1}, "invalid 'path'"),
        ({"op": "add", "path": None, "value": 1}, "invalid 'path'"),
        ({"op": "add", "path": "/~3", "value": 1}, "invalid 'path'"),
        ({"op": "add", "path": "/a"}, "missing 'value'"),
        ({"op": "replace", "path": "/a"}, "missing 'value'"),
        ({"op": "test", "path": "/a"}, "missing 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected members: value"),
        ({"op": "add", "path": "/a", "value": 1, "from": "/b"}, "unexpected members: from"),
        ({"op": "remove", "path": "/a", "z": 1, "b": 2}, "unexpected members: b, z"),
        ({"op": "remove", "path": ""}, "cannot remove the document root"),
        ({"op": "add", "path": "/a", "value": math.nan}, "finite"),
        ({"op": "add", "path": "/a", "value": [math.inf]}, "finite"),
        ({"op": "add", "path": "/a", "value": {"x": -math.inf}}, "finite"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "tuple"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "keys must be strings"),
        ({"op": "add", "path": "/a", "value": {1, 2}}, "set"),
        ({"op": "add", "path": "/a", "value": b"x"}, "bytes"),
    ],
)
def test_parse_patch_rejects_malformed_operations(raw, message):
    with pytest.raises(JsonPatchError, match=message):
        parse_patch([raw])


def test_parse_patch_reports_failing_index():
    with pytest.raises(JsonPatchError, match="operation 1 "):
        parse_patch([{"op": "test", "path": "", "value": 1}, {"op": "remove"}])


def test_parse_patch_rejects_cyclic_value():
    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises(JsonPatchError, match="cycle"):
        parse_patch([{"op": "add", "path": "/a", "value": cyclic}])


def test_parse_patch_allows_shared_non_cyclic_values():
    shared = [1]
    (op,) = parse_patch([{"op": "add", "path": "/a", "value": [shared, shared]}])
    assert op.value == [[1], [1]]


# --- add ------------------------------------------------------------------


def test_add_new_object_member_is_appended_last():
    result = apply_patch(_doc(), [{"op": "add", "path": "/zeta", "value": 0}])
    assert list(result) == ["name", "tags", "meta", "zeta"]


def test_add_existing_member_replaces_value():
    result = apply_patch(_doc(), [{"op": "add", "path": "/name", "value": "new"}])
    assert result["name"] == "new"
    assert list(result) == ["name", "tags", "meta"]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/tags/0", ["x", "a", "b", "c"]),
        ("/tags/1", ["a", "x", "b", "c"]),
        ("/tags/3", ["a", "b", "c", "x"]),
        ("/tags/-", ["a", "b", "c", "x"]),
    ],
)
def test_add_array_positions(path, expected):
    result = apply_patch(_doc(), [{"op": "add", "path": path, "value": "x"}])
    assert result["tags"] == expected


def test_add_to_empty_array_and_object():
    doc = {"list": [], "obj": {}}
    result = apply_patch(
        doc,
        [
            {"op": "add", "path": "/list/0", "value": 1},
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "add", "path": "/obj/", "value": "empty key"},
        ],
    )
    assert result == {"list": [1, 2], "obj": {"": "empty key"}}


def test_add_at_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_with_escaped_keys():
    result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": True}])
    assert result == {"a/b~c": True}


def test_add_value_is_copied_not_aliased():
    value = {"inner": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["inner"].append(2)
    assert value == {"inner": [1]}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/tags/4", "out of range"),
        ("/tags/01", "leading zeros"),
        ("/tags/-1", "non-negative"),
        ("/tags/+1", "non-negative"),
        ("/tags/1.0", "non-negative"),
        ("/tags/ 1", "non-negative"),
        ("/tags/1\n", "non-negative"),
        ("/tags/١", "non-negative"),
        ("/tags/", "non-negative"),
        ("/tags/" + "9" * 5000, "out of range"),
        ("/missing/x", "does not exist"),
        ("/tags/-/x", "non-negative"),
        ("/name/x", "not a container"),
        ("/meta/n/x", "not a container"),
    ],
)
def test_add_rejects_invalid_targets(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(_doc(), [{"op": "add", "path": path, "value": 1}])


# --- remove ---------------------------------------------------------------


def test_remove_object_member_and_array_element():
    result = apply_patch(
        _doc(),
        [{"op": "remove", "path": "/meta/owner"}, {"op": "remove", "path": "/tags/0"}],
    )
    assert result == {"name": "svc", "tags": ["b", "c"], "meta": {"n": 1}}


def test_remove_last_array_element():
    result = apply_patch(_doc(), [{"op": "remove", "path": "/tags/2"}])
    assert result["tags"] == ["a", "b"]


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/missing", "does not exist"),
        ("/tags/3", "out of range"),
        ("/tags/-", "non-negative"),
        ("/name/x", "not a container"),
    ],
)
def test_remove_rejects_invalid_targets(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(_doc(), [{"op": "remove", "path": path}])


def test_remove_from_empty_array_fails():
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([], [{"op": "remove", "path": "/0"}])


# --- replace --------------------------------------------------------------


def test_replace_preserves_member_position():
    result = apply_patch(_doc(), [{"op": "replace", "path": "/name", "value": "x"}])
    assert list(result) == ["name", "tags", "meta"]
    assert result["name"] == "x"


def test_replace_array_element_and_root():
    assert apply_patch(_doc(), [{"op": "replace", "path": "/tags/1", "value": "B"}])[
        "tags"
    ] == ["a", "B", "c"]
    assert apply_patch(_doc(), [{"op": "replace", "path": "", "value": None}]) is None


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/missing", "does not exist"),
        ("/tags/3", "out of range"),
        ("/tags/-", "non-negative"),
    ],
)
def test_replace_requires_existing_target(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(_doc(), [{"op": "replace", "path": path, "value": 1}])


# --- test -----------------------------------------------------------------


def test_test_op_passes_and_leaves_document_unchanged():
    patch = [
        {"op": "test", "path": "/meta", "value": {"n": 1, "owner": "ops"}},
        {"op": "test", "path": "/tags/2", "value": "c"},
        {"op": "test", "path": "", "value": _doc()},
    ]
    assert apply_patch(_doc(), patch) == _doc()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("/meta/n", True),
        ("/meta/n", "1"),
        ("/meta/n", 2),
        ("/tags", ["c", "b", "a"]),
        ("/tags", ["a", "b"]),
        ("/meta", {"n": 1}),
        ("/name", None),
    ],
)
def test_test_op_mismatch_fails(path, value):
    with pytest.raises(JsonPatchError, match="does not match"):
        apply_patch(_doc(), [{"op": "test", "path": path, "value": value}])


def test_test_op_missing_path_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch(_doc(), [{"op": "test", "path": "/nope", "value": 1}])


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        (1, 1.0, True),
        (0, False, False),
        (True, True, True),
        (None, None, True),
        (None, 0, False),
        ("a", "a", True),
        ([1, [2]], [1, [2.0]], True),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        ([], {}, False),
        ("1", 1, False),
    ],
)
def test_json_equal(left, right, equal):
    assert json_equal(left, right) is equal
    assert json_equal(right, left) is equal


# --- atomicity and documents ---------------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = _doc()
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["tags"] is not doc["tags"]


def test_input_document_is_never_mutated():
    doc = _doc()
    snapshot = copy.deepcopy(doc)
    apply_patch(doc, [{"op": "remove", "path": "/tags/0"}, {"op": "add", "path": "/x", "value": 1}])
    assert doc == snapshot


def test_failure_rolls_back_all_operations():
    doc = _doc()
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/added", "value": 1},
        {"op": "remove", "path": "/tags/0"},
        {"op": "test", "path": "/name", "value": "other"},
    ]
    with pytest.raises(JsonPatchError, match=r"operation 2 \(test\) failed"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_operations_apply_sequentially():
    patch = [
        {"op": "add", "path": "/list", "value": []},
        {"op": "add", "path": "/list/-", "value": 1},
        {"op": "replace", "path": "/list/0", "value": 2},
        {"op": "test", "path": "/list", "value": [2]},
        {"op": "remove", "path": "/list/0"},
    ]
    assert apply_patch({}, patch) == {"list": []}


def test_results_are_deterministic():
    patch = [{"op": "add", "path": f"/k{i}", "value": i} for i in range(5)]
    first = apply_patch({}, patch)
    second = apply_patch({}, patch)
    assert first == second
    assert list(first) == ["k0", "k1", "k2", "k3", "k4"]


@pytest.mark.parametrize("document", [None, True, 0, -1.5, "", [], {}])
def test_scalar_and_empty_documents(document):
    assert apply_patch(document, [{"op": "test", "path": "", "value": document}]) == document


@pytest.mark.parametrize(
    "document", [math.nan, (1,), {1: "a"}, {"a": object()}, [b"x"]]
)
def test_invalid_documents_are_rejected(document):
    with pytest.raises(JsonPatchError):
        apply_patch(document, [])


def test_patch_validation_happens_before_any_change():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
    assert doc == {"a": 1}
