import copy

import pytest

from repo_ready.d30a_json_patch_173 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


def sample():
    return {"name": "demo", "tags": ["a", "b"], "meta": {"count": 1, "flag": True}}


# --- parse_pointer ---------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "tokens"),
    [
        ("", ()),
        ("/", ("",)),
        ("/a", ("a",)),
        ("/a/b/0", ("a", "b", "0")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("//", ("", "")),
    ],
)
def test_parse_pointer_valid(path, tokens):
    assert parse_pointer(path) == tokens


@pytest.mark.parametrize("path", ["a", "a/b", "/~", "/~2", "/a~", "/ok/~x", " /a"])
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


def test_parse_patch_returns_operations_in_order():
    ops = parse_patch(
        [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b"},
        ]
    )
    assert ops == (
        PatchOperation("test", "/a", ("a",), 1),
        PatchOperation("remove", "/b", ("b",)),
    )


@pytest.mark.parametrize("patch", [None, {}, "[]", b"[]", 3, {"op": "add"}])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(JsonPatchError, match="list of operations"):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("add", "must be an object"),
        ({"path": "/a"}, "missing 'op'"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": None, "path": "/a"}, "unsupported op"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "add", "path": "a", "value": 1}, "start with '/'"),
        ({"op": "add", "path": None, "value": 1}, "must be a string"),
        ({"op": "add", "path": "/a"}, "missing 'value'"),
        ({"op": "replace", "path": "/a"}, "missing 'value'"),
        ({"op": "test", "path": "/a"}, "missing 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected members: value"),
        ({"op": "add", "path": "/a", "value": 1, "extra": 2}, "unexpected members: extra"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": float("inf")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "non-JSON"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string key"),
        ({"op": "add", "path": "/a", "value": [{"x": {1, 2}}]}, "non-JSON"),
    ],
)
def test_parse_patch_rejects_malformed_operations(operation, message):
    with pytest.raises(JsonPatchError, match=message):
        parse_patch([operation])


def test_parse_patch_reports_operation_index():
    with pytest.raises(JsonPatchError, match="operation 1"):
        parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


def test_parse_patch_copies_values():
    value = {"x": [1]}
    (operation,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
    value["x"].append(2)
    assert operation.value == {"x": [1]}


# --- add -------------------------------------------------------------------


def test_add_object_member_goes_last():
    result = apply_patch(sample(), [{"op": "add", "path": "/new", "value": 5}])
    assert list(result) == ["name", "tags", "meta", "new"]
    assert result["new"] == 5


def test_add_replaces_existing_member_in_place():
    result = apply_patch(sample(), [{"op": "add", "path": "/name", "value": "x"}])
    assert list(result) == ["name", "tags", "meta"]
    assert result["name"] == "x"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/tags/0", ["z", "a", "b"]),
        ("/tags/1", ["a", "z", "b"]),
        ("/tags/2", ["a", "b", "z"]),
        ("/tags/-", ["a", "b", "z"]),
    ],
)
def test_add_array_positions(path, expected):
    result = apply_patch(sample(), [{"op": "add", "path": path, "value": "z"}])
    assert result["tags"] == expected


def test_add_to_empty_array_and_object():
    result = apply_patch(
        {"items": [], "map": {}},
        [
            {"op": "add", "path": "/items/0", "value": None},
            {"op": "add", "path": "/map/", "value": []},
        ],
    )
    assert result == {"items": [None], "map": {"": []}}


def test_add_escaped_key():
    result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
    assert result == {"a/b~c": 1}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1, 2]}]) == [1, 2]


def test_added_value_is_not_shared_with_patch():
    value = {"x": []}
    patch = [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/a/x/-", "value": 1}]
    result = apply_patch({}, patch)
    assert result == {"a": {"x": [1]}}
    assert value == {"x": []}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/tags/3", "out of range"),
        ("/tags/01", "invalid array index"),
        ("/tags/-1", "invalid array index"),
        ("/tags/+1", "invalid array index"),
        ("/tags/ 1", "invalid array index"),
        ("/tags/1.0", "invalid array index"),
        ("/tags/", "invalid array index"),
        ("/missing/x", "does not exist"),
        ("/name/x", "inside a str"),
        ("/meta/count/x", "inside a int"),
        ("/tags/9/x", "out of range"),
    ],
)
def test_add_rejects_bad_targets(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(sample(), [{"op": "add", "path": path, "value": 1}])


# --- remove ----------------------------------------------------------------


def test_remove_member_and_elements():
    result = apply_patch(
        sample(),
        [
            {"op": "remove", "path": "/meta/flag"},
            {"op": "remove", "path": "/tags/0"},
        ],
    )
    assert result == {"name": "demo", "tags": ["b"], "meta": {"count": 1}}


def test_remove_last_element():
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]) == [1, 2]


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("", "whole document"),
        ("/missing", "does not exist"),
        ("/tags/2", "out of range"),
        ("/tags/-", "invalid array index"),
        ("/tags/00", "invalid array index"),
    ],
)
def test_remove_rejects_bad_targets(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(sample(), [{"op": "remove", "path": path}])


# --- replace ---------------------------------------------------------------


def test_replace_member_element_and_root():
    result = apply_patch(
        sample(),
        [
            {"op": "replace", "path": "/meta/count", "value": 2},
            {"op": "replace", "path": "/tags/1", "value": "B"},
        ],
    )
    assert result == {"name": "demo", "tags": ["a", "B"], "meta": {"count": 2, "flag": True}}
    assert apply_patch(sample(), [{"op": "replace", "path": "", "value": None}]) is None


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/missing", "does not exist"),
        ("/tags/2", "out of range"),
        ("/tags/-", "invalid array index"),
    ],
)
def test_replace_rejects_bad_targets(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(sample(), [{"op": "replace", "path": path, "value": 1}])


# --- test ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("", {"name": "demo", "tags": ["a", "b"], "meta": {"flag": True, "count": 1}}),
        ("/name", "demo"),
        ("/tags", ["a", "b"]),
        ("/tags/1", "b"),
        ("/meta/count", 1.0),
        ("/meta/flag", True),
    ],
)
def test_test_passes_on_equal_values(path, value):
    assert apply_patch(sample(), [{"op": "test", "path": path, "value": value}]) == sample()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("/name", "Demo"),
        ("/tags", ["b", "a"]),
        ("/tags", ["a"]),
        ("/meta/count", True),
        ("/meta/flag", 1),
        ("/meta", {"count": 1}),
        ("/meta", {"count": 1, "flag": True, "x": None}),
        ("/name", None),
    ],
)
def test_test_fails_on_different_values(path, value):
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch(sample(), [{"op": "test", "path": path, "value": value}])


def test_test_missing_target_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch(sample(), [{"op": "test", "path": "/nope", "value": None}])


# --- atomicity and general behaviour --------------------------------------


def test_empty_patch_returns_equal_copy():
    document = sample()
    result = apply_patch(document, [])
    assert result == document
    assert result is not document


def test_input_document_is_never_modified():
    document = sample()
    original = copy.deepcopy(document)
    apply_patch(document, [{"op": "add", "path": "/tags/-", "value": "c"}, {"op": "remove", "path": "/meta/count"}])
    assert document == original


def test_failure_rolls_back_all_operations():
    document = sample()
    original = copy.deepcopy(document)
    patch = [
        {"op": "add", "path": "/tags/-", "value": "c"},
        {"op": "remove", "path": "/meta/count"},
        {"op": "test", "path": "/name", "value": "other"},
    ]
    with pytest.raises(JsonPatchError, match=r"operation 2 \(test '/name'\)"):
        apply_patch(document, patch)
    assert document == original


def test_malformed_later_operation_applies_nothing():
    document = sample()
    patch = [{"op": "remove", "path": "/name"}, {"op": "add", "path": "/x"}]
    with pytest.raises(JsonPatchError, match="operation 1"):
        apply_patch(document, patch)
    assert document == sample()


def test_operations_apply_sequentially():
    patch = [
        {"op": "add", "path": "/list", "value": []},
        {"op": "add", "path": "/list/-", "value": 1},
        {"op": "add", "path": "/list/0", "value": 0},
        {"op": "test", "path": "/list", "value": [0, 1]},
        {"op": "replace", "path": "/list/1", "value": 2},
        {"op": "remove", "path": "/list/0"},
    ]
    assert apply_patch({}, patch) == {"list": [2]}


def test_result_is_deterministic():
    patch = [{"op": "add", "path": f"/k{i}", "value": i} for i in (3, 1, 2)]
    first = apply_patch({}, patch)
    assert list(first) == ["k3", "k1", "k2"]
    assert apply_patch({}, patch) == first


@pytest.mark.parametrize(
    "document",
    [float("nan"), {"a": float("-inf")}, {"a": (1,)}, {1: "x"}, [object()], {"a": {"b": {1, 2}}}],
)
def test_rejects_non_json_document(document):
    with pytest.raises(JsonPatchError):
        apply_patch(document, [])


@pytest.mark.parametrize("document", [None, True, 0, 1.5, "text", [], {}])
def test_accepts_scalar_and_empty_documents(document):
    assert apply_patch(document, [{"op": "test", "path": "", "value": document}]) == document


def test_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
