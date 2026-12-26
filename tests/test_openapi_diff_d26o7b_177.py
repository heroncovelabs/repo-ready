import copy
import random
import unittest
from typing import Any

from repo_ready.openapi_diff_d26o7b_177 import (
    BREAKING,
    KIND_SEVERITY,
    NON_BREAKING,
    compare_openapi,
)


def _doc(paths: dict[str, Any] | None = None, schemas: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": paths or {},
        "components": {"schemas": schemas or {}},
    }


def _op(
    *,
    params: list[dict[str, Any]] | None = None,
    body: dict[str, Any] | None = None,
    responses: dict[str, Any] | None = None,
) -> dict[str, Any]:
    op: dict[str, Any] = {"responses": responses or {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    if body is not None:
        op["requestBody"] = body
    return op


def _json_body(schema: dict[str, Any], required: bool | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _json_response(schema: dict[str, Any]) -> dict[str, Any]:
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report: Any, kind: str) -> list[Any]:
    return [change for change in report.changes if change.kind == kind]


def _single(report: Any, kind: str) -> Any:
    found = _kinds(report, kind)
    if len(found) != 1:
        raise AssertionError(f"expected one {kind!r}, got {len(found)}: {report.changes}")
    return found[0]


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}})
        report = compare_openapi(base, cand)
        change = _single(report, "path_removed")
        self.assertEqual(change.path, "/b")
        self.assertEqual(change.severity, BREAKING)
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        report = compare_openapi(base, cand)
        change = _single(report, "path_added")
        self.assertEqual(change.path, "/b")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(), "delete": _op()}})
        cand = _doc({"/a": {"get": _op()}})
        report = compare_openapi(base, cand)
        change = _single(report, "operation_removed")
        self.assertEqual((change.path, change.method), ("/a", "delete"))
        self.assertTrue(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op(), "post": _op()}})
        report = compare_openapi(base, cand)
        change = _single(report, "operation_added")
        self.assertEqual((change.path, change.method), ("/a", "post"))
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_status_code_is_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}, "404": {"description": "no"}})}})
        cand = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}})}})
        report = compare_openapi(base, cand)
        change = _single(report, "response_status_removed")
        self.assertEqual(change.location, "response:404")
        self.assertTrue(report.has_breaking_changes)

    def test_added_status_code_is_non_breaking(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}})}})
        cand = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}, "409": {"description": "conflict"}})}})
        report = compare_openapi(base, cand)
        change = _single(report, "response_status_added")
        self.assertEqual(change.location, "response:409")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_non_method_keys_are_ignored(self) -> None:
        base = _doc({"/a": {"get": _op(), "summary": "x"}})
        cand = _doc({"/a": {"get": _op(), "summary": "y", "description": "z"}})
        self.assertEqual(compare_openapi(base, cand).changes, ())


class TestParameters(unittest.TestCase):
    def _base(self, param: dict[str, Any]) -> dict[str, Any]:
        return _doc({"/items": {"get": _op(params=[param])}})

    def test_new_required_parameter_is_breaking(self) -> None:
        base = _doc({"/items": {"get": _op(params=[])}})
        cand = _doc({"/items": {"get": _op(params=[{"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}])}})
        report = compare_openapi(base, cand)
        change = _single(report, "required_parameter_added")
        self.assertEqual(change.location, "query:tenant")
        self.assertEqual(change.severity, BREAKING)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = _doc({"/items": {"get": _op(params=[])}})
        cand = _doc({"/items": {"get": _op(params=[{"name": "limit", "in": "query", "schema": {"type": "integer"}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "parameter_added").location, "query:limit")
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        base = self._base({"name": "q", "in": "query", "schema": {"type": "string"}})
        cand = self._base({"name": "q", "in": "query", "required": True, "schema": {"type": "string"}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "parameter_became_required").location, "query:q")
        self.assertTrue(report.has_breaking_changes)

    def test_required_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = self._base({"name": "q", "in": "query", "required": True, "schema": {"type": "string"}})
        cand = self._base({"name": "q", "in": "query", "schema": {"type": "string"}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "parameter_became_optional").location, "query:q")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self) -> None:
        base = self._base({"name": "q", "in": "query", "schema": {"type": "string"}})
        cand = _doc({"/items": {"get": _op(params=[])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "parameter_removed").location, "query:q")
        self.assertFalse(report.has_breaking_changes)

    def test_path_parameter_is_always_required(self) -> None:
        base = _doc({"/items/{id}": {"get": _op(params=[])}})
        cand = _doc({"/items/{id}": {"get": _op(params=[{"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "required_parameter_added").location, "path:id")
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_parameter_is_inherited_and_overridable(self) -> None:
        base_item = {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}], "get": _op()}
        cand_item = {
            "parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}],
            "get": _op(params=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}]),
        }
        report = compare_openapi(_doc({"/a": base_item}), _doc({"/a": cand_item}))
        self.assertEqual(_single(report, "parameter_became_required").location, "query:q")

    def test_parameter_type_change_is_breaking(self) -> None:
        base = self._base({"name": "limit", "in": "query", "schema": {"type": "integer"}})
        cand = self._base({"name": "limit", "in": "query", "schema": {"type": "string"}})
        report = compare_openapi(base, cand)
        change = _single(report, "type_changed")
        self.assertEqual(change.location, "query:limit")
        self.assertTrue(report.has_breaking_changes)

    def test_enum_added_to_parameter_that_had_none_is_breaking(self) -> None:
        base = self._base({"name": "sort", "in": "query", "schema": {"type": "string"}})
        cand = self._base({"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}})
        report = compare_openapi(base, cand)
        change = _single(report, "enum_narrowed")
        self.assertEqual(change.location, "query:sort")
        self.assertEqual(change.severity, BREAKING)

    def test_parameter_enum_value_removed_is_breaking(self) -> None:
        base = self._base({"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}})
        cand = self._base({"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "enum_narrowed").location, "query:sort")
        self.assertTrue(report.has_breaking_changes)


class TestRequestBody(unittest.TestCase):
    def _doc_with(self, body: dict[str, Any] | None) -> dict[str, Any]:
        op = _op(body=body) if body is not None else _op()
        return _doc({"/items": {"post": op}})

    def test_request_body_added_as_required_is_breaking(self) -> None:
        base = self._doc_with(None)
        cand = self._doc_with(_json_body({"type": "object"}, required=True))
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_body_required_added").location, "requestBody")
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_added_as_optional_is_non_breaking(self) -> None:
        base = self._doc_with(None)
        cand = self._doc_with(_json_body({"type": "object"}))
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_body_added").location, "requestBody")
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self) -> None:
        base = self._doc_with(_json_body({"type": "object"}))
        cand = self._doc_with(_json_body({"type": "object"}, required=True))
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_body_became_required").location, "requestBody")
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_becoming_optional_is_non_breaking(self) -> None:
        base = self._doc_with(_json_body({"type": "object"}, required=True))
        cand = self._doc_with(_json_body({"type": "object"}, required=False))
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_body_became_optional").location, "requestBody")
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_removed_is_non_breaking(self) -> None:
        base = self._doc_with(_json_body({"type": "object"}))
        cand = self._doc_with(None)
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_body_removed").location, "requestBody")
        self.assertFalse(report.has_breaking_changes)


class TestRequestSchemaFields(unittest.TestCase):
    def _doc_with(self, schema: dict[str, Any]) -> dict[str, Any]:
        return _doc({"/users": {"post": _op(body=_json_body(schema, required=True))}})

    def test_newly_required_request_field_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        report = compare_openapi(base, cand)
        change = _single(report, "request_field_became_required")
        self.assertEqual(change.field, "name")
        self.assertEqual(change.severity, BREAKING)

    def test_new_required_request_field_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {}})
        cand = self._doc_with({"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_field_required_added").field, "email")
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}}})
        report = compare_openapi(base, cand)
        change = _single(report, "request_field_added")
        self.assertEqual(change.field, "nickname")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_becoming_optional_is_non_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_field_became_optional").field, "name")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}, "old": {"type": "string"}}})
        cand = self._doc_with({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_field_removed").field, "old")
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_type_change_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = self._doc_with({"type": "object", "properties": {"age": {"type": "string"}}})
        report = compare_openapi(base, cand)
        change = _single(report, "type_changed")
        self.assertEqual(change.field, "age")
        self.assertTrue(report.has_breaking_changes)

    def test_request_enum_gained_value_is_non_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        cand = self._doc_with({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user", "guest"]}}})
        report = compare_openapi(base, cand)
        change = _single(report, "enum_widened")
        self.assertEqual(change.field, "role")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_non_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        cand = self._doc_with({"type": "object", "properties": {"role": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "enum_widened").field, "role")
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        cand = self._doc_with({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "enum_narrowed").field, "role")
        self.assertTrue(report.has_breaking_changes)

    def test_enum_added_to_request_field_that_had_none_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"role": {"type": "string"}}})
        cand = self._doc_with({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "enum_narrowed").field, "role")
        self.assertTrue(report.has_breaking_changes)


class TestResponses(unittest.TestCase):
    def _doc_with(self, schema: dict[str, Any]) -> dict[str, Any]:
        return _doc({"/users/{id}": {"get": _op(params=[{"name": "id", "in": "path", "schema": {"type": "string"}}], responses={"200": _json_response(schema)})}})

    def test_removed_response_property_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}})
        cand = self._doc_with({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, cand)
        change = _single(report, "response_property_removed")
        self.assertEqual((change.location, change.field), ("response:200", "email"))
        self.assertEqual(change.severity, BREAKING)

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self._doc_with({"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "response_property_added").field, "email")
        self.assertFalse(report.has_breaking_changes)

    def test_response_enum_narrowed_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"state": {"type": "string", "enum": ["a", "b"]}}})
        cand = self._doc_with({"type": "object", "properties": {"state": {"type": "string", "enum": ["a"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "enum_narrowed").field, "state")
        self.assertTrue(report.has_breaking_changes)

    def test_response_enum_widened_is_non_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"state": {"type": "string", "enum": ["a"]}}})
        cand = self._doc_with({"type": "object", "properties": {"state": {"type": "string", "enum": ["a", "b"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "enum_widened").field, "state")
        self.assertFalse(report.has_breaking_changes)

    def test_response_type_change_is_breaking(self) -> None:
        base = self._doc_with({"type": "object", "properties": {"count": {"type": "integer"}}})
        cand = self._doc_with({"type": "object", "properties": {"count": {"type": "number"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "type_changed").field, "count")
        self.assertTrue(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_required_field_added_is_breaking(self) -> None:
        base = _doc({"/a": {"post": _op(body=_json_body({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}},
        }))}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["address"]["properties"]["city"] = {"type": "string"}
        cand["paths"]["/a"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["address"]["required"] = ["city"]
        report = compare_openapi(base, cand)
        change = _single(report, "request_field_required_added")
        self.assertEqual(change.field, "address.city")
        self.assertTrue(report.has_breaking_changes)

    def test_array_item_field_changes_are_reported_with_items_path(self) -> None:
        base = _doc({"/a": {"get": _op(responses={"200": _json_response({
            "type": "array",
            "items": {"type": "object", "properties": {"id": {"type": "string"}, "tag": {"type": "string"}}},
        })})}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]["properties"]["tag"]
        report = compare_openapi(base, cand)
        change = _single(report, "response_property_removed")
        self.assertEqual(change.field, "[].tag")
        self.assertTrue(report.has_breaking_changes)

    def test_refs_are_resolved_in_each_document(self) -> None:
        base = _doc(
            {"/a": {"post": _op(body=_json_body({"$ref": "#/components/schemas/User"}, required=True))}},
            {"User": {"type": "object", "properties": {"name": {"type": "string"}}}},
        )
        cand = _doc(
            {"/a": {"post": _op(body=_json_body({"$ref": "#/components/schemas/User"}, required=True))}},
            {"User": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["age"]}},
        )
        report = compare_openapi(base, cand)
        self.assertEqual(_single(report, "request_field_required_added").field, "age")
        self.assertEqual(len(report.changes), 1)

    def test_recursive_refs_terminate(self) -> None:
        node = {"type": "object", "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}
        base = _doc({"/a": {"post": _op(body=_json_body({"$ref": "#/components/schemas/Node"}, required=True))}}, {"Node": node})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["children"]["items"]["properties"] = {}
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes, ())

    def test_nested_recursive_ref_change_is_reported_once(self) -> None:
        node = {"type": "object", "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}
        base = _doc({"/a": {"post": _op(body=_json_body({"$ref": "#/components/schemas/Node"}, required=True))}}, {"Node": node})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"]["type"] = "integer"
        report = compare_openapi(base, cand)
        change = _single(report, "type_changed")
        self.assertEqual(change.field, "name")
        self.assertTrue(report.has_breaking_changes)


class TestGateAndDeterminism(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        doc = _doc({"/a": {"get": _op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        report = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.to_dict(), {"has_breaking_changes": False, "changes": []})

    def test_empty_documents_compare_clean(self) -> None:
        self.assertFalse(compare_openapi({}, {}).has_breaking_changes)

    def test_gate_reflects_breaking_only_changes(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}}, {})
        self.assertFalse(compare_openapi(base, cand).has_breaking_changes)
        self.assertTrue(compare_openapi(cand, base).has_breaking_changes)

    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        base = _doc({
            "/z": {"get": _op(), "delete": _op()},
            "/a": {"get": _op(), "put": _op()},
            "/m": {"post": _op(params=[])},
        })
        cand = _doc({
            "/z": {"get": _op()},
            "/m": {"post": _op(params=[{"name": "x", "in": "query", "required": True, "schema": {"type": "string"}}])},
            "/b": {"get": _op()},
        })
        report = compare_openapi(base, cand)
        keys = [(c.path, c.method or "", c.kind) for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [c.kind for c in report.changes],
            ["path_removed", "path_added", "required_parameter_added", "operation_removed"],
        )

        shuffled = copy.deepcopy(base)
        items = list(shuffled["paths"].items())
        random.Random(7).shuffle(items)
        shuffled["paths"] = dict(items)
        self.assertEqual(compare_openapi(shuffled, cand).to_dict(), report.to_dict())

    def test_every_kind_has_a_severity(self) -> None:
        self.assertEqual(set(KIND_SEVERITY.values()), {BREAKING, NON_BREAKING})

    def test_to_dict_lists_changes_with_severity(self) -> None:
        base = _doc({"/a": {"get": _op()}})
        report = compare_openapi(base, _doc({}))
        self.assertEqual(
            report.to_dict()["changes"],
            [{
                "kind": "path_removed",
                "severity": BREAKING,
                "path": "/a",
                "method": None,
                "location": None,
                "field": None,
                "detail": "",
            }],
        )

    def test_non_mapping_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
