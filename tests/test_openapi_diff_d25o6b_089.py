import copy
import json
import unittest

from repo_ready.openapi_diff_d25o6b_089 import HTTP_METHODS, compare_openapi


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _post(schema, required=None, status="201", response_schema=None):
    op = {"requestBody": _body(schema, required)}
    op["responses"] = {status: {"description": "ok"}}
    if response_schema is not None:
        op["responses"][status]["content"] = {"application/json": {"schema": response_schema}}
    return _doc({"/items": {"post": op}})


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def _one(base, cand):
    report = compare_openapi(base, cand)
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


BASE = _doc(
    {
        "/users": {
            "get": {"parameters": [{"name": "limit", "in": "query"}], "responses": {"200": {"description": "ok"}}},
            "post": {"responses": {"201": {"description": "ok"}}},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


class TestPathsAndMethods(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_is_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users/{id}"]
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking, change.path), ("path_removed", True, "/users/{id}"))

    def test_removed_method_is_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["post"]
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking, change.method), ("method_removed", True, "post"))

    def test_added_path_is_not_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking, change.path), ("path_added", False, "/health"))

    def test_added_method_is_not_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["delete"] = {"responses": {"204": {"description": "ok"}}}
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking, change.method), ("method_added", False, "delete"))

    def test_added_status_code_is_not_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["responses"]["404"] = {"description": "missing"}
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking, change.status), ("response_added", False, "404"))

    def test_removed_status_code_is_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["get"]["responses"]["200"]
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking, change.status), ("response_removed", True, "200"))

    def test_integer_status_keys_match_string_keys(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["responses"] = {200: {"description": "ok"}}
        self.assertEqual(compare_openapi(BASE, cand).changes, ())


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "org", "in": "query", "required": True})
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking, change.name), ("required_parameter_added", True, "org"))

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "org", "in": "query"})
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking), ("optional_parameter_added", False))

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking), ("parameter_became_required", True))

    def test_parameter_becoming_optional_is_not_breaking(self) -> None:
        base = _doc({"/q": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        cand = _doc({"/q": {"get": {"parameters": [{"name": "q", "in": "query", "required": False}]}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("parameter_became_optional", False))

    def test_removed_parameter_is_not_breaking(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"] = []
        change = _one(BASE, cand)
        self.assertEqual((change.kind, change.breaking), ("parameter_removed", False))

    def test_parameter_enum_added_is_breaking(self) -> None:
        base = _doc({"/q": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/q"]["get"]["parameters"][0]["schema"]["enum"] = ["asc", "desc"]
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_parameter_ref_is_resolved(self) -> None:
        base = _doc(
            {"/q": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
            components={"parameters": {"Limit": {"name": "limit", "in": "query"}}},
        )
        cand = copy.deepcopy(base)
        cand["components"]["parameters"]["Limit"]["required"] = True
        change = _one(base, cand)
        self.assertEqual((change.kind, change.name), ("parameter_became_required", "limit"))


class TestRequestBodies(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                      "required": ["email"]})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("required_field_added", True, "email"))

    def test_existing_optional_field_becoming_required_is_breaking(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _post(schema)
        cand = _post({**schema, "required": ["name"]})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("field_became_required", True))

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("optional_field_added", False, "nick"))

    def test_request_field_becoming_optional_is_not_breaking(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        base = _post(schema)
        cand = _post({**schema, "required": []})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("field_became_optional", False))

    def test_removed_request_field_is_not_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"name": {"type": "string"}, "old": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("field_removed", False, "old"))

    def test_request_body_required_added_is_breaking(self) -> None:
        base = _doc({"/x": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/x": {"post": {"requestBody": _body({"type": "object"}, True),
                                     "responses": {"200": {"description": "ok"}}}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("request_body_required_added", True))

    def test_request_body_added_optional_is_not_breaking(self) -> None:
        base = _doc({"/x": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/x": {"post": {"requestBody": _body({"type": "object"}, False),
                                     "responses": {"200": {"description": "ok"}}}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("request_body_added", False))

    def test_request_media_type_removed_is_breaking(self) -> None:
        base = _post({"type": "object"})
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["requestBody"]["content"] = {"text/plain": {"schema": {"type": "string"}}}
        kinds = _kinds(compare_openapi(base, cand))
        self.assertIn(("media_type_removed", True), kinds)
        self.assertIn(("media_type_added", False), kinds)


class TestResponses(unittest.TestCase):
    def test_removed_response_property_is_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        cand = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("response_property_removed", True, "name"))

    def test_added_response_property_is_not_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}}})
        cand = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}, "created": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("response_property_added", False))

    def test_response_enum_narrowed_is_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "string", "enum": ["a", "b", "c"]})
        cand = _post({"type": "object"}, response_schema={"type": "string", "enum": ["a", "b"]})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_narrowed", True, ""))

    def test_response_enum_added_where_none_is_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "string"})
        cand = _post({"type": "object"}, response_schema={"type": "string", "enum": ["a"]})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_response_enum_value_added_is_not_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "string", "enum": ["a"]})
        cand = _post({"type": "object"}, response_schema={"type": "string", "enum": ["a", "b"]})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_value_added", False, ""))

    def test_response_property_becoming_optional_is_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})
        cand = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("response_property_became_optional", True))

    def test_response_property_becoming_required_is_not_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}}})
        cand = _post({"type": "object"}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("response_property_became_required", False))

    def test_response_media_type_removed_is_breaking(self) -> None:
        base = _post({"type": "object"}, response_schema={"type": "object"})
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["responses"]["201"]["content"] = {
            "text/plain": {"schema": {"type": "string"}}}
        kinds = _kinds(compare_openapi(base, cand))
        self.assertIn(("media_type_removed", True), kinds)


class TestSchemas(unittest.TestCase):
    def test_type_change_is_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = _post({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("type_changed", True, "age"))

    def test_request_enum_value_added_is_not_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_value_added", False, "color"))

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_narrowed", True, "color"))

    def test_request_enum_added_where_none_is_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"color": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_enum_constraint_removed_is_not_breaking(self) -> None:
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_nested_object_diffs_report_dotted_field(self) -> None:
        base = _post({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}})
        cand = _post({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "integer"}, "city": {"type": "string"}},
            "required": ["city"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.kind, c.breaking, c.field) for c in report.changes],
            [
                ("required_field_added", True, "address.city"),
                ("type_changed", True, "address.zip"),
            ],
        )

    def test_array_items_are_compared(self) -> None:
        base = _post({"type": "object", "properties": {"tags": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}}}}}})
        cand = _post({"type": "object", "properties": {"tags": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking, change.field), ("field_became_required", True, "tags[].id"))

    def test_recursive_ref_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _post({"$ref": "#/components/schemas/Node"})
        base["components"] = {"schemas": {"Node": node}}
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("optional_field_added", False)])

    def test_unresolved_ref_raises(self) -> None:
        base = _post({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


class TestReportAndDeterminism(unittest.TestCase):
    def test_breaking_gate_is_true_when_any_change_breaks(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/health"] = {"get": {}}
        del cand["paths"]["/users/{id}"]
        report = compare_openapi(BASE, cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(len(report.breaking_changes), 1)

    def test_gate_is_false_for_additive_changes_only(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/health"] = {"get": {}}
        report = compare_openapi(BASE, cand)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(len(report.changes), 1)

    def test_changes_are_sorted_by_path_method_status(self) -> None:
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users/{id}"]
        del cand["paths"]["/users"]["post"]
        cand["paths"]["/aaa"] = {"get": {}}
        report = compare_openapi(BASE, cand)
        keys = [(c.path, c.method or "") for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([c.kind for c in report.changes],
                         ["path_added", "method_removed", "path_removed"])

    def test_same_inputs_give_same_report(self) -> None:
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "a", "in": "query", "required": True})
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "b", "in": "query", "required": True})
        first = compare_openapi(BASE, cand)
        second = compare_openapi(json.dumps(BASE), json.dumps(cand))
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_report_serialises(self) -> None:
        report = compare_openapi(BASE, {"openapi": "3.0.3", "paths": {}})
        data = report.to_dict()
        self.assertEqual(set(data), {"has_breaking_changes", "changes"})
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(set(data["changes"][0]), {
            "kind", "breaking", "path", "method", "status", "location", "name", "field", "message"})

    def test_invalid_document_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)
        with self.assertRaises(ValueError):
            compare_openapi("{not json", BASE)

    def test_trace_method_is_compared(self) -> None:
        self.assertIn("trace", HTTP_METHODS)
        base = _doc({"/x": {"trace": {"responses": {"200": {"description": "ok"}}}}})
        change = _one(base, _doc({"/x": {}}))
        self.assertEqual((change.kind, change.method), ("method_removed", "trace"))


if __name__ == "__main__":
    unittest.main()
