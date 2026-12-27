import copy
import json
import unittest

from repo_ready.openapi_diff_d27o10c_176 import (
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi,
)


def _spec(paths, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        doc["components"] = components
    return doc


def _post(schema=None, required=None, responses=None, media="application/json", params=None):
    """Operation with an optional JSON request body and a 200 response."""
    op = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if schema is not None or required is not None:
        body = {"content": {media: {"schema": schema if schema is not None else {}}}}
        if required is not None:
            body["required"] = required
        op["requestBody"] = body
    if params is not None:
        op["parameters"] = params
    return op


def _doc_with_op(op, method="post", path="/items"):
    return _spec({path: {method: op}})


def _response_doc(schema, media="application/json"):
    return _spec(
        {
            "/items": {
                "get": {
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {media: {"schema": schema}},
                        }
                    }
                }
            }
        }
    )


def _kind(report, kind):
    return [change for change in report.changes if change.kind == kind]


def _only(report, kind):
    """Exactly one change of ``kind`` and return it."""
    found = _kind(report, kind)
    assert len(found) == 1, f"expected one {kind}, got {[c.kind for c in report.changes]}"
    return found[0]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        base = _spec({"/items": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_documents(self) -> None:
        report = compare_openapi({}, {"paths": {}})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestPathsAndOperations(unittest.TestCase):
    def test_path_removed_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        candidate = _spec({"/a": {"get": {}}})
        report = compare_openapi(base, candidate)
        change = _only(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method, change.location), ("/b", None, None))
        self.assertTrue(report.has_breaking_changes)

    def test_path_added_is_non_breaking(self) -> None:
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "path_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_operation_removed_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {}, "delete": {}}})
        candidate = _spec({"/a": {"get": {}}})
        report = compare_openapi(base, candidate)
        change = _only(report, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/a", "delete"))

    def test_operation_added_is_non_breaking(self) -> None:
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"get": {}, "put": {}}})
        report = compare_openapi(base, candidate)
        change = _only(report, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "put")
        self.assertFalse(report.has_breaking_changes)

    def test_response_status_removed_is_breaking(self) -> None:
        base = _doc_with_op({"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}})
        candidate = _doc_with_op({"responses": {"200": {"description": "ok"}}})
        report = compare_openapi(base, candidate)
        change = _only(report, "response_status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response:404")

    def test_response_status_added_is_non_breaking(self) -> None:
        base = _doc_with_op({"responses": {"200": {"description": "ok"}}})
        candidate = _doc_with_op({"responses": {"200": {"description": "ok"}, "409": {"description": "c"}}})
        report = compare_openapi(base, candidate)
        change = _only(report, "response_status_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.location, "response:409")


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        base = _doc_with_op(_post(params=[]))
        candidate = _doc_with_op(_post(params=[{"name": "key", "in": "header", "required": True}]))
        report = compare_openapi(base, candidate)
        change = _only(report, "parameter_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter:header:key")

    def test_existing_optional_parameter_became_required_is_breaking(self) -> None:
        base = _doc_with_op(_post(params=[{"name": "q", "in": "query"}]))
        candidate = _doc_with_op(_post(params=[{"name": "q", "in": "query", "required": True}]))
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "parameter_required").breaking)
        self.assertFalse(_kind(report, "parameter_required_added"))

    def test_required_parameter_became_optional_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(params=[{"name": "q", "in": "query", "required": True}]))
        candidate = _doc_with_op(_post(params=[{"name": "q", "in": "query"}]))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "parameter_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(params=[]))
        candidate = _doc_with_op(_post(params=[{"name": "verbose", "in": "query"}]))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "parameter_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(params=[{"name": "verbose", "in": "query"}]))
        candidate = _doc_with_op(_post(params=[]))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "parameter_removed").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        base = _spec({"/items/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        candidate = _spec(
            {"/items/{id}": {"parameters": [{"name": "id", "in": "path"}, {"name": "v", "in": "query", "required": True}], "get": {}}}
        )
        report = compare_openapi(base, candidate)
        self.assertEqual(_only(report, "parameter_required_added").location, "parameter:query:v")

    def test_parameter_enum_added_is_breaking(self) -> None:
        base = _doc_with_op(_post(params=[{"name": "sort", "in": "query", "schema": {"type": "string"}}]))
        candidate = _doc_with_op(
            _post(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])
        )
        report = compare_openapi(base, candidate)
        change = _only(report, "enum_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter:query:sort")

    def test_parameter_type_changed_is_breaking(self) -> None:
        base = _doc_with_op(_post(params=[{"name": "n", "in": "query", "schema": {"type": "integer"}}]))
        candidate = _doc_with_op(_post(params=[{"name": "n", "in": "query", "schema": {"type": "string"}}]))
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "type_changed").breaking)


class TestRequestBody(unittest.TestCase):
    def test_request_body_added_as_required_is_breaking(self) -> None:
        base = _doc_with_op(_post())
        candidate = _doc_with_op(_post(schema={"type": "object"}, required=True))
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "request_body_added").breaking)

    def test_request_body_added_as_optional_is_non_breaking(self) -> None:
        base = _doc_with_op(_post())
        candidate = _doc_with_op(_post(schema={"type": "object"}, required=False))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "request_body_added").breaking)

    def test_request_body_became_required_is_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object"}, required=False))
        candidate = _doc_with_op(_post(schema={"type": "object"}, required=True))
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "request_body_became_required").breaking)
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_became_optional_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object"}, required=True))
        candidate = _doc_with_op(_post(schema={"type": "object"}, required=False))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "request_body_became_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_removed_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object"}))
        candidate = _doc_with_op(_post())
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "request_body_removed").breaking)

    def test_request_media_type_removed_is_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object"}, media="application/json"))
        candidate = _doc_with_op(_post(schema={"type": "object"}, media="application/xml"))
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "request_media_type_removed").breaking)
        self.assertFalse(_only(report, "request_media_type_added").breaking)

    def test_request_media_type_added_is_non_breaking(self) -> None:
        base = _spec({"/items": {"post": {"requestBody": {"content": {"application/json": {"schema": {}}}}}}})
        candidate = _spec(
            {
                "/items": {
                    "post": {
                        "requestBody": {
                            "content": {"application/json": {"schema": {}}, "application/xml": {"schema": {}}}
                        }
                    }
                }
            }
        )
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "request_media_type_added").breaking)
        self.assertFalse(report.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"name": {"type": "string"}}}))
        candidate = _doc_with_op(
            _post(
                schema={
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                    "required": ["email"],
                }
            )
        )
        report = compare_openapi(base, candidate)
        change = _only(report, "request_field_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "content[application/json].properties.email")

    def test_existing_request_field_became_required_is_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"name": {"type": "string"}}}))
        candidate = _doc_with_op(
            _post(schema={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        )
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "request_field_required").breaking)

    def test_request_field_became_optional_is_non_breaking(self) -> None:
        base = _doc_with_op(
            _post(schema={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        )
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"name": {"type": "string"}}}))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "request_field_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"name": {"type": "string"}}}))
        candidate = _doc_with_op(
            _post(
                schema={
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
                }
            )
        )
        report = compare_openapi(base, candidate)
        change = _only(report, "request_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.target, "content[application/json].properties.nickname")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = _doc_with_op(
            _post(schema={"type": "object", "properties": {"name": {"type": "string"}, "old": {"type": "string"}}})
        )
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"name": {"type": "string"}}}))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "request_field_removed").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"enum": ["red", "blue"]}}}))
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"enum": ["red"]}}}))
        report = compare_openapi(base, candidate)
        change = _only(report, "enum_value_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "content[application/json].properties.color")

    def test_request_enum_value_added_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"enum": ["red"]}}}))
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"enum": ["red", "blue"]}}}))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "enum_value_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_non_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}}))
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"type": "string"}}}))
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "enum_removed").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_added_where_none_is_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"type": "string"}}}))
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}}))
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "enum_added").breaking)

    def test_request_field_type_changed_is_breaking(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"age": {"type": "integer"}}}))
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"age": {"type": "string"}}}))
        report = compare_openapi(base, candidate)
        change = _only(report, "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "content[application/json].properties.age")


class TestResponses(unittest.TestCase):
    def test_removed_response_property_is_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        candidate = _response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        change = _only(report, "response_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response:200")
        self.assertEqual(change.target, "content[application/json].properties.name")

    def test_added_response_property_is_non_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = _response_doc({"type": "object", "properties": {"id": {"type": "string"}, "tag": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "response_field_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_response_field_became_required_is_non_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = _response_doc(
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        )
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "response_field_required").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_response_field_became_optional_is_breaking(self) -> None:
        base = _response_doc(
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        )
        candidate = _response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "response_field_optional").breaking)

    def test_response_enum_value_removed_is_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"state": {"enum": ["on", "off"]}}})
        candidate = _response_doc({"type": "object", "properties": {"state": {"enum": ["on"]}}})
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "enum_value_removed").breaking)

    def test_response_enum_value_added_is_non_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"state": {"enum": ["on"]}}})
        candidate = _response_doc({"type": "object", "properties": {"state": {"enum": ["on", "off"]}}})
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "enum_value_added").breaking)

    def test_response_enum_removed_altogether_is_non_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"state": {"enum": ["on"]}}})
        candidate = _response_doc({"type": "object", "properties": {"state": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertFalse(_only(report, "enum_removed").breaking)

    def test_response_enum_added_where_none_is_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"state": {"type": "string"}}})
        candidate = _response_doc({"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}})
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "enum_added").breaking)

    def test_response_type_changed_is_breaking(self) -> None:
        base = _response_doc({"type": "object", "properties": {"count": {"type": "integer"}}})
        candidate = _response_doc({"type": "object", "properties": {"count": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "type_changed").breaking)

    def test_response_media_type_removed_is_breaking(self) -> None:
        base = _response_doc({"type": "object"}, media="application/json")
        candidate = _response_doc({"type": "object"}, media="application/xml")
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "response_media_type_removed").breaking)
        self.assertFalse(_only(report, "response_media_type_added").breaking)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_newly_required_is_breaking(self) -> None:
        base = _doc_with_op(
            _post(
                schema={
                    "type": "object",
                    "properties": {
                        "address": {"type": "object", "properties": {"zip": {"type": "string"}}}
                    },
                }
            )
        )
        candidate = _doc_with_op(
            _post(
                schema={
                    "type": "object",
                    "properties": {
                        "address": {
                            "type": "object",
                            "properties": {"zip": {"type": "string"}},
                            "required": ["zip"],
                        }
                    },
                }
            )
        )
        report = compare_openapi(base, candidate)
        change = _only(report, "request_field_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "content[application/json].properties.address.properties.zip")

    def test_array_items_are_compared(self) -> None:
        base = _response_doc({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "x": {"type": "string"}}}})
        candidate = _response_doc({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}})
        report = compare_openapi(base, candidate)
        change = _only(report, "response_field_removed")
        self.assertEqual(change.target, "content[application/json].items.properties.x")
        self.assertTrue(change.breaking)

    def test_refs_are_resolved_on_each_side(self) -> None:
        base = _spec(
            {"/items": {"post": {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Item"}}}}}}},
            schemas={"Item": {"type": "object", "properties": {"name": {"type": "string"}}}},
        )
        candidate = _spec(
            {"/items": {"post": {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Item"}}}}}}},
            schemas={"Item": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
        )
        report = compare_openapi(base, candidate)
        self.assertTrue(_only(report, "request_field_required").breaking)

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/n": {"post": {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}}}},
            schemas={"Node": node},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, candidate)
        self.assertEqual([c.kind for c in report.changes], ["request_field_added"])


class TestReportContract(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        base = _spec({"/b": {"get": {}, "post": {}}, "/a": {"get": {}}})
        candidate = _spec({"/b": {"get": {}}, "/c": {"get": {}}})
        forward = compare_openapi(base, candidate)
        reordered = compare_openapi(
            {"paths": dict(reversed(list(base["paths"].items())))},
            {"paths": dict(reversed(list(candidate["paths"].items())))},
        )
        self.assertEqual(forward.changes, reordered.changes)
        keys = [(c.path, c.method or "") for c in forward.changes]
        self.assertEqual(keys, sorted(keys))

    def test_repeated_runs_are_equal(self) -> None:
        base = _doc_with_op(_post(schema={"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}))
        candidate = _doc_with_op(_post(schema={"type": "object", "properties": {"c": {"type": "string"}}}))
        self.assertEqual(compare_openapi(base, candidate), compare_openapi(base, candidate))

    def test_gate_is_false_for_only_non_breaking_changes(self) -> None:
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, candidate)
        self.assertIsInstance(report.has_breaking_changes, bool)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())

    def test_gate_is_true_when_any_change_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        candidate = _spec({"/a": {"get": {}}, "/c": {"get": {}}})
        report = compare_openapi(base, candidate)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual([c.path for c in report.breaking_changes], ["/b"])

    def test_to_dict_is_json_serialisable(self) -> None:
        report = compare_openapi(_spec({"/a": {"get": {}}}), _spec({}))
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(json.loads(json.dumps(data))["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes[0], ChangeRecord)

    def test_accepts_json_text(self) -> None:
        base = json.dumps(_spec({"/a": {"get": {}}}))
        candidate = json.dumps(_spec({}))
        self.assertTrue(compare_openapi(base, candidate).has_breaking_changes)

    def test_invalid_json_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{not json", {})

    def test_non_object_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})

    def test_external_ref_is_rejected(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": {"content": {"application/json": {"schema": {"$ref": "other.yaml#/X"}}}}}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


if __name__ == "__main__":
    unittest.main()
