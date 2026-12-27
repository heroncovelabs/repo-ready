import copy
import unittest

from repo_ready.openapi_diff_d27n2_076 import ChangeRecord, DiffReport, compare_openapi


def _spec(paths, **components):
    spec = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        spec["components"] = components
    return spec


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _op(request_schema=None, response_schema=None, parameters=None, status="200", request_required=None):
    op = {"responses": {}}
    if parameters is not None:
        op["parameters"] = parameters
    if request_schema is not None:
        op["requestBody"] = _json_body(request_schema, request_required)
    op["responses"][status] = (
        {"description": "ok", **_json_body(response_schema)} if response_schema is not None
        else {"description": "ok"}
    )
    return op


def _one(base_op, cand_op, path="/items"):
    return compare_openapi(_spec({path: {"post": base_op}}), _spec({path: {"post": cand_op}}))


def _kinds(report: DiffReport):
    return [(c.kind, c.breaking) for c in report.changes]


class TestIdentityAndVerdict(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        spec = _spec({"/a": {"get": _op(response_schema={"type": "object"})}})
        report = compare_openapi(spec, copy.deepcopy(spec))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_verdict_is_true_when_any_change_is_breaking(self) -> None:
        report = compare_openapi(_spec({"/a": {"get": {}}}), _spec({}))
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(len(report.breaking_changes), 1)

    def test_verdict_is_false_for_only_additive_changes(self) -> None:
        report = compare_openapi(_spec({}), _spec({"/a": {"get": {}}}))
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(_kinds(report), [("path_added", False)])

    def test_changes_are_sorted_and_deterministic(self) -> None:
        base = _spec({"/b": {"get": {}}, "/a": {"put": {}, "get": {}}})
        cand = _spec({"/a": {"get": {}}})
        first = compare_openapi(base, cand)
        second = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [("/a", "put", "operation_removed"), ("/b", None, "path_removed")],
        )

    def test_to_dict_has_all_fields(self) -> None:
        report = compare_openapi(_spec({"/a": {"get": {}}}), _spec({}))
        self.assertIsInstance(report.changes[0], ChangeRecord)
        self.assertEqual(
            set(report.changes[0].to_dict()),
            {"kind", "breaking", "path", "method", "status", "location", "message"},
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})
        with self.assertRaises(TypeError):
            compare_openapi({}, None)


class TestPathsAndOperations(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        report = compare_openapi(_spec({"/a": {"get": {}}}), _spec({}))
        self.assertEqual(_kinds(report), [("path_removed", True)])

    def test_removed_operation_is_breaking(self) -> None:
        report = compare_openapi(_spec({"/a": {"get": {}, "delete": {}}}), _spec({"/a": {"get": {}}}))
        self.assertEqual(_kinds(report), [("operation_removed", True)])
        self.assertEqual(report.changes[0].method, "delete")

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        report = compare_openapi(_spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}, "post": {}}, "/b": {"get": {}}}))
        self.assertEqual(_kinds(report), [("operation_added", False), ("path_added", False)])


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        report = _one(_op(parameters=[]), _op(parameters=[{"name": "q", "in": "query", "required": True}]))
        self.assertEqual(_kinds(report), [("parameter_added", True)])
        self.assertEqual(report.changes[0].location, "query:q")

    def test_optional_parameter_that_became_required_is_breaking(self) -> None:
        report = _one(
            _op(parameters=[{"name": "q", "in": "query"}]),
            _op(parameters=[{"name": "q", "in": "query", "required": True}]),
        )
        self.assertEqual(_kinds(report), [("parameter_required", True)])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        report = _one(_op(parameters=[]), _op(parameters=[{"name": "q", "in": "query"}]))
        self.assertEqual(_kinds(report), [("parameter_added", False)])

    def test_required_parameter_that_became_optional_is_non_breaking(self) -> None:
        report = _one(
            _op(parameters=[{"name": "q", "in": "query", "required": True}]),
            _op(parameters=[{"name": "q", "in": "query"}]),
        )
        self.assertEqual(_kinds(report), [("parameter_optional", False)])

    def test_removed_parameter_is_non_breaking(self) -> None:
        report = _one(_op(parameters=[{"name": "q", "in": "query"}]), _op(parameters=[]))
        self.assertEqual(_kinds(report), [("parameter_removed", False)])

    def test_path_parameter_is_always_required(self) -> None:
        report = _one(_op(parameters=[]), _op(parameters=[{"name": "id", "in": "path"}]), path="/x/{id}")
        self.assertEqual(_kinds(report), [("parameter_added", True)])

    def test_path_level_parameter_applies_to_each_operation(self) -> None:
        base = _spec({"/x": {"parameters": [], "get": {}, "post": {}}})
        cand = _spec({"/x": {"parameters": [{"name": "t", "in": "header", "required": True}], "get": {}, "post": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual([c.method for c in report.changes], ["get", "post"])
        self.assertTrue(all(c.kind == "parameter_added" and c.breaking for c in report.changes))

    def test_parameter_enum_added_where_none_is_breaking(self) -> None:
        report = _one(
            _op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}]),
            _op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]),
        )
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_parameter_type_change_is_breaking(self) -> None:
        report = _one(
            _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "integer"}}]),
            _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "string"}}]),
        )
        self.assertEqual(_kinds(report), [("type_changed", True)])


class TestRequestBody(unittest.TestCase):
    def test_new_required_request_body_is_breaking(self) -> None:
        report = _one(_op(), _op(request_schema={"type": "object"}, request_required=True))
        self.assertEqual(_kinds(report), [("request_body_added", True)])

    def test_new_optional_request_body_is_non_breaking(self) -> None:
        report = _one(_op(), _op(request_schema={"type": "object"}))
        self.assertEqual(_kinds(report), [("request_body_added", False)])

    def test_request_body_that_became_required_is_breaking(self) -> None:
        report = _one(
            _op(request_schema={"type": "object"}),
            _op(request_schema={"type": "object"}, request_required=True),
        )
        self.assertEqual(_kinds(report), [("request_body_required", True)])

    def test_request_body_removed_is_non_breaking(self) -> None:
        report = _one(_op(request_schema={"type": "object"}), _op())
        self.assertEqual(_kinds(report), [("request_body_removed", False)])

    def test_request_media_type_removed_is_breaking(self) -> None:
        base = _op(request_schema={"type": "object"})
        cand = _op()
        cand["requestBody"] = {"content": {"text/plain": {"schema": {"type": "string"}}}}
        report = _one(base, cand)
        self.assertIn(("request_media_removed", True), _kinds(report))


class TestRequestSchemaFields(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"name": {"type": "string"}}}
        cand = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertEqual(report.changes[0].location, "body.name")

    def test_added_required_request_field_is_breaking(self) -> None:
        base = {"type": "object", "properties": {}}
        cand = {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("request_field_added", True)])

    def test_added_optional_request_field_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"name": {"type": "string"}}}
        cand = {"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("request_field_added", False)])

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}}
        cand = {"type": "object", "properties": {"name": {"type": "string"}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("request_field_removed", False)])

    def test_request_field_that_became_optional_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        cand = {"type": "object", "properties": {"name": {"type": "string"}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("request_field_optional", False)])

    def test_request_field_type_change_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"age": {"type": "integer"}}}
        cand = {"type": "object", "properties": {"age": {"type": "string"}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("type_changed", True)])
        self.assertEqual(report.changes[0].location, "body.age")

    def test_request_enum_added_where_none_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"color": {"type": "string"}}}
        cand = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}}
        cand = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertIn("blue", report.changes[0].message)

    def test_request_enum_value_added_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}}
        cand = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_request_enum_removed_altogether_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}}
        cand = {"type": "object", "properties": {"color": {"type": "string"}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("enum_widened", False)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_required_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}}}
        cand = copy.deepcopy(base)
        cand["properties"]["address"]["required"] = ["zip"]
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertEqual(report.changes[0].location, "body.address.zip")

    def test_array_item_field_type_change_is_breaking(self) -> None:
        base = {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}}}
        cand = {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}}
        report = _one(_op(request_schema=base), _op(request_schema=cand))
        self.assertEqual(_kinds(report), [("type_changed", True)])
        self.assertEqual(report.changes[0].location, "body[].id")

    def test_ref_to_component_schema_is_resolved(self) -> None:
        def spec(field_type, required):
            schema = {"type": "object", "properties": {"n": {"type": field_type}}}
            if required:
                schema["required"] = ["n"]
            return _spec(
                {"/a": {"post": {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Thing"}}}}, "responses": {}}}},
                schemas={"Thing": schema},
            )
        report = compare_openapi(spec("integer", False), spec("integer", True))
        self.assertEqual(_kinds(report), [("request_field_required", True)])

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {}}}
        node["properties"]["child"] = node
        other = {"type": "object", "properties": {"child": {"type": "object", "properties": {"child": {}}}}}
        other["properties"]["child"]["properties"]["child"] = other["properties"]["child"]
        report = _one(_op(request_schema=node), _op(request_schema=other))
        self.assertEqual(report.changes, ())


class TestResponses(unittest.TestCase):
    def test_removed_response_status_is_breaking(self) -> None:
        base = _op(response_schema={"type": "object"})
        base["responses"]["404"] = {"description": "missing"}
        report = _one(base, _op(response_schema={"type": "object"}))
        self.assertEqual(_kinds(report), [("response_status_removed", True)])
        self.assertEqual(report.changes[0].status, "404")

    def test_added_response_status_is_non_breaking(self) -> None:
        base = _op(response_schema={"type": "object"})
        cand = _op(response_schema={"type": "object"})
        cand["responses"]["409"] = {"description": "conflict"}
        report = _one(base, cand)
        self.assertEqual(_kinds(report), [("response_status_added", False)])

    def test_removed_response_property_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}
        cand = {"type": "object", "properties": {"id": {"type": "string"}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("response_property_removed", True)])
        self.assertEqual(report.changes[0].location, "body.name")

    def test_added_response_property_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"id": {"type": "string"}}}
        cand = {"type": "object", "properties": {"id": {"type": "string"}, "extra": {"type": "string"}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("response_property_added", False)])

    def test_response_property_that_became_required_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"id": {"type": "string"}}}
        cand = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("response_property_required", False)])

    def test_response_property_that_became_optional_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        cand = {"type": "object", "properties": {"id": {"type": "string"}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("response_property_optional", True)])

    def test_response_property_type_change_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"id": {"type": "string"}}}
        cand = {"type": "object", "properties": {"id": {"type": "integer"}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("type_changed", True)])

    def test_response_enum_value_removed_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"state": {"type": "string", "enum": ["open", "closed"]}}}
        cand = {"type": "object", "properties": {"state": {"type": "string", "enum": ["open"]}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_response_enum_added_where_none_is_breaking(self) -> None:
        base = {"type": "object", "properties": {"state": {"type": "string"}}}
        cand = {"type": "object", "properties": {"state": {"type": "string", "enum": ["open"]}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_response_enum_value_added_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"state": {"type": "string", "enum": ["open"]}}}
        cand = {"type": "object", "properties": {"state": {"type": "string", "enum": ["open", "closed"]}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_response_enum_removed_altogether_is_non_breaking(self) -> None:
        base = {"type": "object", "properties": {"state": {"type": "string", "enum": ["open"]}}}
        cand = {"type": "object", "properties": {"state": {"type": "string"}}}
        report = _one(_op(response_schema=base), _op(response_schema=cand))
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_response_media_type_removed_is_breaking(self) -> None:
        base = _op(response_schema={"type": "object"})
        cand = _op()
        cand["responses"]["200"] = {"description": "ok", "content": {"text/plain": {"schema": {"type": "string"}}}}
        report = _one(base, cand)
        self.assertIn(("response_media_removed", True), _kinds(report))

    def test_response_media_type_added_is_non_breaking(self) -> None:
        base = _op(response_schema={"type": "object"})
        cand = _op(response_schema={"type": "object"})
        cand["responses"]["200"]["content"]["text/plain"] = {"schema": {"type": "string"}}
        report = _one(base, cand)
        self.assertEqual(_kinds(report), [("response_media_added", False)])


if __name__ == "__main__":
    unittest.main()
