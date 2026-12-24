import copy
import unittest

from repo_ready.openapi_diff_m23_d08 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiSpecChange,
    OpenApiSpecDiff,
    compareOpenApiSpecs,
)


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


def _kinds(diff):
    return [(change.kind, change.breaking) for change in diff.changes]


def _base():
    return _spec(
        {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {"id": {"type": "string"}, "email": {"type": "string"}},
                                    }
                                }
                            },
                        }
                    },
                },
                "post": {
                    "requestBody": _json_body(
                        {"type": "object", "properties": {"name": {"type": "string"}}}
                    ),
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        }
    )


class TestIdenticalSpecs(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        diff = compareOpenApiSpecs(_base(), _base())
        self.assertEqual(diff.changes, [])
        self.assertFalse(diff.has_breaking_changes)

    def test_returns_result_types(self) -> None:
        diff = compareOpenApiSpecs(_base(), _base())
        self.assertIsInstance(diff, OpenApiSpecDiff)
        self.assertEqual(diff.to_dict(), {"has_breaking_changes": False, "changes": []})

    def test_empty_documents_have_no_changes(self) -> None:
        diff = compareOpenApiSpecs({}, {"openapi": "3.0.3"})
        self.assertEqual(diff.changes, [])
        self.assertFalse(diff.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking_per_method(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(
            [(c.kind, c.method, c.breaking) for c in diff.changes],
            [("endpoint_removed", "get", True), ("endpoint_removed", "post", True)],
        )
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(diff.changes[0].message, "endpoint GET /users was removed")

    def test_removed_method_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("endpoint_removed", True)])
        self.assertEqual(diff.changes[0].method, "post")
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_status_code_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["201"]
        candidate["paths"]["/users"]["post"]["responses"]["400"] = {"description": "bad"}
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(
            [(c.kind, c.where, c.breaking) for c in diff.changes],
            [("response_status_removed", "response 201", True),
             ("response_status_added", "response 400", False)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]["properties"]["email"]
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("response_property_removed", True)])
        self.assertEqual(diff.changes[0].where, "response 200 application/json/properties/email")
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_parameter_is_compatible(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("parameter_removed", False)])
        self.assertFalse(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True, "schema": {"type": "integer"}}
        )
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("parameter_required_added", True)])
        self.assertEqual(diff.changes[0].where, "parameter query:page")
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_became_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("parameter_required_added", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_new_optional_parameter_is_compatible(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "schema": {"type": "string"}}
        )
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("parameter_added", False)])
        self.assertFalse(diff.has_breaking_changes)

    def test_path_parameter_is_always_required(self) -> None:
        candidate = _base()
        candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "expand", "in": "path", "schema": {"type": "string"}}
        ]
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertIn(("parameter_required_added", True), _kinds(diff))

    def test_parameter_ref_is_resolved(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Q"}]}}},
                     parameters={"Q": {"name": "q", "in": "query", "schema": {"type": "string"}}})
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Q"]["required"] = True
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(diff), [("parameter_required_added", True)])

    def test_request_body_became_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("request_body_required", True)])

    def test_request_body_added_required_is_breaking(self) -> None:
        base = _base()
        del base["paths"]["/users"]["post"]["requestBody"]
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"] = _json_body({"type": "object"}, True)
        self.assertEqual(_kinds(compareOpenApiSpecs(base, candidate)), [("request_body_required", True)])


class TestRequestFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"] = _json_body(
            {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
             "required": ["age"]}
        )
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("request_field_required", True)])
        self.assertEqual(diff.changes[0].where, "requestBody application/json/properties/age")

    def test_existing_field_became_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "required"] = ["name"]
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("request_field_required", True)])

    def test_additive_optional_request_field_is_compatible(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"] = _json_body(
            {"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}}
        )
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("request_field_added", False)])
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_request_field_is_compatible(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"] = _json_body({"type": "object", "properties": {}})
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("request_field_removed", False)])

    def test_added_response_property_is_compatible(self) -> None:
        candidate = _base()
        props = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"]["properties"]
        props["name"] = {"type": "string"}
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("response_property_added", False)])

    def test_added_response_status_is_compatible(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {"description": "missing"}
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("response_status_added", False)])
        self.assertFalse(diff.has_breaking_changes)

    def test_added_endpoint_is_compatible(self) -> None:
        candidate = _base()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        diff = compareOpenApiSpecs(_base(), candidate)
        self.assertEqual(_kinds(diff), [("endpoint_added", False)])
        self.assertFalse(diff.has_breaking_changes)


class TestEnums(unittest.TestCase):
    def test_narrowed_request_enum_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _json_body(
            {"type": "object", "properties": {"color": {"enum": ["red", "blue"]}}})}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"]["color"]["enum"] = ["red"]
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(diff), [("enum_narrowed", True)])
        self.assertIn("'blue'", diff.changes[0].message)

    def test_widened_enum_is_compatible(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"enum": ["a"]}}}}}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "enum"] = ["a", "b"]
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(diff), [("enum_widened", False)])

    def test_enum_introduced_and_dropped(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"type": "string"}}]}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["parameters"][0]["schema"]["enum"] = ["x"]
        self.assertEqual(_kinds(compareOpenApiSpecs(base, candidate)), [("enum_narrowed", True)])
        self.assertEqual(_kinds(compareOpenApiSpecs(candidate, base)), [("enum_widened", False)])

    def test_enum_values_of_any_type(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"enum": [1, 2, None]}}]}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["parameters"][0]["schema"]["enum"] = [1, None]
        self.assertEqual(_kinds(compareOpenApiSpecs(base, candidate)), [("enum_narrowed", True)])


class TestNestedSchemas(unittest.TestCase):
    def _nested(self, inner):
        return _spec({"/o": {"post": {"requestBody": _json_body(
            {"type": "object", "properties": {"user": inner}})}}})

    def test_new_required_nested_field_is_breaking(self) -> None:
        base = self._nested({"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = self._nested({"type": "object", "properties": {
            "name": {"type": "string"}, "zip": {"type": "string"}}, "required": ["zip"]})
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(diff), [("request_field_required", True)])
        self.assertEqual(diff.changes[0].where,
                         "requestBody application/json/properties/user/properties/zip")

    def test_nested_enum_narrowed_is_breaking(self) -> None:
        base = self._nested({"type": "object", "properties": {"role": {"enum": ["a", "b"]}}})
        candidate = self._nested({"type": "object", "properties": {"role": {"enum": ["a"]}}})
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(diff.changes[0].where,
                         "requestBody application/json/properties/user/properties/role")
        self.assertTrue(diff.has_breaking_changes)

    def test_array_items_are_compared(self) -> None:
        base = _spec({"/l": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "array", "items": {
                "type": "object", "properties": {"id": {}, "tag": {}}}}}}}}}}})
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/l"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"]["items"]["properties"]["tag"]
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(diff), [("response_property_removed", True)])
        self.assertEqual(diff.changes[0].where, "response 200 application/json/items/properties/tag")

    def test_ref_schemas_are_resolved(self) -> None:
        base = _spec(
            {"/u": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/User"})}}},
            schemas={"User": {"type": "object", "properties": {"name": {"type": "string"}}}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["required"] = ["name"]
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(diff), [("request_field_required", True)])

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec({"/n": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"})}}},
                     schemas={"Node": node})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(diff), [("request_field_added", False)])


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["get"]
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        first = compareOpenApiSpecs(_base(), candidate)
        second = compareOpenApiSpecs(_base(), copy.deepcopy(candidate))
        self.assertEqual(first.changes, second.changes)
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            sorted([(c.path, c.method) for c in first.changes],
                   key=lambda item: (item[0], item[1] is None, item[1] or "")),
        )
        self.assertEqual(
            [c.kind for c in first.changes],
            ["endpoint_removed", "request_body_required", "endpoint_removed"],
        )

    def test_input_order_does_not_change_output(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "a", "in": "query", "required": True, "schema": {"type": "string"}})
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "b", "in": "query", "required": True, "schema": {"type": "string"}})
        reversed_candidate = copy.deepcopy(candidate)
        reversed_candidate["paths"]["/users"]["get"]["parameters"].reverse()
        self.assertEqual(
            compareOpenApiSpecs(_base(), candidate).changes,
            compareOpenApiSpecs(_base(), reversed_candidate).changes,
        )

    def test_breaking_kinds_are_known(self) -> None:
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertIsInstance(OpenApiSpecChange("endpoint_removed", True, "/a", None, "", "m"),
                             OpenApiSpecChange)

    def test_change_to_dict(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        change = compareOpenApiSpecs(_base(), candidate).changes[0]
        self.assertEqual(change.to_dict(), {
            "kind": "endpoint_removed", "breaking": True, "path": "/users/{id}",
            "method": "delete", "where": "", "message": "endpoint DELETE /users/{id} was removed",
        })


class TestErrors(unittest.TestCase):
    def test_non_mapping_base_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compareOpenApiSpecs([], {})

    def test_non_mapping_candidate_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compareOpenApiSpecs({}, None)

    def test_paths_must_be_object(self) -> None:
        with self.assertRaises(ValueError):
            compareOpenApiSpecs({"paths": []}, {})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(ValueError):
            compareOpenApiSpecs({"paths": {"/a": {"get": "nope"}}}, {"paths": {"/a": {"get": {}}}})

    def test_parameter_needs_name_and_in(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"in": "query"}]}}})
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(bad, bad)

    def test_parameters_must_be_array(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": {"name": "x"}}}})
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(bad, bad)

    def test_required_must_be_array(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _json_body({"required": "name"})}}})
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(base, base)

    def test_non_local_ref_is_rejected(self) -> None:
        bad = _spec({"/a": {"post": {"requestBody": _json_body({"$ref": "other.yaml#/X"})}}})
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(bad, bad)

    def test_unresolved_ref_is_rejected(self) -> None:
        bad = _spec({"/a": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Missing"})}}})
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(bad, bad)

    def test_circular_ref_is_rejected(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/A"}]}}},
                    parameters={"A": {"$ref": "#/components/parameters/A"}})
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(bad, bad)


if __name__ == "__main__":
    unittest.main()
