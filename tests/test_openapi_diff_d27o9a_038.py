import unittest

from repo_ready.openapi_diff_d27o9a_038 import (
    BREAKING,
    NON_BREAKING,
    diff_openapi,
)


def spec(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def get_op(**op):
    return {"get": op}


def body_op(schema, required=True):
    return {
        "post": {
            "requestBody": {
                "required": required,
                "content": {"application/json": {"schema": schema}},
            },
            "responses": {"200": {"description": "ok"}},
        }
    }


def locations(result, severity=None):
    return [
        c.location
        for c in result.changes
        if severity is None or c.severity == severity
    ]


class TestPathsAndMethods(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        base = spec({"/a": get_op(responses={"200": {"description": "ok"}})})
        result = diff_openapi(base, base)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = spec({"/a": get_op(), "/b": get_op()})
        cand = spec({"/a": get_op()})
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(len(result.breaking), 1)
        self.assertEqual(result.breaking[0].location, "/b")
        self.assertEqual(result.breaking[0].message, "path '/b' was removed")

    def test_added_path_is_non_breaking(self):
        base = spec({"/a": get_op()})
        cand = spec({"/a": get_op(), "/b": get_op()})
        result = diff_openapi(base, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(locations(result, NON_BREAKING), ["/b"])

    def test_removed_method_is_breaking(self):
        base = spec({"/a": {"get": {}, "delete": {}}})
        cand = spec({"/a": {"get": {}}})
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.breaking[0].location, "DELETE /a")
        self.assertEqual(result.breaking[0].message, "operation DELETE /a was removed")

    def test_added_method_is_non_breaking(self):
        base = spec({"/a": {"get": {}}})
        cand = spec({"/a": {"get": {}, "put": {}}})
        result = diff_openapi(base, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(locations(result, NON_BREAKING), ["PUT /a"])

    def test_removed_status_code_is_breaking_and_added_is_not(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "500": {"description": "err"}}}}})
        result = diff_openapi(base, cand)
        self.assertEqual(locations(result, BREAKING), ["GET /a"])
        self.assertEqual(
            result.breaking[0].message, "response status 404 was removed at GET /a"
        )
        self.assertEqual(
            result.non_breaking[0].message, "response status 500 was added at GET /a"
        )

    def test_invalid_version_raises(self):
        with self.assertRaises(ValueError):
            diff_openapi({"openapi": "2.0", "paths": {}}, spec())
        with self.assertRaises(ValueError):
            diff_openapi({"paths": {}}, spec())

    def test_non_mapping_input_raises(self):
        with self.assertRaises(TypeError):
            diff_openapi([], spec())
        with self.assertRaises(TypeError):
            diff_openapi(spec(), None)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = spec({"/a": get_op(parameters=[])})
        cand = spec({"/a": get_op(parameters=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])})
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message,
            "new required parameter 'q' (query)",
        )

    def test_new_optional_parameter_is_non_breaking(self):
        base = spec({"/a": get_op()})
        cand = spec({"/a": get_op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        result = diff_openapi(base, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            result.non_breaking[0].message,
            "optional parameter 'q' (query) was added",
        )

    def test_parameter_becoming_required_is_breaking(self):
        p = {"name": "id", "in": "path", "schema": {"type": "integer"}}
        base = spec({"/a/{id}": get_op(parameters=[dict(p, required=False)])})
        cand = spec({"/a/{id}": get_op(parameters=[dict(p, required=True)])})
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertIn("became required", result.breaking[0].message)

    def test_removed_parameter_is_non_breaking(self):
        base = spec({"/a": get_op(parameters=[{"name": "q", "in": "query"}])})
        cand = spec({"/a": get_op()})
        result = diff_openapi(base, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(len(result.non_breaking), 1)

    def test_parameter_ref_resolves_through_components(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True}}}
        base = spec({"/a": get_op()}, components)
        cand = spec({"/a": get_op(parameters=[{"$ref": "#/components/parameters/Limit"}])}, components)
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message, "new required parameter 'limit' (query)"
        )


class TestRequestSchemaFields(unittest.TestCase):
    def test_new_required_field_is_breaking(self):
        base = body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })
        result = diff_openapi(spec({"/a": base}), spec({"/a": cand}))
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message, "new required field 'POST /a request.email'"
        )

    def test_additive_optional_field_is_non_breaking(self):
        base = body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nick": {"type": "string"}},
        })
        result = diff_openapi(spec({"/a": base}), spec({"/a": cand}))
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            result.non_breaking[0].message,
            "optional field 'POST /a request.nick' was added",
        )

    def test_field_becoming_required_is_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        cand_schema = dict(schema, required=["name"])
        result = diff_openapi(
            spec({"/a": body_op(schema)}), spec({"/a": body_op(cand_schema)})
        )
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message,
            "field 'POST /a request.name' became required",
        )

    def test_request_body_added_as_required_is_breaking(self):
        base = spec({"/a": {"post": {"responses": {}}}})
        cand = spec({"/a": body_op({"type": "object"}, required=True)})
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)

    def test_request_body_added_optional_is_non_breaking(self):
        base = spec({"/a": {"post": {"responses": {}}}})
        cand = spec({"/a": body_op({"type": "object"}, required=False)})
        result = diff_openapi(base, cand)
        self.assertFalse(result.has_breaking_changes)


class TestEnums(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self):
        base = body_op({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        cand = body_op({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        result = diff_openapi(spec({"/a": base}), spec({"/a": cand}))
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message,
            "enum narrowed at POST /a request.color: removed 'blue'",
        )

    def test_widened_enum_is_non_breaking(self):
        base = body_op({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = body_op({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        result = diff_openapi(spec({"/a": base}), spec({"/a": cand}))
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            result.non_breaking[0].message,
            "enum widened at POST /a request.color: added 'blue'",
        )


class TestResponseProperties(unittest.TestCase):
    def _resp(self, schema):
        return spec({"/a": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {"application/json": {"schema": schema}},
        }}}}})

    def test_removed_response_property_is_breaking(self):
        base = self._resp({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "integer"}}})
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message,
            "field 'GET /a response 200.name' was removed",
        )

    def test_added_response_property_is_non_breaking(self):
        base = self._resp({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})
        result = diff_openapi(base, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(len(result.non_breaking), 1)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_field_is_breaking_with_dotted_location(self):
        base = body_op({"type": "object", "properties": {
            "user": {"type": "object", "properties": {"zip": {"type": "string"}}},
        }})
        cand = body_op({"type": "object", "properties": {
            "user": {
                "type": "object",
                "properties": {"zip": {"type": "string"}, "country": {"type": "string"}},
                "required": ["country"],
            },
        }})
        result = diff_openapi(spec({"/a": base}), spec({"/a": cand}))
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message,
            "new required field 'POST /a request.user.country'",
        )
        self.assertEqual(result.breaking[0].location, "POST /a request.user.country")

    def test_nested_enum_narrowing_inside_array_items_is_breaking(self):
        base = body_op({"type": "array", "items": {"type": "string", "enum": ["a", "b"]}})
        cand = body_op({"type": "array", "items": {"type": "string", "enum": ["a"]}})
        result = diff_openapi(spec({"/a": base}), spec({"/a": cand}))
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message,
            "enum narrowed at POST /a request.items: removed 'b'",
        )

    def test_schema_ref_is_resolved_before_diffing(self):
        components = {"schemas": {"Pet": {"type": "object", "properties": {"id": {"type": "integer"}}}}}
        base = spec({"/a": body_op({"$ref": "#/components/schemas/Pet"})}, components)
        new_pet = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
        cand_components = {"schemas": {"Pet": new_pet}}
        cand = spec({"/a": body_op({"$ref": "#/components/schemas/Pet"})}, cand_components)
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.breaking[0].message,
            "field 'POST /a request.id' became required",
        )

    def test_unresolved_ref_raises(self):
        base = body_op({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            diff_openapi(spec({"/a": base}), spec({"/a": base}))


class TestVerdictAndOrdering(unittest.TestCase):
    def test_result_is_sorted_breaking_first_and_deterministic(self):
        base = spec({"/a": get_op(), "/z": get_op()})
        cand = spec({"/a": get_op(), "/b": get_op()})
        result = diff_openapi(base, cand)
        self.assertEqual(
            [(c.severity, c.location) for c in result.changes],
            [(BREAKING, "/z"), (NON_BREAKING, "/b")],
        )
        self.assertEqual(result, diff_openapi(base, cand))

    def test_only_non_breaking_changes_pass_gate(self):
        base = spec({"/a": get_op()})
        cand = spec({"/a": get_op(), "/b": get_op()})
        self.assertFalse(diff_openapi(base, cand).has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
