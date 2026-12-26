import unittest

from repo_ready.openapi_diff_d26o8b_014 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)


def spec(paths=None):
    return {"openapi": "3.0.3", "paths": paths or {}}


def get_op(**extra):
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return {"get": op}


def kinds(report):
    return [(c.path, c.method, c.kind, c.severity) for c in report.changes]


class TestPathsAndMethods(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        base = spec({"/pets": get_op()})
        report = compare_openapi(base, base)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = spec({"/pets": get_op(), "/owners": get_op()})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("/owners", "", "removed-path", BREAKING)])
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": get_op(), "/owners": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("/owners", "", "added-path", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        base = spec({"/pets": {"get": get_op()["get"], "delete": get_op()["get"]}})
        cand = spec({"/pets": {"get": get_op()["get"], "post": get_op()["get"]}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [
                ("/pets", "delete", "removed-operation", BREAKING),
                ("/pets", "post", "added-operation", NON_BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        base = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "none"}}}}})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("/pets", "get", "removed-response", BREAKING)]
        )


class TestParameters(unittest.TestCase):
    def param_spec(self, *params):
        return spec({"/pets": get_op(parameters=list(params))})

    def test_new_required_parameter_is_breaking(self):
        base = self.param_spec()
        cand = self.param_spec({"name": "limit", "in": "query", "required": True})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "get", "new-required-parameter", BREAKING)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self):
        base = self.param_spec()
        cand = self.param_spec({"name": "limit", "in": "query"})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "get", "added-optional-parameter", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_made_required_is_breaking(self):
        base = self.param_spec({"name": "q", "in": "query", "required": False})
        cand = self.param_spec({"name": "q", "in": "query", "required": True})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "get", "parameter-now-required", BREAKING)],
        )

    def test_required_parameter_made_optional_is_non_breaking(self):
        base = self.param_spec({"name": "q", "in": "query", "required": True})
        cand = self.param_spec({"name": "q", "in": "query"})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "get", "parameter-now-optional", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self):
        base = self.param_spec({"name": "q", "in": "query"})
        report = compare_openapi(base, self.param_spec())
        self.assertEqual(
            kinds(report), [("/pets", "get", "removed-parameter", NON_BREAKING)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_same_name_in_different_location_is_a_different_parameter(self):
        base = self.param_spec({"name": "id", "in": "path", "required": True})
        cand = self.param_spec({"name": "id", "in": "query", "required": True})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [c.kind for c in report.changes],
            ["removed-parameter", "new-required-parameter"],
        )

    def test_malformed_parameter_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi(self.param_spec(), self.param_spec({"name": "q"}))


def body_spec(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return spec({"/pets": {"post": {"requestBody": body,
                                    "responses": {"200": {"description": "ok"}}}}})


class TestRequestBodyFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["age"],
        })
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "post", "new-required-field", BREAKING)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_field_is_non_breaking(self):
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}, "tag": {"type": "string"}},
        })
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "post", "added-optional-field", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_existing_request_field_made_required_is_breaking(self):
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({"type": "object", "properties": {"name": {"type": "string"}},
                          "required": ["name"]})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "post", "request-field-now-required", BREAKING)],
        )

    def test_removed_request_field_is_non_breaking(self):
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"},
                                                           "old": {"type": "string"}}})
        cand = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "post", "removed-request-field", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_body_is_breaking(self):
        base = spec({"/pets": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = body_spec({"type": "object"}, required=True)
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "post", "new-required-request-body", BREAKING)],
        )

    def test_request_body_removed_is_breaking(self):
        base = body_spec({"type": "object"})
        cand = spec({"/pets": {"post": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("/pets", "post", "removed-request-body", BREAKING)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_field_inside_object_is_breaking(self):
        base = body_spec({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {"id": {"type": "string"}}}}})
        cand = body_spec({"type": "object", "properties": {
            "owner": {"type": "object",
                      "properties": {"id": {"type": "string"},
                                     "email": {"type": "string"}},
                      "required": ["email"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.location, "requestBody.owner.email")
        self.assertEqual(change.kind, "new-required-field")
        self.assertEqual(change.severity, BREAKING)

    def test_nested_items_schema_is_compared(self):
        base = body_spec({"type": "array", "items": {"type": "object", "properties": {
            "a": {"type": "string"}}}})
        cand = body_spec({"type": "array", "items": {"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "string"}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.location, c.kind) for c in report.changes],
            [("requestBody.items.b", "added-optional-field")],
        )

    def test_enum_narrowed_is_breaking(self):
        base = body_spec({"type": "string", "enum": ["cat", "dog", "fish"]})
        cand = body_spec({"type": "string", "enum": ["cat", "dog"]})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("/pets", "post", "enum-narrowed", BREAKING)]
        )
        self.assertIn("fish", report.changes[0].detail)

    def test_enum_widened_is_non_breaking(self):
        base = body_spec({"type": "string", "enum": ["cat"]})
        cand = body_spec({"type": "string", "enum": ["cat", "bird"]})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("/pets", "post", "enum-widened", NON_BREAKING)]
        )
        self.assertFalse(report.has_breaking_changes)


class TestResponses(unittest.TestCase):
    def resp_spec(self, schema):
        return spec({"/pets": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {"application/json": {"schema": schema}}}}}}})

    def test_removed_response_property_is_breaking(self):
        base = self.resp_spec({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        cand = self.resp_spec({"type": "object", "properties": {
            "id": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in report.changes],
            [("responses[200].name", "removed-response-property", BREAKING)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self):
        base = self.resp_spec({"type": "object", "properties": {
            "id": {"type": "string"}}})
        cand = self.resp_spec({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("/pets", "get", "added-optional-field", NON_BREAKING)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_nested_removed_response_property_is_breaking(self):
        base = self.resp_spec({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {
                "id": {"type": "string"}, "email": {"type": "string"}}}}})
        cand = self.resp_spec({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {
                "id": {"type": "string"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.location, c.kind) for c in report.changes],
            [("responses[200].owner.email", "removed-response-property")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_status_is_non_breaking(self):
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "none"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("/pets", "get", "added-response", NON_BREAKING)]
        )


class TestValidationAndDeterminism(unittest.TestCase):
    def test_non_mapping_spec_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi([], spec())
        with self.assertRaises(TypeError):
            compare_openapi(spec(), None)

    def test_missing_or_non_3x_version_raises_value_error(self):
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {}}, spec())
        with self.assertRaises(ValueError):
            compare_openapi({"openapi": "2.0", "paths": {}}, spec())

    def test_missing_paths_raises_value_error(self):
        with self.assertRaises(ValueError):
            compare_openapi({"openapi": "3.0.0"}, spec())

    def test_non_mapping_paths_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi({"openapi": "3.0.0", "paths": []}, spec())

    def test_changes_are_sorted_and_stable(self):
        base = spec({"/b": get_op(), "/a": get_op()})
        cand = spec({"/c": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [c.path for c in report.changes], ["/a", "/b", "/c"]
        )
        self.assertEqual(report, compare_openapi(base, cand))
        self.assertEqual(
            [c.path for c in report.breaking()], ["/a", "/b"]
        )
        self.assertEqual([c.path for c in report.non_breaking()], ["/c"])


if __name__ == "__main__":
    unittest.main()
