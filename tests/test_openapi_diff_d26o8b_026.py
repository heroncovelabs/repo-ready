import copy
import unittest

from repo_ready.openapi_diff_d26o8b_026 import (
    BREAKING,
    NON_BREAKING,
    DiffReport,
    OpenAPIDiffError,
    compare_openapi,
)


def spec(paths):
    return {"openapi": "3.0.3", "paths": paths}


def get_op(**extra):
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return {"get": op}


def kinds(report: DiffReport):
    return [(c.severity, c.kind) for c in report.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        base = spec({"/pets": get_op()})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = spec({"/pets": get_op(), "/owners": get_op()})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "path.removed")])
        self.assertEqual(report.changes[0].location, "/owners")
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": get_op(), "/owners": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "path.added")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = spec({"/pets": {"get": get_op()["get"], "delete": get_op()["get"]}})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "operation.removed")])
        self.assertEqual(report.changes[0].location, "DELETE /pets")

    def test_added_operation_is_non_breaking(self):
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": {"get": get_op()["get"], "post": get_op()["get"]}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "operation.added")])
        self.assertEqual(report.changes[0].location, "POST /pets")

    def test_removed_response_status_is_breaking(self):
        base = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "none"}}}}})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "response.removed")])
        self.assertIn("404", report.changes[0].message)

    def test_added_response_status_is_non_breaking(self):
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "500": {"description": "err"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "response.added")])

    def test_empty_and_missing_paths_are_accepted(self):
        self.assertEqual(compare_openapi({}, {}).changes, ())
        self.assertEqual(compare_openapi({"paths": None}, {"paths": {}}).changes, ())

    def test_changes_are_sorted_breaking_first(self):
        base = spec({"/a": get_op(), "/b": get_op()})
        cand = spec({"/c": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "path.removed"), (BREAKING, "path.removed"),
             (NON_BREAKING, "path.added")],
        )
        self.assertEqual(
            [c.location for c in report.changes], ["/a", "/b", "/c"]
        )
        self.assertEqual(report, compare_openapi(base, cand))


class TestParameters(unittest.TestCase):
    def _with_params(self, params):
        return spec({"/pets": get_op(parameters=params)})

    def test_newly_required_parameter_is_breaking(self):
        base = self._with_params([])
        cand = self._with_params(
            [{"name": "limit", "in": "query", "required": True}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "parameter.added_required")])
        self.assertTrue(report.has_breaking_changes)

    def test_newly_optional_parameter_is_non_breaking(self):
        base = self._with_params([])
        cand = self._with_params(
            [{"name": "limit", "in": "query", "required": False}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "parameter.added_optional")])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        base = self._with_params([{"name": "id", "in": "path", "required": False}])
        cand = self._with_params([{"name": "id", "in": "path", "required": True}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "parameter.became_required")])

    def test_parameter_becoming_optional_is_non_breaking(self):
        base = self._with_params([{"name": "q", "in": "query", "required": True}])
        cand = self._with_params([{"name": "q", "in": "query"}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "parameter.became_optional")])

    def test_removed_parameter_is_breaking(self):
        base = self._with_params([{"name": "q", "in": "query"}])
        cand = self._with_params([])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "parameter.removed")])

    def test_same_name_in_different_location_is_a_different_parameter(self):
        base = self._with_params([{"name": "id", "in": "query"}])
        cand = self._with_params([{"name": "id", "in": "header"}])
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "parameter.removed"), (NON_BREAKING, "parameter.added_optional")],
        )

    def test_parameter_without_name_or_location_is_rejected(self):
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi(self._with_params([]), self._with_params([{"in": "query"}]))
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi(self._with_params([]), self._with_params([{"name": "x"}]))

    def test_parameters_must_be_a_list(self):
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi(self._with_params([]), self._with_params({"name": "x"}))


def body_spec(schema, required=False):
    return spec({"/pets": {"post": {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        },
        "responses": {"201": {"description": "created"}},
    }}})


def response_spec(schema):
    return spec({"/pets": {"get": {"responses": {"200": {
        "description": "ok",
        "content": {"application/json": {"schema": schema}},
    }}}}})


class TestRequestSchema(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self):
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["age"],
        })
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "field.added_required")])
        self.assertEqual(report.changes[0].location, "POST /pets")
        self.assertIn("age", report.changes[0].message)

    def test_existing_field_becoming_required_is_breaking(self):
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({"type": "object", "properties": {"name": {"type": "string"}},
                          "required": ["name"]})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "field.became_required")])

    def test_additive_optional_field_is_non_breaking(self):
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "field.added_optional")])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_body_is_breaking(self):
        schema = {"type": "object", "properties": {}}
        report = compare_openapi(body_spec(schema, False), body_spec(schema, True))
        self.assertEqual(kinds(report), [(BREAKING, "request_body.became_required")])

    def test_narrowed_enum_is_breaking(self):
        base = body_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green", "blue"]}}})
        cand = body_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "enum.narrowed")])
        self.assertIn("blue", report.changes[0].message)

    def test_widened_enum_is_not_breaking(self):
        base = body_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})
        cand = body_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_field_type_change_is_breaking(self):
        base = body_spec({"type": "object", "properties": {"n": {"type": "integer"}}})
        cand = body_spec({"type": "object", "properties": {"n": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "field.type_changed")])

    def test_request_without_json_content_has_no_schema_diff(self):
        base = spec({"/pets": {"post": {"requestBody": {"content": {}},
                                        "responses": {}}}})
        self.assertEqual(compare_openapi(base, base).changes, ())


class TestResponseSchema(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        base = response_spec({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        cand = response_spec({"type": "object", "properties": {
            "id": {"type": "integer"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "field.removed")])
        self.assertIn("name", report.changes[0].message)

    def test_added_response_property_is_non_breaking(self):
        base = response_spec({"type": "object", "properties": {
            "id": {"type": "integer"}}})
        cand = response_spec({"type": "object", "properties": {
            "id": {"type": "integer"}, "tag": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "field.added_optional")])

    def test_response_schema_removed_entirely_is_not_diffed(self):
        base = response_spec({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = spec({"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        self.assertEqual(compare_openapi(base, cand).changes, ())


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_removed_is_breaking_with_dotted_path(self):
        base = response_spec({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {
                "name": {"type": "string"}, "email": {"type": "string"}}}}})
        cand = response_spec({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"name": {"type": "string"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "field.removed")])
        self.assertIn("owner.email", report.changes[0].message)

    def test_nested_required_field_added_is_breaking(self):
        base = body_spec({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"name": {"type": "string"}}}}})
        cand = body_spec({"type": "object", "properties": {"owner": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "id": {"type": "integer"}},
            "required": ["id"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "field.added_required")])
        self.assertIn("owner.id", report.changes[0].message)

    def test_array_item_enum_narrowed_is_breaking(self):
        base = body_spec({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}})
        cand = body_spec({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a"]}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "enum.narrowed")])
        self.assertIn("tags.items", report.changes[0].message)

    def test_optional_nested_addition_is_non_breaking(self):
        base = response_spec({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {}}}})
        cand = response_spec({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"phone": {"type": "string"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "field.added_optional")])
        self.assertIn("owner.phone", report.changes[0].message)


class TestMalformedInput(unittest.TestCase):
    def test_non_mapping_spec_is_rejected(self):
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi([], {})
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi({}, None)

    def test_paths_must_be_mapping_with_slash_names(self):
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi({"paths": []}, {})
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi(spec({"pets": get_op()}), spec({}))

    def test_path_item_and_operation_must_be_mappings(self):
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi(spec({"/x": []}), spec({}))
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi(spec({"/x": {"get": "oops"}}), spec({"/x": {"get": {}}}))


if __name__ == "__main__":
    unittest.main()
