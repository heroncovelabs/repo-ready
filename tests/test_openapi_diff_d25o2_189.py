import copy
import unittest

from repo_ready.openapi_diff_d25o2_189 import (
    BREAKING,
    NON_BREAKING,
    BreakingChange,
    compare_specs,
)


def spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "paths": paths}


def get_op(**extra) -> dict:
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return op


def kinds(report) -> list[tuple[str, str]]:
    return [(c.kind, c.severity) for c in report.changes]


class TestBreakingRemovals(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        base = spec({"/pets": {"get": get_op()}})
        report = compare_specs(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        base = spec({"/pets": {"get": get_op()}, "/owners": {"get": get_op()}})
        cand = spec({"/pets": {"get": get_op()}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (
                BreakingChange("/owners", "path.removed", BREAKING, "path removed"),
            ),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        base = spec({"/pets": {"get": get_op(), "delete": get_op()}})
        cand = spec({"/pets": {"get": get_op()}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (
                BreakingChange(
                    "DELETE /pets", "operation.removed", BREAKING, "operation removed"
                ),
            ),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_status_code_is_breaking(self) -> None:
        base = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "none"}}}}})
        cand = spec({"/pets": {"get": get_op()}})
        report = compare_specs(base, cand)
        self.assertEqual(
            kinds(report), [("response.removed", BREAKING)]
        )
        self.assertEqual(report.changes[0].location, "GET /pets response 404")

    def test_added_path_and_method_are_non_breaking(self) -> None:
        base = spec({"/pets": {"get": get_op()}})
        cand = spec({"/pets": {"get": get_op(), "post": get_op()},
                     "/owners": {"get": get_op()}})
        report = compare_specs(base, cand)
        self.assertEqual(
            kinds(report),
            [("path.added", NON_BREAKING), ("operation.added", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def _with_params(self, *params) -> dict:
        return spec({"/pets": {"get": get_op(parameters=list(params))}})

    def test_newly_required_parameter_is_breaking(self) -> None:
        base = self._with_params()
        cand = self._with_params({"name": "limit", "in": "query", "required": True,
                                  "schema": {"type": "integer"}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (BreakingChange(
                "GET /pets parameter query:limit",
                "parameter.required_added", BREAKING, "new required parameter"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = self._with_params()
        cand = self._with_params({"name": "limit", "in": "query",
                                  "schema": {"type": "integer"}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter.added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        p_opt = {"name": "q", "in": "query", "schema": {"type": "string"}}
        p_req = {"name": "q", "in": "query", "required": True,
                 "schema": {"type": "string"}}
        report = compare_specs(self._with_params(p_opt), self._with_params(p_req))
        self.assertEqual(kinds(report), [("parameter.became_required", BREAKING)])

    def test_removed_parameter_is_breaking(self) -> None:
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        report = compare_specs(self._with_params(p), self._with_params())
        self.assertEqual(kinds(report), [("parameter.removed", BREAKING)])

    def test_same_name_different_location_is_a_different_parameter(self) -> None:
        q = {"name": "id", "in": "query", "schema": {"type": "string"}}
        h = {"name": "id", "in": "header", "schema": {"type": "string"}}
        report = compare_specs(self._with_params(q), self._with_params(h))
        self.assertEqual(
            kinds(report),
            [("parameter.added", NON_BREAKING), ("parameter.removed", BREAKING)],
        )


class TestRequestBodySchemas(unittest.TestCase):
    def _body(self, schema: dict, required: bool = False) -> dict:
        return spec({"/pets": {"post": {
            "requestBody": {"required": required,
                            "content": {"application/json": {"schema": schema}}},
            "responses": {"201": {"description": "created"}},
        }}})

    def test_new_required_request_field_is_breaking(self) -> None:
        base = self._body({"type": "object", "properties": {
            "name": {"type": "string"}}})
        cand = self._body({"type": "object",
                           "properties": {"name": {"type": "string"},
                                          "age": {"type": "integer"}},
                           "required": ["age"]})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (BreakingChange(
                "POST /pets requestBody schema.age",
                "field.required_added", BREAKING, "new required request field"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_field_is_non_breaking(self) -> None:
        base = self._body({"type": "object", "properties": {
            "name": {"type": "string"}}})
        cand = self._body({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("field.added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_field_becoming_required_is_breaking(self) -> None:
        base = self._body({"type": "object", "properties": {
            "name": {"type": "string"}}})
        cand = self._body({"type": "object", "properties": {
            "name": {"type": "string"}}, "required": ["name"]})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("field.became_required", BREAKING)])

    def test_new_required_request_body_is_breaking(self) -> None:
        base = spec({"/pets": {"post": {
            "responses": {"201": {"description": "created"}}}}})
        cand = self._body({"type": "object"}, required=True)
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("requestBody.required_added", BREAKING)])

    def test_nested_schema_diff_reports_dotted_location(self) -> None:
        base = self._body({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {
                "email": {"type": "string"}}}}})
        cand = self._body({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {
                "email": {"type": "string"},
                "phone": {"type": "string"}},
                "required": ["phone"]}}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (BreakingChange(
                "POST /pets requestBody schema.owner.phone",
                "field.required_added", BREAKING, "new required request field"),),
        )

    def test_array_items_diff_uses_brackets(self) -> None:
        base = self._body({"type": "array", "items": {"type": "object",
            "properties": {"id": {"type": "string"}}}})
        cand = self._body({"type": "array", "items": {"type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"]}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (BreakingChange(
                "POST /pets requestBody schema[].id",
                "field.became_required", BREAKING,
                "optional request field became required"),),
        )


class TestEnumsAndResponses(unittest.TestCase):
    def _status(self, schema: dict) -> dict:
        return spec({"/pets": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {"application/json": {"schema": schema}}}}}}})

    def test_narrowed_enum_is_breaking(self) -> None:
        base = self._status({"type": "string", "enum": ["cat", "dog", "fish"]})
        cand = self._status({"type": "string", "enum": ["cat", "dog"]})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (BreakingChange(
                "GET /pets response 200 schema enum",
                "enum.narrowed", BREAKING, "enum values removed: 'fish'"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_widened_enum_is_non_breaking(self) -> None:
        base = self._status({"type": "string", "enum": ["cat"]})
        cand = self._status({"type": "string", "enum": ["cat", "bird"]})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("enum.widened", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        base = self._status({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        cand = self._status({"type": "object", "properties": {
            "id": {"type": "string"}}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (BreakingChange(
                "GET /pets response 200 schema.name",
                "field.removed", BREAKING, "response property removed"),),
        )

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self._status({"type": "object", "properties": {
            "id": {"type": "string"}}})
        cand = self._status({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("field.added", NON_BREAKING)])


class TestReportShapeAndErrors(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        base = spec({"/b": {"get": get_op()}, "/a": {"get": get_op()}})
        cand = spec({"/c": {"get": get_op()}})
        first = compare_specs(base, cand)
        second = compare_specs(base, cand)
        self.assertEqual(first, second)
        self.assertEqual(
            [c.location for c in first.changes],
            sorted(c.location for c in first.changes),
        )

    def test_breaking_and_non_breaking_views(self) -> None:
        base = spec({"/a": {"get": get_op()}})
        cand = spec({"/b": {"get": get_op()}})
        report = compare_specs(base, cand)
        self.assertEqual(len(report.breaking), 1)
        self.assertEqual(len(report.non_breaking), 1)
        self.assertEqual(report.breaking[0].kind, "path.removed")

    def test_empty_paths_produce_empty_report(self) -> None:
        report = compare_specs(spec({}), spec({}))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_non_mapping_spec_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_specs(None, spec({}))
        with self.assertRaises(TypeError):
            compare_specs(spec({}), ["paths"])

    def test_missing_paths_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_specs({"openapi": "3.0.3"}, spec({}))
        with self.assertRaises(ValueError):
            compare_specs(spec({}), {"paths": []})


if __name__ == "__main__":
    unittest.main()
