import unittest

from repo_ready.openapi_diff_d26o7a_050 import (
    BREAKING,
    NON_BREAKING,
    OpenAPIDiffError,
    compare_openapi_specs,
)


def spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "paths": paths}


def pets_get(parameters=None, responses=None) -> dict:
    op = {"responses": responses or {"200": {"description": "ok"}}}
    if parameters is not None:
        op["parameters"] = parameters
    return {"/pets": {"get": op}}


def body_post(schema: dict) -> dict:
    return {
        "/pets": {
            "post": {
                "requestBody": {
                    "content": {"application/json": {"schema": schema}}
                },
                "responses": {"201": {"description": "created"}},
            }
        }
    }


def kinds(report) -> list[tuple[str, str]]:
    return [(c.severity, c.kind) for c in report.changes]


class TestIdenticalAndEmpty(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        s = spec(pets_get())
        report = compare_openapi_specs(s, s)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_count, 0)
        self.assertEqual(report.non_breaking_count, 0)

    def test_empty_specs_have_no_changes(self) -> None:
        report = compare_openapi_specs({}, {"paths": {}})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        base = spec(pets_get())
        report = compare_openapi_specs(base, spec({}))
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(kinds(report), [(BREAKING, "path_removed")])
        self.assertEqual(report.changes[0].location, "/pets")

    def test_removed_method_is_breaking(self) -> None:
        base = {"/pets": {"get": {}, "delete": {}}}
        cand = {"/pets": {"get": {}}}
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(BREAKING, "operation_removed")])
        self.assertEqual(report.changes[0].location, "DELETE /pets")

    def test_removed_response_status_is_breaking(self) -> None:
        base = pets_get(responses={"200": {"description": "ok"}, "404": {"description": "nf"}})
        cand = pets_get(responses={"200": {"description": "ok"}})
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(BREAKING, "response_status_removed")])
        self.assertEqual(report.changes[0].location, "GET /pets response 404")

    def test_removed_required_parameter_is_breaking(self) -> None:
        base = pets_get(parameters=[{"in": "query", "name": "limit", "required": True}])
        cand = pets_get(parameters=[])
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(BREAKING, "required_parameter_removed")])

    def test_removed_optional_parameter_is_non_breaking(self) -> None:
        base = pets_get(parameters=[{"in": "query", "name": "q"}])
        cand = pets_get(parameters=[])
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "optional_parameter_removed")])
        self.assertFalse(report.has_breaking_changes)


class TestAdditions(unittest.TestCase):
    def test_added_path_is_non_breaking(self) -> None:
        report = compare_openapi_specs(spec({}), spec(pets_get()))
        self.assertEqual(kinds(report), [(NON_BREAKING, "path_added")])
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.non_breaking_count, 1)

    def test_added_operation_is_non_breaking(self) -> None:
        base = {"/pets": {"get": {}}}
        cand = {"/pets": {"get": {}, "post": {}}}
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "operation_added")])
        self.assertEqual(report.changes[0].location, "POST /pets")

    def test_newly_required_parameter_is_breaking(self) -> None:
        base = pets_get(parameters=[])
        cand = pets_get(parameters=[{"in": "header", "name": "X-Key", "required": True}])
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(kinds(report), [(BREAKING, "required_parameter_added")])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = pets_get(parameters=[])
        cand = pets_get(parameters=[{"in": "query", "name": "page"}])
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "optional_parameter_added")])

    def test_parameter_becoming_required_is_breaking(self) -> None:
        base = pets_get(parameters=[{"in": "query", "name": "q", "required": False}])
        cand = pets_get(parameters=[{"in": "query", "name": "q", "required": True}])
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(BREAKING, "parameter_became_required")])

    def test_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = pets_get(parameters=[{"in": "query", "name": "q", "required": True}])
        cand = pets_get(parameters=[{"in": "query", "name": "q"}])
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "parameter_became_optional")])

    def test_added_response_status_is_non_breaking(self) -> None:
        base = pets_get(responses={"200": {"description": "ok"}})
        cand = pets_get(responses={"200": {"description": "ok"}, "500": {"description": "err"}})
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "response_status_added")])


class TestRequestSchemas(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self) -> None:
        base = body_post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["age"],
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            [(c.kind, c.location) for c in report.changes],
            [("required_field_added", "POST /pets body.age")],
        )

    def test_additive_optional_field_is_non_breaking(self) -> None:
        base = body_post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_post({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "nickname": {"type": "string"},
            },
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "optional_field_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        base = body_post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(BREAKING, "field_became_required")])

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = body_post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "tag": {"type": "string"}},
        })
        cand = body_post({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "request_field_removed")])

    def test_narrowed_enum_is_breaking(self) -> None:
        base = body_post({
            "type": "object",
            "properties": {"size": {"type": "string", "enum": ["S", "M", "L"]}},
        })
        cand = body_post({
            "type": "object",
            "properties": {"size": {"type": "string", "enum": ["S", "M"]}},
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(BREAKING, "enum_narrowed")])
        self.assertEqual(report.changes[0].location, "POST /pets body.size")

    def test_widened_enum_is_non_breaking(self) -> None:
        base = body_post({
            "type": "object",
            "properties": {"size": {"type": "string", "enum": ["S"]}},
        })
        cand = body_post({
            "type": "object",
            "properties": {"size": {"type": "string", "enum": ["S", "XL"]}},
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "enum_widened")])

    def test_nested_object_field_diff_is_recursive(self) -> None:
        base = body_post({
            "type": "object",
            "properties": {
                "owner": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                }
            },
        })
        cand = body_post({
            "type": "object",
            "properties": {
                "owner": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                    "required": ["email"],
                }
            },
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(
            [(c.kind, c.location) for c in report.changes],
            [("required_field_added", "POST /pets body.owner.email")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_array_items_enum_narrowed(self) -> None:
        base = body_post({
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["a", "b"]},
                }
            },
        })
        cand = body_post({
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["a"]},
                }
            },
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(
            [(c.severity, c.kind, c.location) for c in report.changes],
            [(BREAKING, "enum_narrowed", "POST /pets body.tags[]")],
        )


class TestResponses(unittest.TestCase):
    @staticmethod
    def with_response_schema(schema: dict) -> dict:
        return pets_get(responses={
            "200": {
                "description": "ok",
                "content": {"application/json": {"schema": schema}},
            }
        })

    def test_removed_response_property_is_breaking(self) -> None:
        base = self.with_response_schema({
            "type": "object",
            "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
        })
        cand = self.with_response_schema({
            "type": "object",
            "properties": {"id": {"type": "integer"}},
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(BREAKING, "response_property_removed")])
        self.assertEqual(report.changes[0].location, "GET /pets response 200 body.name")

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self.with_response_schema({
            "type": "object",
            "properties": {"id": {"type": "integer"}},
        })
        cand = self.with_response_schema({
            "type": "object",
            "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(kinds(report), [(NON_BREAKING, "optional_field_added")])

    def test_nested_response_property_removed_is_breaking(self) -> None:
        base = self.with_response_schema({
            "type": "object",
            "properties": {
                "owner": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "email": {"type": "string"}},
                }
            },
        })
        cand = self.with_response_schema({
            "type": "object",
            "properties": {
                "owner": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                }
            },
        })
        report = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(
            [(c.severity, c.location) for c in report.changes],
            [(BREAKING, "GET /pets response 200 body.owner.email")],
        )


class TestDeterminismAndValidation(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        base = {"/b": {"get": {}}, "/a": {"get": {}}}
        cand = {"/c": {"get": {}}}
        first = compare_openapi_specs(spec(base), spec(cand))
        second = compare_openapi_specs(spec(base), spec(cand))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.severity, c.kind, c.location) for c in first.changes],
            [
                (BREAKING, "path_removed", "/a"),
                (BREAKING, "path_removed", "/b"),
                (NON_BREAKING, "path_added", "/c"),
            ],
        )
        self.assertEqual(first.breaking_count, 2)
        self.assertEqual(first.non_breaking_count, 1)

    def test_non_mapping_spec_raises(self) -> None:
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi_specs([], spec({}))
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi_specs(spec({}), "nope")

    def test_non_mapping_path_item_raises(self) -> None:
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi_specs(spec({"/x": []}), spec({}))

    def test_malformed_parameter_raises(self) -> None:
        bad = pets_get(parameters=[{"name": "q"}])
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi_specs(spec(bad), spec(pets_get()))

    def test_parameters_must_be_list(self) -> None:
        bad = pets_get(parameters={"in": "query"})
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi_specs(spec(pets_get()), spec(bad))

    def test_enum_must_be_list(self) -> None:
        base = body_post({"type": "object", "properties": {"s": {"enum": ["a"]}}})
        cand = body_post({"type": "object", "properties": {"s": {"enum": "a"}}})
        with self.assertRaises(OpenAPIDiffError):
            compare_openapi_specs(spec(base), spec(cand))


if __name__ == "__main__":
    unittest.main()
