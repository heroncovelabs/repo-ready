import unittest

from repo_ready.openapi_diff_d25o3_014 import (
    BREAKING,
    NON_BREAKING,
    OpenAPIChange,
    OpenAPIDiffResult,
    diff_openapi,
)


def spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "paths": paths}


def get_op(**extra) -> dict:
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return op


def body_spec(schema: dict) -> dict:
    return spec(
        {
            "/pets": {
                "post": {
                    "requestBody": {
                        "content": {"application/json": {"schema": schema}}
                    },
                    "responses": {"201": {"description": "created"}},
                }
            }
        }
    )


def response_spec(schema: dict) -> dict:
    return spec(
        {
            "/pets": {
                "get": {
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {"application/json": {"schema": schema}},
                        }
                    }
                }
            }
        }
    )


def summary(result: OpenAPIDiffResult) -> list[tuple[str, str, str]]:
    return [(c.location, c.kind, c.severity) for c in result.changes]


class TestPathsAndMethods(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        s = spec({"/pets": {"get": get_op()}})
        result = diff_openapi(s, s)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_endpoint_is_breaking(self) -> None:
        base = spec({"/pets": {"get": get_op()}, "/owners": {"get": get_op()}})
        cand = spec({"/pets": {"get": get_op()}})
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result), [("GET /owners", "endpoint_removed", BREAKING)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_on_existing_path_is_breaking(self) -> None:
        base = spec({"/pets": {"get": get_op(), "delete": get_op()}})
        cand = spec({"/pets": {"get": get_op()}})
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result), [("DELETE /pets", "endpoint_removed", BREAKING)]
        )

    def test_added_endpoint_is_non_breaking(self) -> None:
        base = spec({"/pets": {"get": get_op()}})
        cand = spec({"/pets": {"get": get_op()}, "/owners": {"post": get_op()}})
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result), [("POST /owners", "endpoint_added", NON_BREAKING)]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_deterministically(self) -> None:
        base = spec({"/b": {"get": get_op()}, "/a": {"get": get_op()}})
        cand = spec({"/c": {"get": get_op()}})
        result = diff_openapi(base, cand)
        locations = [c.location for c in result.changes]
        self.assertEqual(locations, sorted(locations))
        self.assertEqual(result, diff_openapi(base, cand))

    def test_invalid_specs_raise(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], spec({}))
        with self.assertRaises(ValueError):
            diff_openapi({"openapi": "3.0.3"}, spec({}))
        with self.assertRaises(ValueError):
            diff_openapi(spec({}), {"paths": []})


class TestParameters(unittest.TestCase):
    def op_with(self, params: list) -> dict:
        return spec({"/pets": {"get": get_op(parameters=params)}})

    def test_newly_required_parameter_is_breaking(self) -> None:
        base = self.op_with([])
        cand = self.op_with(
            [{"name": "limit", "in": "query", "required": True}]
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("GET /pets query:limit", "parameter_added_required", BREAKING)],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = self.op_with([])
        cand = self.op_with([{"name": "limit", "in": "query"}])
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("GET /pets query:limit", "parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_optional_parameter_made_required_is_breaking(self) -> None:
        base = self.op_with([{"name": "q", "in": "query"}])
        cand = self.op_with([{"name": "q", "in": "query", "required": True}])
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("GET /pets query:q", "parameter_made_required", BREAKING)],
        )

    def test_required_parameter_made_optional_is_non_breaking(self) -> None:
        base = self.op_with([{"name": "q", "in": "query", "required": True}])
        cand = self.op_with([{"name": "q", "in": "query"}])
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("GET /pets query:q", "parameter_made_optional", NON_BREAKING)],
        )

    def test_removed_parameter_is_breaking(self) -> None:
        base = self.op_with([{"name": "q", "in": "query"}])
        cand = self.op_with([])
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result), [("GET /pets query:q", "parameter_removed", BREAKING)]
        )

    def test_same_name_in_different_location_is_a_different_parameter(self) -> None:
        base = self.op_with([{"name": "id", "in": "path", "required": True}])
        cand = self.op_with([{"name": "id", "in": "query", "required": True}])
        kinds = [c.kind for c in diff_openapi(base, cand).changes]
        # Sorted by location: "path:id" sorts before "query:id".
        self.assertEqual(kinds, ["parameter_removed", "parameter_added_required"])

    def test_malformed_parameter_entries_are_ignored(self) -> None:
        base = self.op_with([])
        cand = self.op_with(["not-a-dict", {"in": "query"}, {"name": "x"}])
        self.assertEqual(diff_openapi(base, cand).changes, ())


class TestRequestBodySchemas(unittest.TestCase):
    def test_newly_required_field_is_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
                "required": ["age"],
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [
                (
                    "POST /pets body.age",
                    "request_field_added_required",
                    BREAKING,
                )
            ],
        )

    def test_additive_optional_field_is_non_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "nickname": {"type": "string"},
                },
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("POST /pets body.nickname", "request_field_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_request_field_is_breaking(self) -> None:
        base = body_spec(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "tag": {"type": "string"}},
            }
        )
        cand = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("POST /pets body.tag", "request_field_removed", BREAKING)],
        )

    def test_optional_field_made_required_is_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("POST /pets body.name", "request_field_made_required", BREAKING)],
        )

    def test_new_required_request_body_is_breaking(self) -> None:
        base = spec({"/pets": {"post": get_op()}})
        cand = spec(
            {
                "/pets": {
                    "post": get_op(
                        requestBody={
                            "required": True,
                            "content": {
                                "application/json": {
                                    "schema": {"type": "object"}
                                }
                            },
                        }
                    )
                }
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("POST /pets body", "request_field_added_required", BREAKING)],
        )

    def test_enum_value_removed_is_breaking_and_added_is_not(self) -> None:
        base = body_spec(
            {"type": "object", "properties": {"kind": {"enum": ["cat", "dog"]}}}
        )
        cand = body_spec(
            {"type": "object", "properties": {"kind": {"enum": ["cat", "bird"]}}}
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [
                ("POST /pets body.kind", "enum_value_added", NON_BREAKING),
                ("POST /pets body.kind", "enum_value_removed", BREAKING),
            ],
        )

    def test_nested_object_field_removed_is_breaking(self) -> None:
        base = body_spec(
            {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {
                            "zip": {"type": "string"},
                            "city": {"type": "string"},
                        },
                    }
                },
            }
        )
        cand = body_spec(
            {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    }
                },
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("POST /pets body.address.zip", "request_field_removed", BREAKING)],
        )

    def test_nested_array_item_required_field_is_breaking(self) -> None:
        base = body_spec(
            {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"id": {"type": "string"}}},
                    }
                },
            }
        )
        cand = body_spec(
            {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                            "required": ["id"],
                        },
                    }
                },
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("POST /pets body.tags[].id", "request_field_made_required", BREAKING)],
        )


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self) -> None:
        base = spec(
            {
                "/pets": {
                    "get": {
                        "responses": {
                            "200": {"description": "ok"},
                            "404": {"description": "missing"},
                        }
                    }
                }
            }
        )
        cand = spec(
            {"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("GET /pets response 404", "response_removed", BREAKING)],
        )

    def test_added_status_code_is_non_breaking(self) -> None:
        base = spec({"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec(
            {
                "/pets": {
                    "get": {
                        "responses": {
                            "200": {"description": "ok"},
                            "500": {"description": "boom"},
                        }
                    }
                }
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("GET /pets response 500", "response_added", NON_BREAKING)],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        base = response_spec(
            {
                "type": "object",
                "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
            }
        )
        cand = response_spec(
            {"type": "object", "properties": {"id": {"type": "string"}}}
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [("GET /pets response 200.name", "response_property_removed", BREAKING)],
        )

    def test_added_response_property_is_non_breaking(self) -> None:
        base = response_spec({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = response_spec(
            {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "color": {"type": "string"},
                },
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [
                (
                    "GET /pets response 200.color",
                    "response_property_added",
                    NON_BREAKING,
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_nested_response_property_removed_is_breaking(self) -> None:
        base = response_spec(
            {
                "type": "object",
                "properties": {
                    "owner": {
                        "type": "object",
                        "properties": {
                            "email": {"type": "string"},
                            "name": {"type": "string"},
                        },
                    }
                },
            }
        )
        cand = response_spec(
            {
                "type": "object",
                "properties": {
                    "owner": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                    }
                },
            }
        )
        result = diff_openapi(base, cand)
        self.assertEqual(
            summary(result),
            [
                (
                    "GET /pets response 200.owner.email",
                    "response_property_removed",
                    BREAKING,
                )
            ],
        )


class TestResultShape(unittest.TestCase):
    def test_result_exposes_breaking_subset(self) -> None:
        base = spec({"/a": {"get": get_op()}, "/b": {"get": get_op()}})
        cand = spec({"/a": {"get": get_op()}, "/c": {"get": get_op()}})
        result = diff_openapi(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            [c.location for c in result.breaking_changes], ["GET /b"]
        )
        self.assertIsInstance(result.changes[0], OpenAPIChange)


if __name__ == "__main__":
    unittest.main()
