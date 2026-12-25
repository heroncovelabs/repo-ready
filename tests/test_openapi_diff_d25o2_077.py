import copy
import unittest

from repo_ready.openapi_diff_d25o2_077 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/User"},
                                }
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "role": {"type": "string", "enum": ["admin", "member"]},
                                    "address": {
                                        "type": "object",
                                        "properties": {
                                            "city": {"type": "string"},
                                            "zip": {"type": "string"},
                                        },
                                    },
                                },
                            }
                        }
                    },
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _post_body(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(result):
    return [(change.severity, change.kind, change.location) for change in result.changes]


class TestIdenticalSpecs(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(result.changes, (
            ApiChange(BREAKING, "path_removed", "/health", None, "", "path /health was removed"),
        ))
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [(BREAKING, "operation_removed", "")])
        self.assertEqual(result.changes[0].method, "delete")

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [(BREAKING, "response_removed", "response 400")])

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [(BREAKING, "property_removed", "response 200 application/json body[].email")],
        )

    def test_removed_request_property_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del _post_body(candidate)["properties"]["role"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [(NON_BREAKING, "property_removed", "request application/json body.role")],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [(BREAKING, "required_parameter_added", "parameter header.tenant")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [(BREAKING, "parameter_became_required", "parameter query.limit")]
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [(NON_BREAKING, "optional_parameter_added", "parameter query.sort")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["parameters"] = [
            {"$ref": "#/components/parameters/Probe"}
        ]
        candidate["components"]["parameters"] = {
            "Probe": {"name": "probe", "in": "query", "required": True}
        }
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [(BREAKING, "required_parameter_added", "parameter query.probe")]
        )


class TestRequestSchemaFields(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [(NON_BREAKING, "optional_property_added", "request application/json body.nickname")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_response_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["age"] = {"type": "integer"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [(NON_BREAKING, "optional_property_added", "response 200 application/json body[].age")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = _post_body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [(BREAKING, "required_property_added", "request application/json body.email")],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        _post_body(candidate)["required"].append("role")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [(BREAKING, "property_became_required", "request application/json body.role")],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = copy.deepcopy(BASE)
        _post_body(narrowed)["properties"]["role"]["enum"] = ["admin"]
        result = diff_openapi(BASE, narrowed)
        self.assertEqual(
            _kinds(result), [(BREAKING, "enum_narrowed", "request application/json body.role")]
        )
        self.assertIn('"member"', result.changes[0].message)

        widened = copy.deepcopy(BASE)
        _post_body(widened)["properties"]["role"]["enum"].append("guest")
        result = diff_openapi(BASE, widened)
        self.assertEqual(
            _kinds(result), [(NON_BREAKING, "enum_widened", "request application/json body.role")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_changed_type_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        _post_body(candidate)["properties"]["name"]["type"] = "integer"
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [(BREAKING, "type_changed", "request application/json body.name")]
        )


class TestNestedSchemaDiffs(unittest.TestCase):
    def test_nested_request_field_changes(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = _post_body(candidate)["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country", "city"]
        address["properties"]["zip"]["enum"] = ["00000"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [
            (BREAKING, "property_became_required", "request application/json body.address.city"),
            (BREAKING, "required_property_added", "request application/json body.address.country"),
            (BREAKING, "enum_narrowed", "request application/json body.address.zip"),
        ])

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [
            (BREAKING, "property_removed", "response 200 application/json body[].profile.avatar"),
            (NON_BREAKING, "optional_property_added",
             "response 200 application/json body[].profile.website"),
        ])
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = _spec(
            {"/tree": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Node"}}}}}}}},
            components={"schemas": {"Node": {
                "type": "object",
                "properties": {"children": {"type": "array",
                                            "items": {"$ref": "#/components/schemas/Node"}}},
            }}},
        )
        result = diff_openapi(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_added_endpoints_and_responses_are_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/orders"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [
            (NON_BREAKING, "response_added", "response 503"),
            (NON_BREAKING, "operation_added", ""),
            (NON_BREAKING, "path_added", ""),
        ])
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_deterministically(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(change.path, change.method, change.kind) for change in result.changes],
            [
                ("/health", None, "path_removed"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "optional_property_added"),
                ("/users/{id}", "delete", "operation_removed"),
            ],
        )
        self.assertEqual(diff_openapi(BASE, candidate), result)
        self.assertEqual(len(result.breaking), 3)
        self.assertEqual(len(result.non_breaking), 1)
        self.assertTrue(result.to_dict()["has_breaking_changes"])

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


if __name__ == "__main__":
    unittest.main()
