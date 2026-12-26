import copy
import unittest

from repo_ready.openapi_diff_d26o7c_050 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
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
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {"type": "string", "enum": ["admin", "user"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "profile": {
                            "type": "object",
                            "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result) -> list[tuple[str, str, str]]:
    return [(change.kind, change.method or "", change.location) for change in result.changes]


class CompareOpenApiTest(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = compare_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_endpoint_and_operation_are_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]
        result = compare_openapi(_base(), candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.path, c.method) for c in result.changes],
            [
                (BREAKING, "endpoint_removed", "/health", None),
                (BREAKING, "operation_removed", "/users", "post"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = compare_openapi(_base(), candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.location) for c in result.changes],
            [
                (BREAKING, "response_status_removed", "responses.400"),
                (NON_BREAKING, "response_status_added", "responses.409"),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _base()
        get = candidate["paths"]["/users"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        result = compare_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_parameter_added", "get", "parameters.header.X-Tenant"),
                ("required_parameter_added", "get", "parameters.query.limit"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"].append("role")
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        result = compare_openapi(_base(), candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.location) for c in result.changes],
            [
                (BREAKING, "required_request_field_added", "requestBody.application/json.age"),
                (BREAKING, "required_request_field_added", "requestBody.application/json.role"),
            ],
        )

    def test_additive_optional_fields_are_non_breaking(self) -> None:
        candidate = _base()
        post = candidate["paths"]["/users"]["post"]
        schema = post["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = compare_openapi(_base(), candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.path, c.location) for c in result.changes],
            [
                (NON_BREAKING, "endpoint_added", "/teams", ""),
                (NON_BREAKING, "optional_parameter_added", "/users", "parameters.query.offset"),
                (
                    NON_BREAKING, "response_property_added", "/users",
                    "responses.200.application/json[].created",
                ),
                (
                    NON_BREAKING, "optional_request_field_added", "/users",
                    "requestBody.application/json.nickname",
                ),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        candidate = _base()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["user", "guest"]
        result = compare_openapi(_base(), candidate)
        self.assertEqual(
            [(c.severity, c.kind) for c in result.changes],
            [(BREAKING, "enum_narrowed"), (NON_BREAKING, "enum_widened")],
        )
        self.assertIn("'admin'", result.changes[0].message)

    def test_nested_schema_diffs_are_reported_with_their_location(self) -> None:
        candidate = _base()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["city"]
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["phone"]
        result = compare_openapi(_base(), candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.location) for c in result.changes],
            [
                (BREAKING, "response_property_removed", "responses.200.application/json[].profile.phone"),
                (BREAKING, "required_request_field_added", "requestBody.application/json.address.city"),
                (NON_BREAKING, "optional_request_field_added", "requestBody.application/json.address.zip"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_records_are_sorted_and_deterministic(self) -> None:
        candidate = _base()
        del candidate["paths"]["/health"]
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        first = compare_openapi(_base(), candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = compare_openapi(_base(), reordered)
        self.assertEqual(first, second)
        keys = [(c.path, c.method or "", c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))

    def test_recursive_schema_refs_terminate(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        result = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())

    def test_non_mapping_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], _base())


if __name__ == "__main__":
    unittest.main()
