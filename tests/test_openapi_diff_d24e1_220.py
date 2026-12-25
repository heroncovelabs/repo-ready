import copy
import unittest

from repo_ready.openapi_diff_d24e1_220 import Change, DiffResult, diff_openapi


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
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
                                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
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
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _post_schema(document: dict) -> dict:
    return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(result: DiffResult) -> list[tuple[str, bool, str]]:
    return [(change.kind, change.breaking, change.location) for change in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["get"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("method_removed", True, ""), ("path_removed", True, "")],
        )
        self.assertEqual(result.changes[0].method, "get")
        self.assertIsNone(result.changes[1].method)
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_method_are_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("path_added", False, ""), ("method_added", False, "")])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("response_status_removed", True, "response[400]"),
                ("response_status_added", False, "response[409]"),
            ],
        )

    def test_newly_required_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}},
            {"name": "tenant", "in": "header", "required": True},
            {"name": "cursor", "in": "query"},
        ]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("parameter_added", True, "parameter[header:tenant]"),
                ("parameter_added", False, "parameter[query:cursor]"),
                ("parameter_became_required", True, "parameter[query:limit]"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        schema = _post_schema(candidate)
        schema["required"] = ["name", "role", "team"]
        schema["properties"]["team"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("property_became_required", True, "request[application/json].role"),
                ("property_added", True, "request[application/json].team"),
            ],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _base()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        user = candidate["components"]["schemas"]["User"]
        user["properties"]["created_at"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("property_added", False, "response[200][application/json][].created_at"),
                ("property_added", False, "request[application/json].nickname"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_request_enum_is_not(self) -> None:
        narrowed = _base()
        _post_schema(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(_base(), narrowed)
        self.assertEqual(_kinds(result), [("enum_narrowed", True, "request[application/json].role")])

        widened = _base()
        _post_schema(widened)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(_base(), widened)
        self.assertEqual(_kinds(result), [("enum_widened", False, "request[application/json].role")])

    def test_nested_schema_diffs(self) -> None:
        candidate = _base()
        address = _post_schema(candidate)["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["city"] = {"type": "integer"}
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["phone"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("property_removed", True, "response[200][application/json][].profile.phone"),
                ("type_changed", True, "request[application/json].address.city"),
                ("property_added", True, "request[application/json].address.zip"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_request_property_is_not_breaking(self) -> None:
        candidate = _base()
        del _post_schema(candidate)["properties"]["address"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("property_removed", False, "request[application/json].address")])

    def test_changes_are_sorted_deterministically(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {"get": {}}
        _post_schema(candidate)["properties"]["zeta"] = {"type": "string"}
        _post_schema(candidate)["properties"]["alpha"] = {"type": "string"}
        del candidate["paths"]["/users"]["get"]
        first = diff_openapi(_base(), candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(_base(), reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            [(change.path, change.method, change.location) for change in first.changes],
            [
                ("/a", None, ""),
                ("/users", "get", ""),
                ("/users", "post", "request[application/json].alpha"),
                ("/users", "post", "request[application/json].zeta"),
                ("/users/{id}", None, ""),
            ],
        )

    def test_to_dict_includes_gate_verdict(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(_base(), candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(diff_openapi(_base(), candidate).changes[0], Change)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base())


if __name__ == "__main__":
    unittest.main()
