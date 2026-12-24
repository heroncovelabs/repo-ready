import copy
import unittest

from repo_ready.openapi_diff_d24a6_283 import BREAKING, NON_BREAKING, diff_openapi


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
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
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result) -> list:
    return [(change.kind, change.severity) for change in result.changes]


class DiffOpenApiTest(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.severity) for c in result.changes],
            [
                ("/users", "post", "endpoint_removed", BREAKING),
                ("/users/{id}", "delete", "endpoint_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking_and_added_is_not(self) -> None:
        candidate = _base()
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("response[400]", "response_status_removed", BREAKING),
                ("response[409]", "response_status_added", NON_BREAKING),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _base()
        parameters = candidate["paths"]["/users"]["get"]["parameters"]
        parameters[0]["required"] = True
        parameters.append({"name": "X-Tenant", "in": "header", "required": True})
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("parameter[header:X-Tenant]", "required_parameter_added", BREAKING),
                ("parameter[query:limit]", "required_parameter_added", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_additive_optional_fields_are_non_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        body = candidate["paths"]["/users"]["post"]["requestBody"]
        body["content"]["application/json"]["schema"]["properties"]["nickname"] = {
            "type": "string"
        }
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("optional_parameter_added", NON_BREAKING),
                ("response_property_added", NON_BREAKING),
                ("request_field_added", NON_BREAKING),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [("request.body[application/json].email", "request_field_required", BREAKING)],
        )

    def test_nested_schema_diffs(self) -> None:
        candidate = _base()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        user = candidate["components"]["schemas"]["User"]["properties"]
        del user["profile"]["properties"]["bio"]
        user["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(_base(), candidate)
        items = "response[200].body[application/json][]"
        self.assertEqual(
            [(c.method, c.location, c.kind, c.severity) for c in result.changes],
            [
                ("get", f"{items}.profile.bio", "response_property_removed", BREAKING),
                ("get", f"{items}.role", "enum_narrowed", BREAKING),
                ("get", f"{items}.role", "enum_widened", NON_BREAKING),
                (
                    "post",
                    "request.body[application/json].address.zip",
                    "request_field_required",
                    BREAKING,
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_type_change_is_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["User"]["properties"]["id"] = {"type": "integer"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("type_changed", BREAKING)])

    def test_recursive_schema_terminates(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(_kinds(result), [("response_property_added", NON_BREAKING)])

    def test_output_is_deterministic_and_serializable(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(copy.deepcopy(_base()), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        payload = first.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(
            [change["path"] for change in payload["changes"]], ["/teams", "/users/{id}"]
        )

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base())


if __name__ == "__main__":
    unittest.main()
