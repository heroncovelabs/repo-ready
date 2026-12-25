import copy
import unittest

from repo_ready.openapi_diff_d25o2_138 import Change, diff_openapi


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
                                        "role": {"type": "string", "enum": ["admin", "member"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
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
                        "email": {"type": "string"},
                        "manager": {"$ref": "#/components/schemas/User"},
                    },
                }
            }
        },
    }


def _post_body(spec: dict) -> dict:
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(result) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestOpenApiDiff(unittest.TestCase):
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
            _kinds(result),
            [
                ("/users", "post", "", "operation_removed", True),
                ("/users/{id}", "", "", "path_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_method_are_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/teams", "", "", "path_added", False),
                ("/users/{id}", "get", "", "operation_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["responses"] = {"200": {"description": "ok"}}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "responses.200", "response_added", False),
                ("/users", "post", "responses.201", "response_removed", True),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _base()
        parameters = candidate["paths"]["/users"]["get"]["parameters"]
        parameters[0]["required"] = True
        parameters.append({"name": "X-Tenant", "in": "header", "required": True})
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameters.header.X-Tenant", "required_parameter_added", True),
                ("/users", "get", "parameters.query.limit", "parameter_became_required", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_added_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.q", "optional_parameter_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_removed", True)],
        )

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        candidate = _base()
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody.application/json.nickname", "property_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _base()
        body = _post_body(candidate)
        body["properties"]["age"] = {"type": "integer"}
        body["required"] = ["name", "age", "role"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody.application/json.age", "required_property_added", True),
                ("/users", "post", "requestBody.application/json.role", "property_became_required", True),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody", "request_body_became_required", True)],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _base()
        _post_body(narrowed)["properties"]["role"]["enum"] = ["member"]
        self.assertEqual(
            _kinds(diff_openapi(_base(), narrowed)),
            [("/users", "post", "requestBody.application/json.role", "enum_narrowed", True)],
        )

        widened = _base()
        _post_body(widened)["properties"]["role"]["enum"] = ["admin", "member", "guest"]
        result = diff_openapi(_base(), widened)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody.application/json.role", "enum_widened", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_nested_request_schema_diff(self) -> None:
        candidate = _base()
        address = _post_body(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody.application/json.address.city", "type_changed", True),
                ("/users", "post", "requestBody.application/json.address.zip", "required_property_added", True),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self) -> None:
        candidate = _base()
        user = candidate["components"]["schemas"]["User"]
        del user["properties"]["email"]
        user["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        prefix = "responses.200.application/json[]"
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", f"{prefix}.avatar", "property_added", False),
                ("/users", "get", f"{prefix}.email", "property_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(_base(), candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = diff_openapi(_base(), reordered)
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], Change)

    def test_unresolved_ref_raises(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"] = [
            {"$ref": "#/components/parameters/Missing"}
        ]
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
