import copy
import unittest

from repo_ready.openapi_diff_d24e1_195 import ApiChange, diff_openapi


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
                        },
                        "404": {"description": "missing"},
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
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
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
                            "properties": {
                                "email": {"type": "string"},
                                "nickname": {"type": "string"},
                            },
                        },
                    },
                }
            }
        },
    }


def _kinds(result) -> list[tuple]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("/users/{id}", None, "", "endpoint_removed", True)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("/users/{id}", "delete", "", "method_removed", True)]
        )

    def test_removed_status_code_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["get"]["responses"]["404"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "responses.404", "response_status_removed", True)]
        )

    def test_added_path_method_and_status_are_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["get"]["responses"]["429"] = {"description": "slow down"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", None, "", "endpoint_added", False),
                ("/users", "get", "responses.429", "response_status_added", False),
                ("/users/{id}", "patch", "", "method_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.header.X-Tenant", "required_parameter_added", True)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.limit", "required_parameter_added", True)],
        )

    def test_new_path_level_parameter_applies_to_every_operation(self) -> None:
        candidate = _base()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "path"}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in result.changes],
            [("get", "required_parameter_added"), ("delete", "required_parameter_added")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.offset", "optional_parameter_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def _request_schema(self, document: dict) -> dict:
        body = document["paths"]["/users"]["post"]["requestBody"]
        return body["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["bio"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody[application/json].bio",
                    "optional_request_field_added", False,
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = _base()
        schema = self._request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody[application/json].email",
                    "required_request_field_added", True,
                )
            ],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["required"].append("role")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [c.kind for c in result.changes], ["request_field_became_required"]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _base()
        self._request_schema(narrowed)["properties"]["role"]["enum"] = ["admin"]
        self.assertEqual(
            _kinds(diff_openapi(_base(), narrowed)),
            [("/users", "post", "requestBody[application/json].role", "enum_narrowed", True)],
        )

        widened = _base()
        self._request_schema(widened)["properties"]["role"]["enum"].append("guest")
        self.assertEqual(
            _kinds(diff_openapi(_base(), widened)),
            [("/users", "post", "requestBody[application/json].role", "enum_widened", False)],
        )

    def test_nested_required_field_is_breaking(self) -> None:
        candidate = _base()
        address = self._request_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody[application/json].address.zip",
                    "required_request_field_added", True,
                )
            ],
        )

    def test_type_change_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["name"] = {"type": "integer"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["type_changed"])
        self.assertTrue(result.has_breaking_changes)


class TestResponseSchema(unittest.TestCase):
    def test_nested_removed_property_through_ref_is_breaking(self) -> None:
        candidate = _base()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["nickname"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "responses.200[application/json][].profile.nickname",
                    "response_property_removed", True,
                )
            ],
        )

    def test_added_response_property_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["User"]["properties"]["createdAt"] = {
            "type": "string"
        }
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [("responses.200[application/json][].createdAt", "response_property_added", False)],
        )

    def test_recursive_schema_terminates(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        reordered = dict(reversed(list(candidate["paths"].items())))
        shuffled = {**candidate, "paths": reordered}

        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), shuffled)
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.kind) for c in first.changes],
            [
                ("/accounts", "endpoint_added"),
                ("/users", "required_parameter_added"),
                ("/users/{id}", "endpoint_removed"),
            ],
        )
        self.assertTrue(first.has_breaking_changes)

    def test_to_dict_reports_verdict(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]
        report = diff_openapi(_base(), candidate).to_dict()
        self.assertTrue(report["has_breaking_changes"])
        self.assertEqual(report["changes"][0]["kind"], "endpoint_removed")
        self.assertIsInstance(diff_openapi(_base(), candidate).changes[0], ApiChange)


class TestValidation(unittest.TestCase):
    def test_non_mapping_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base())

    def test_remote_ref_is_rejected(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["User"] = {"$ref": "other.yaml#/User"}
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
