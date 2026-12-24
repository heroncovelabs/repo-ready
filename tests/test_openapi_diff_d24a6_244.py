import copy
import unittest

from repo_ready.openapi_diff_d24a6_244 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def _document() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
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
                                            "properties": {
                                                "city": {"type": "string"},
                                            },
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "get": {"responses": {"200": {}}},
                "delete": {"responses": {"204": {}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "status": {"type": "string", "enum": ["active", "disabled"]},
                        "profile": {
                            "type": "object",
                            "properties": {
                                "email": {"type": "string"},
                                "avatar": {"type": "string"},
                            },
                        },
                    },
                }
            }
        },
    }


def _post_schema(document: dict) -> dict:
    return document["paths"]["/users"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]


def _kinds(result) -> list[tuple[str, str]]:
    return [(change.kind, change.severity) for change in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(_document(), _document())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertFalse(diff_openapi({}, {"openapi": "3.1.0"}).has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _document()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_document(), candidate)
        self.assertEqual(
            result.changes,
            (ApiChange("path_removed", BREAKING, "/users/{id}", "", "",
                       "path /users/{id} was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = _document()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("operation_removed", BREAKING)])
        self.assertEqual(result.changes[0].method, "delete")

    def test_removed_response_status(self) -> None:
        candidate = _document()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("response_status_removed", BREAKING)])
        self.assertEqual(result.changes[0].location, "response 400")

    def test_removed_response_property(self) -> None:
        candidate = _document()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("response_property_removed", BREAKING)])
        self.assertEqual(result.changes[0].location, "response 200 application/json: [].id")


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _document()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("required_parameter_added", BREAKING)])
        self.assertEqual(result.changes[0].location, "parameter header:X-Tenant")

    def test_optional_parameter_becoming_required(self) -> None:
        candidate = _document()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("parameter_became_required", BREAKING)])

    def test_relaxing_parameters_is_not_breaking(self) -> None:
        base = _document()
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate = _document()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(result),
            [("parameter_became_optional", NON_BREAKING),
             ("optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_parameter_refs_are_resolved(self) -> None:
        base = _document()
        candidate = _document()
        candidate["components"]["parameters"] = {
            "Tenant": {"name": "tenant", "in": "query", "required": True}
        }
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"$ref": "#/components/parameters/Tenant"}
        )
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)), [("required_parameter_added", BREAKING)]
        )


class TestRequestSchema(unittest.TestCase):
    def test_new_required_request_field(self) -> None:
        candidate = _document()
        schema = _post_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("request_required_field_added", BREAKING)])
        self.assertEqual(result.changes[0].location, "request application/json: email")

    def test_existing_request_field_becoming_required(self) -> None:
        candidate = _document()
        _post_schema(candidate)["required"].append("role")
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("request_field_became_required", BREAKING)])

    def test_request_body_becoming_required(self) -> None:
        candidate = _document()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("request_body_became_required", BREAKING)])

    def test_narrowed_request_enum(self) -> None:
        candidate = _document()
        _post_schema(candidate)["properties"]["role"]["enum"] = ["member"]
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("request_enum_narrowed", BREAKING)])
        self.assertIn("'admin'", result.changes[0].message)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _document()
        _post_schema(candidate)["properties"]["role"]["enum"].append("guest")
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("request_enum_widened", NON_BREAKING)])

    def test_type_change_is_breaking(self) -> None:
        candidate = _document()
        _post_schema(candidate)["properties"]["name"]["type"] = "integer"
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("request_type_changed", BREAKING)])


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _document()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {
            "type": "string"
        }
        result = diff_openapi(_document(), candidate)
        self.assertEqual(
            _kinds(result),
            [("response_property_added", NON_BREAKING),
             ("request_property_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_added_path_operation_and_status(self) -> None:
        candidate = _document()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["404"] = {}
        result = diff_openapi(_document(), candidate)
        self.assertEqual(
            _kinds(result),
            [("path_added", NON_BREAKING),
             ("response_status_added", NON_BREAKING),
             ("operation_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_changes(self) -> None:
        candidate = _document()
        address = _post_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        result = diff_openapi(_document(), candidate)
        self.assertEqual(
            [(change.location, change.kind) for change in result.changes],
            [
                ("request application/json: address.country", "request_property_added"),
                ("request application/json: address.zip", "request_required_field_added"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = _document()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"][
            "properties"]["avatar"]
        result = diff_openapi(_document(), candidate)
        self.assertEqual(
            result.changes,
            (ApiChange(
                "response_property_removed", BREAKING, "/users", "get",
                "response 200 application/json: [].profile.avatar",
                "response field '[].profile.avatar' was removed",
            ),),
        )

    def test_nested_response_enum_widened_is_breaking(self) -> None:
        candidate = _document()
        candidate["components"]["schemas"]["User"]["properties"]["status"]["enum"].append(
            "pending"
        )
        result = diff_openapi(_document(), candidate)
        self.assertEqual(_kinds(result), [("response_enum_widened", BREAKING)])

    def test_recursive_schema_terminates(self) -> None:
        def recursive() -> dict:
            document = _document()
            document["components"]["schemas"]["User"]["properties"]["friends"] = {
                "type": "array", "items": {"$ref": "#/components/schemas/User"},
            }
            return document

        candidate = recursive()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        result = diff_openapi(recursive(), candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(_kinds(result), [("response_property_removed", BREAKING)])


class TestDeterminism(unittest.TestCase):
    def test_order_is_independent_of_key_order(self) -> None:
        candidate = _document()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/teams"] = {"get": {"responses": {}}}
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        reversed_candidate = copy.deepcopy(candidate)
        reversed_candidate["paths"] = dict(reversed(list(candidate["paths"].items())))

        first = diff_openapi(_document(), candidate)
        second = diff_openapi(_document(), reversed_candidate)
        self.assertEqual(first, second)
        self.assertEqual(
            [(change.path, change.method, change.kind) for change in first.changes],
            [
                ("/teams", "", "path_added"),
                ("/users", "post", "request_property_added"),
                ("/users", "post", "response_status_removed"),
                ("/users/{id}", "", "path_removed"),
            ],
        )

    def test_to_dict_reports_verdict(self) -> None:
        candidate = _document()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(_document(), candidate).to_dict()
        self.assertIs(report["has_breaking_changes"], True)
        self.assertEqual(report["changes"][0]["kind"], "path_removed")


if __name__ == "__main__":
    unittest.main()
