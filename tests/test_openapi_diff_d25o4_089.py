import copy
import dataclasses
import unittest

from repo_ready.openapi_diff_d25o4_089 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    ApiChange,
    diff_openapi,
)

JSON = "application/json"


def base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                        {
                            "name": "sort",
                            "in": "query",
                            "schema": {"type": "string", "enum": ["asc", "desc"]},
                        },
                    ],
                    "responses": {
                        "200": {
                            "content": {
                                JSON: {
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
                            JSON: {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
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
                        "email": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {
                                "bio": {"type": "string"},
                                "role": {"type": "string", "enum": ["admin", "member"]},
                            },
                        },
                    },
                }
            }
        },
    }


def kinds(diff) -> list:
    return [(change.kind, change.method, change.location) for change in diff.changes]


class TestApiChange(unittest.TestCase):
    def test_is_frozen(self) -> None:
        change = ApiChange("path_added", False, "/a", None, "", "added")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change.kind = "path_removed"  # type: ignore[misc]

    def test_breaking_kinds_are_known(self) -> None:
        self.assertLessEqual(BREAKING_KINDS, set(CHANGE_KINDS))


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        diff = diff_openapi(base_spec(), base_spec())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], base_spec())  # type: ignore[arg-type]


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("path_removed", None, "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("operation_removed", "delete", "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("response_status_removed", "post", "response 400")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_property(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [("response_property_removed", "get", f"response 200 {JSON} body[].email")],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("parameter_required", "get", "parameter header tenant")])
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_made_required(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("parameter_required", "get", "parameter query limit")])

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("parameter_added", "get", "parameter query q")])
        self.assertFalse(diff.has_breaking_changes)

    def test_path_level_parameter_applies_to_each_operation(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [
                ("parameter_required", "get", "parameter query version"),
                ("parameter_required", "delete", "parameter query version"),
            ],
        )

    def test_narrowed_parameter_enum(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("enum_narrowed", "get", "parameter query sort")])
        self.assertTrue(diff.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_changes_are_not_breaking(self) -> None:
        candidate = base_spec()
        paths = candidate["paths"]
        paths["/health"] = {"get": {"responses": {"200": {}}}}
        paths["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        paths["/users"]["post"]["responses"]["409"] = {}
        body = paths["/users"]["post"]["requestBody"]["content"][JSON]["schema"]
        body["properties"]["nickname"] = {"type": "string"}
        user = candidate["components"]["schemas"]["User"]
        user["properties"]["created_at"] = {"type": "string"}
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [
                ("path_added", None, ""),
                ("response_property_added", "get", f"response 200 {JSON} body[].created_at"),
                ("request_field_added", "post", f"request {JSON} body.nickname"),
                ("response_status_added", "post", "response 409"),
                ("operation_added", "patch", ""),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.breaking_changes, ())

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"].append("random")
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(diff), [("enum_widened", "get", "parameter query sort")])
        self.assertFalse(diff.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def body(self, spec: dict) -> dict:
        return spec["paths"]["/users"]["post"]["requestBody"]["content"][JSON]["schema"]

    def test_nested_request_field_newly_required(self) -> None:
        candidate = base_spec()
        self.body(candidate)["properties"]["address"]["required"] = ["zip"]
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(diff), [("request_field_required", "post", f"request {JSON} body.address.zip")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_new_required_request_field(self) -> None:
        candidate = base_spec()
        body = self.body(candidate)
        body["properties"]["age"] = {"type": "integer"}
        body["required"].append("age")
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(diff), [("request_field_required", "post", f"request {JSON} body.age")]
        )

    def test_nested_optional_field_is_not_breaking(self) -> None:
        candidate = base_spec()
        self.body(candidate)["properties"]["address"]["properties"]["country"] = {}
        diff = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(diff), [("request_field_added", "post", f"request {JSON} body.address.country")]
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_nested_response_enum_and_property_through_ref(self) -> None:
        candidate = base_spec()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        profile["properties"]["role"]["enum"] = ["member"]
        del profile["properties"]["bio"]
        diff = diff_openapi(base_spec(), candidate)
        where = f"response 200 {JSON} body[].profile"
        self.assertEqual(
            kinds(diff),
            [
                ("response_property_removed", "get", f"{where}.bio"),
                ("enum_narrowed", "get", f"{where}.role"),
            ],
        )
        self.assertTrue(all(change.breaking for change in diff.changes))

    def test_recursive_schema_terminates(self) -> None:
        base = base_spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            kinds(diff),
            [("response_property_removed", "get", f"response 200 {JSON} body[].email")],
        )


class TestDeterminism(unittest.TestCase):
    def test_sorted_and_independent_of_key_order(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/admin"] = {"get": {"responses": {"200": {}}}}
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        reordered = dict(reversed(list(candidate["paths"].items())))
        first = diff_openapi(base_spec(), candidate)
        second = diff_openapi(base_spec(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(first),
            [
                ("path_added", None, ""),
                ("response_status_removed", "post", "response 400"),
                ("path_removed", None, ""),
            ],
        )
        report = first.to_dict()
        self.assertTrue(report["has_breaking_changes"])
        self.assertEqual(len(report["changes"]), 3)


if __name__ == "__main__":
    unittest.main()
