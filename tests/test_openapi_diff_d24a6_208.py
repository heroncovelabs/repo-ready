import copy
import unittest

from repo_ready.openapi_diff_d24a6_208 import CHANGE_KINDS, Change, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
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
                                        "status": {"type": "string", "enum": ["available", "sold"]},
                                        "owner": {
                                            "type": "object",
                                            "properties": {"email": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/pets/{petId}": {
                "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}],
                "get": {"responses": {"200": {"$ref": "#/components/responses/PetResponse"}}},
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "tag": {
                            "type": "object",
                            "properties": {"label": {"type": "string"}, "color": {"type": "string"}},
                        },
                    },
                }
            },
            "responses": {
                "PetResponse": {
                    "description": "a pet",
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}},
                }
            },
        },
    }


def _kinds(result) -> list:
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_specs_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/pets/{petId}"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/pets/{petId}", "", "", "path_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_is_not(self) -> None:
        del self.candidate["paths"]["/pets/{petId}"]["delete"]
        self.candidate["paths"]["/pets/{petId}"]["put"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.method, c.kind, c.breaking) for c in result.changes],
            [("DELETE", "operation_removed", True), ("PUT", "operation_added", False)],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/pets"]["post"]["responses"]
        del responses["201"]
        responses["202"] = {"description": "accepted"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [("responses 201", "response_removed", True), ("responses 202", "response_added", False)],
        )

    def test_newly_required_parameter_is_breaking(self) -> None:
        params = self.candidate["paths"]["/pets"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Trace", "in": "header", "required": True, "schema": {"type": "string"}})
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("parameter header:X-Trace", "parameter_added_required", True),
                ("parameter query:limit", "parameter_became_required", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_additive_optional_parameter_is_not_breaking(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/pets", "GET", "parameter query:offset", "parameter_added_optional")])
        self.assertFalse(result.has_breaking_changes)

    def test_operation_parameter_overrides_path_level_parameter(self) -> None:
        self.candidate["paths"]["/pets/{petId}"]["delete"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), [("/pets/{petId}", "DELETE", "parameter path:petId#", "request_type_changed")]
        )

    def test_newly_required_request_field_is_breaking(self) -> None:
        schema = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"].append("status")
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in result.changes],
            [
                ("requestBody application/json#/properties/age", "request_property_added_required"),
                ("requestBody application/json#/properties/status", "request_property_became_required"),
            ],
        )
        self.assertTrue(all(c.breaking for c in result.changes))

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        schema = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/pets", "POST", "requestBody application/json#/properties/nickname", "request_property_added_optional")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        props = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]
        props["status"]["enum"] = ["available"]
        narrowed = diff_openapi(self.base, self.candidate)
        self.assertEqual([c.kind for c in narrowed.changes], ["request_enum_narrowed"])
        self.assertIn('"sold"', narrowed.changes[0].detail)
        self.assertTrue(narrowed.has_breaking_changes)

        props["status"]["enum"] = ["available", "sold", "pending"]
        widened = diff_openapi(self.base, self.candidate)
        self.assertEqual([c.kind for c in widened.changes], ["request_enum_widened"])
        self.assertFalse(widened.has_breaking_changes)

    def test_nested_request_schema_diff(self) -> None:
        owner = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/pets",
                    "POST",
                    "requestBody application/json#/properties/owner/properties/phone",
                    "request_property_added_required",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_removed_response_property_through_refs_is_breaking(self) -> None:
        tag = self.candidate["components"]["schemas"]["Pet"]["properties"]["tag"]
        del tag["properties"]["color"]
        tag["properties"]["shade"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes],
            [
                (
                    "/pets",
                    "GET",
                    "responses 200 application/json#/items/properties/tag/properties/color",
                    "response_property_removed",
                    True,
                ),
                (
                    "/pets",
                    "GET",
                    "responses 200 application/json#/items/properties/tag/properties/shade",
                    "response_property_added",
                    False,
                ),
                (
                    "/pets/{petId}",
                    "GET",
                    "responses 200 application/json#/properties/tag/properties/color",
                    "response_property_removed",
                    True,
                ),
                (
                    "/pets/{petId}",
                    "GET",
                    "responses 200 application/json#/properties/tag/properties/shade",
                    "response_property_added",
                    False,
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_response_enum_widening_is_breaking(self) -> None:
        self.base["components"]["schemas"]["Pet"]["properties"]["id"]["enum"] = ["a"]
        self.candidate["components"]["schemas"]["Pet"]["properties"]["id"]["enum"] = ["a", "b"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual({c.kind for c in result.changes}, {"response_enum_widened"})
        self.assertTrue(result.has_breaking_changes)

    def test_request_body_and_media_type_changes(self) -> None:
        body = self.candidate["paths"]["/pets"]["post"]["requestBody"]
        body["content"]["application/xml"] = body["content"].pop("application/json")
        self.candidate["paths"]["/pets/{petId}"]["delete"]["requestBody"] = {
            "content": {"application/json": {"schema": {"type": "object"}}}
        }
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("POST", "requestBody application/json", "media_type_removed", True),
                ("POST", "requestBody application/xml", "media_type_added", False),
                ("DELETE", "requestBody", "request_body_added_optional", False),
            ],
        )

    def test_recursive_schema_refs_terminate(self) -> None:
        for spec in (self.base, self.candidate):
            spec["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        self.candidate["components"]["schemas"]["Pet"]["properties"]["name"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual({c.kind for c in result.changes}, {"response_property_added"})
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/pets/{petId}"]
        self.candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/owners", "/pets", "/pets/{petId}"])
        for change in first.changes:
            self.assertIsInstance(change, Change)
            self.assertEqual(change.breaking, CHANGE_KINDS[change.kind])


if __name__ == "__main__":
    unittest.main()
