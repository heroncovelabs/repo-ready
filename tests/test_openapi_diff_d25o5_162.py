import copy
import unittest

from repo_ready.openapi_diff_d25o5_162 import BREAKING_KINDS, ApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "required": False, "schema": {"type": "integer"}},
                    ],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                                }
                            },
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
                                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        },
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
                        "id": {"type": "string"},
                        "email": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"nickname": {"type": "string"}, "avatar": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(changes: tuple[ApiChange, ...]) -> list[tuple[str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind) for c in changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_and_operation_are_breaking(self) -> None:
        del self.candidate["paths"]["/health"]
        del self.candidate["paths"]["/users"]["post"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report.changes),
            [
                ("/health", "", "", "path_removed"),
                ("/users", "post", "", "operation_removed"),
            ],
        )
        self.assertTrue(all(change.breaking for change in report.changes))
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_operation_are_not_breaking(self) -> None:
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.candidate["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report.changes),
            [
                ("/health", "head", "", "operation_added"),
                ("/teams", "", "", "path_added"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking_added_is_not(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("responses.400", "response_removed", True),
                ("responses.409", "response_added", False),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        parameters = self.candidate["paths"]["/users"]["get"]["parameters"]
        parameters[0]["required"] = True
        parameters.append({"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}})
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("parameters.header.X-Tenant", "parameter_added_required", True),
                ("parameters.query.limit", "parameter_became_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_added_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query", "schema": {"type": "string"}}
        )
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report.changes), [("/users", "get", "parameters.query.cursor", "parameter_added_optional")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_is_merged_into_operations(self) -> None:
        self.candidate["paths"]["/health"]["parameters"] = [
            {"name": "region", "in": "query", "required": True, "schema": {"type": "string"}}
        ]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report.changes), [("/health", "get", "parameters.query.region", "parameter_added_required")])

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report.changes),
            [("/users", "post", "requestBody.application/json.properties.nickname", "property_added_optional")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["team"] = {"type": "string"}
        schema["required"] = ["name", "role", "team"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("requestBody.application/json.properties.role", "property_became_required", True),
                ("requestBody.application/json.properties.team", "property_added_required", True),
            ],
        )

    def test_narrowed_enum_is_breaking_widened_is_not(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in report.changes],
            [("enum_narrowed", True), ("enum_widened", False)],
        )
        self.assertIn('"guest"', report.changes[0].message)

    def test_nested_request_schema_diff(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in report.changes],
            [
                ("requestBody.application/json.properties.address.properties.city", "type_changed"),
                ("requestBody.application/json.properties.address.properties.zip", "property_added_required"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_nested_response_property_through_ref_is_breaking(self) -> None:
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["avatar"]
        user["properties"]["createdAt"] = {"type": "string"}
        report = diff_openapi(self.base, self.candidate)
        prefix = "responses.200.application/json.items.properties."
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                (prefix + "createdAt", "property_added", False),
                (prefix + "profile.properties.avatar", "property_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_and_media_type_changes(self) -> None:
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]
        body["content"]["application/xml"] = body["content"].pop("application/json")
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("requestBody.application/json", "media_type_removed", True),
                ("requestBody.application/xml", "media_type_added", False),
            ],
        )

    def test_recursive_refs_terminate(self) -> None:
        node = {"type": "object", "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}
        spec = {
            "paths": {"/tree": {"get": {"responses": {"200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}}}}},
            "components": {"schemas": {"Node": node}},
        }
        changed = copy.deepcopy(spec)
        changed["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = diff_openapi(spec, changed)
        self.assertIn("property_added", [c.kind for c in report.changes])
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/a"] = {"get": {"responses": {}}}
        first = diff_openapi(self.base, self.candidate)
        reordered = dict(reversed(list(self.candidate["paths"].items())))
        second = diff_openapi(self.base, {**self.candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            _kinds(first.changes),
            [
                ("/a", "", "", "path_added"),
                ("/health", "", "", "path_removed"),
                ("/users", "get", "parameters.query.limit", "parameter_became_required"),
                ("/users", "post", "responses.400", "response_removed"),
            ],
        )
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(len(first.breaking_changes), 3)

    def test_breaking_flag_matches_kind_catalog(self) -> None:
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/teams"] = {}
        for change in diff_openapi(self.base, self.candidate).changes:
            self.assertEqual(change.breaking, change.kind in BREAKING_KINDS)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)


if __name__ == "__main__":
    unittest.main()
