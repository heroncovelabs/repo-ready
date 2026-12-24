import copy
import unittest

from repo_ready.openapi_diff_m23_d08 import ChangeRecord, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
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
                "required": ["id"],
                "properties": {
                    "id": {"type": "integer"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def candidate():
    return copy.deepcopy(BASE)


def post_body(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def kinds(report):
    return [(change.location, change.kind, change.breaking) for change in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(BASE, candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_and_operation_are_breaking(self) -> None:
        new = candidate()
        del new["paths"]["/health"]
        del new["paths"]["/users"]["post"]
        new["paths"]["/users"]["delete"] = {"responses": {"204": {"description": "gone"}}}
        report = diff_openapi(BASE, new)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in report.changes],
            [
                ("/health", "", "path_removed", True),
                ("/users", "DELETE", "operation_added", False),
                ("/users", "POST", "operation_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_not_breaking(self) -> None:
        new = candidate()
        new["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, new)
        self.assertEqual([(c.path, c.kind) for c in report.changes], [("/orders", "path_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        new = candidate()
        get = new["paths"]["/users"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        get["parameters"].append({"name": "sort", "in": "query"})
        report = diff_openapi(BASE, new)
        self.assertEqual(
            kinds(report),
            [
                ("parameters[header:X-Tenant]", "parameter_added", True),
                ("parameters[query:limit]", "parameter_became_required", True),
                ("parameters[query:sort]", "parameter_added", False),
            ],
        )

    def test_removed_parameter_is_breaking(self) -> None:
        new = candidate()
        new["paths"]["/users"]["get"]["parameters"] = []
        self.assertEqual(kinds(diff_openapi(BASE, new)), [("parameters[query:limit]", "parameter_removed", True)])

    def test_path_level_parameters_are_merged(self) -> None:
        new = candidate()
        new["paths"]["/health"]["parameters"] = [{"name": "region", "in": "query", "required": True}]
        report = diff_openapi(BASE, new)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.breaking) for c in report.changes],
            [("GET", "parameters[query:region]", "parameter_added", True)],
        )

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        new = candidate()
        post_body(new)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, new)
        self.assertEqual(kinds(report), [("requestBody[application/json].nickname", "field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        new = candidate()
        body = post_body(new)
        body["properties"]["team"] = {"type": "string"}
        body["required"] = ["name", "role", "team"]
        report = diff_openapi(BASE, new)
        self.assertEqual(
            kinds(report),
            [
                ("requestBody[application/json].role", "field_became_required", True),
                ("requestBody[application/json].team", "field_added", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = candidate()
        post_body(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        report = diff_openapi(BASE, narrowed)
        self.assertEqual(kinds(report), [("requestBody[application/json].role", "enum_narrowed", True)])
        self.assertIn("'guest'", report.changes[0].message)

        widened = candidate()
        post_body(widened)["properties"]["role"]["enum"].append("owner")
        self.assertEqual(
            kinds(diff_openapi(BASE, widened)), [("requestBody[application/json].role", "enum_widened", False)]
        )

    def test_nested_request_schema_diff(self) -> None:
        new = candidate()
        address = post_body(new)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["city"]["type"] = "integer"
        address["required"] = ["zip"]
        report = diff_openapi(BASE, new)
        self.assertEqual(
            kinds(report),
            [
                ("requestBody[application/json].address.city", "type_changed", True),
                ("requestBody[application/json].address.zip", "field_added", True),
            ],
        )

    def test_removed_nested_response_property_through_ref_is_breaking(self) -> None:
        new = candidate()
        user = new["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["avatar"]
        user["properties"]["created"] = {"type": "string"}
        report = diff_openapi(BASE, new)
        self.assertEqual(
            kinds(report),
            [
                ("responses[200][application/json][].created", "field_added", False),
                ("responses[200][application/json][].profile.avatar", "field_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_field_no_longer_required_is_breaking(self) -> None:
        new = candidate()
        new["components"]["schemas"]["User"]["required"] = []
        self.assertEqual(
            kinds(diff_openapi(BASE, new)),
            [("responses[200][application/json][].id", "field_became_optional", True)],
        )

    def test_response_status_codes(self) -> None:
        new = candidate()
        responses = new["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        self.assertEqual(
            kinds(diff_openapi(BASE, new)),
            [("responses[400]", "response_removed", True), ("responses[409]", "response_added", False)],
        )

    def test_request_body_changes(self) -> None:
        removed_media = candidate()
        content = removed_media["paths"]["/users"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        self.assertEqual(
            kinds(diff_openapi(BASE, removed_media)),
            [
                ("requestBody[application/json]", "media_type_removed", True),
                ("requestBody[application/xml]", "media_type_added", False),
            ],
        )

        added_body = candidate()
        added_body["paths"]["/health"]["get"]["requestBody"] = {"required": True, "content": {}}
        self.assertEqual(kinds(diff_openapi(BASE, added_body)), [("requestBody", "request_body_added", True)])

    def test_recursive_refs_terminate(self) -> None:
        base = candidate()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        new = copy.deepcopy(base)
        new["components"]["schemas"]["User"]["properties"]["email"]["type"] = "integer"
        report = diff_openapi(base, new)
        self.assertEqual(kinds(report), [("responses[200][application/json][].email", "type_changed", True)])

    def test_records_are_sorted_and_deterministic(self) -> None:
        new = candidate()
        del new["paths"]["/health"]
        post_body(new)["properties"]["nickname"] = {"type": "string"}
        new["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first, second = diff_openapi(BASE, new), diff_openapi(copy.deepcopy(BASE), copy.deepcopy(new))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_rejects_non_mapping_input(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


if __name__ == "__main__":
    unittest.main()
