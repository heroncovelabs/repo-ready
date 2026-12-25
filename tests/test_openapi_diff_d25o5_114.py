import copy
import unittest

from repo_ready.openapi_diff_d25o5_114 import ApiChange, OpenApiDiffReport, diff_openapi

JSON = "application/json"
USER_BODY = f"requestBody/content/{JSON}/schema"
USER_200 = f"responses/200/content/{JSON}/schema"

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Users", "version": "1.0.0"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                ],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {JSON: {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}}},
                    },
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {
                        JSON: {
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
                            },
                        },
                    },
                },
                "responses": {
                    "200": {
                        "description": "created",
                        "content": {JSON: {"schema": {"$ref": "#/components/schemas/User"}}},
                    },
                    "400": {"description": "bad request"},
                },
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
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            },
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _post_body(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"][JSON]["schema"]


def _records(report):
    return [(c.kind, c.method, c.location, c.breaking) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            report.changes,
            (ApiChange("path_removed", "/users/{id}", "", "", True, "/users/{id} was removed"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_one_is_not(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("operation_removed", "post", "", True), ("operation_added", "get", "", False)],
        )
        self.assertEqual(report.changes[0].message, "POST /users was removed")

    def test_removed_response_status_is_breaking_and_added_one_is_not(self):
        candidate = _candidate()
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["201"] = {"description": "created"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("response_added", "post", "responses/201", False), ("response_removed", "post", "responses/400", True)],
        )

    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("required_parameter_added", "get", "parameters/header/tenant", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("parameter_became_required", "get", "parameters/query/limit", True)])

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("optional_parameter_added", "get", "parameters/query/offset", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_removal_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["parameters"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("parameter_removed", "delete", "parameters/path/id", True)])

    def test_newly_required_request_field_is_breaking(self):
        candidate = _candidate()
        _post_body(candidate)["required"].append("role")
        _post_body(candidate)["properties"]["email"] = {"type": "string"}
        _post_body(candidate)["required"].append("email")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("required_property_added", "post", f"{USER_BODY}/properties/email", True),
                ("property_became_required", "post", f"{USER_BODY}/properties/role", True),
            ],
        )

    def test_additive_optional_fields_are_not_breaking(self):
        candidate = _candidate()
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created_at"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("property_added", "get", f"{USER_200}/items/properties/created_at", False),
                ("property_added", "post", f"{USER_BODY}/properties/nickname", False),
                ("property_added", "post", f"{USER_200}/properties/created_at", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        candidate = _candidate()
        _post_body(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(BASE, candidate)
        location = f"{USER_BODY}/properties/role"
        self.assertEqual(
            _records(report),
            [("enum_narrowed", "post", location, True), ("enum_widened", "post", location, False)],
        )
        self.assertIn("'guest'", report.changes[0].message)

    def test_removed_nested_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("property_removed", "get", f"{USER_200}/items/properties/profile/properties/avatar", True),
                ("property_removed", "post", f"{USER_200}/properties/profile/properties/avatar", True),
            ],
        )

    def test_nested_request_schema_diff(self):
        candidate = _candidate()
        address = _post_body(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("type_changed", "post", f"{USER_BODY}/properties/address/properties/city", True),
                ("required_property_added", "post", f"{USER_BODY}/properties/address/properties/zip", True),
            ],
        )

    def test_response_property_no_longer_required_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["required"] = ["id"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [c.kind for c in report.changes], ["property_became_optional", "property_became_optional"]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_media_type_is_breaking(self):
        candidate = _candidate()
        content = candidate["paths"]["/users"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop(JSON)
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("media_type_removed", "post", f"requestBody/content/{JSON}", True),
                ("media_type_added", "post", "requestBody/content/application/xml", False),
            ],
        )

    def test_recursive_schema_terminates(self):
        base = _candidate()
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base["components"]["schemas"]["Node"] = node
        base["paths"]["/users/{id}"]["delete"]["responses"]["204"]["content"] = {
            JSON: {"schema": {"$ref": "#/components/schemas/Node"}}
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual([c.kind for c in report.changes], ["property_added"])

    def test_changes_are_sorted_and_deterministic(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/admin"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        _post_body(candidate)["properties"]["zeta"] = {"type": "string"}
        _post_body(candidate)["properties"]["alpha"] = {"type": "string"}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([c.path for c in first.changes], ["/admin", "/users", "/users", "/users/{id}"])
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(len(first.breaking_changes), 1)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "openapi: 3.0.0")


if __name__ == "__main__":
    unittest.main()
