import copy
import unittest

from repo_ready.openapi_diff_d27o9a_050 import OpenApiChange, OpenApiDiffReport, diff_openapi

JSON_BODY = "/requestBody/content/application~1json/schema"
JSON_OK = "/responses/200/content/application~1json/schema"

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Users", "version": "1.0.0"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "required": False, "schema": {"type": "integer"}},
                    {"name": "order", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}},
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
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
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


def _candidate():
    return copy.deepcopy(BASE)


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestEndpoints(unittest.TestCase):
    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users/{id}", "delete", "", "endpoint_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_path_reports_each_method(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users/{id}", "get", "", "endpoint_removed", True),
                ("/users/{id}", "delete", "", "endpoint_removed", True),
            ],
        )

    def test_added_endpoint_is_non_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users/{id}", "patch", "", "endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "get", "/parameters/header/tenant", "required_parameter_added", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "/parameters/query/limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_non_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "get", "/parameters/query/q", "parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_level_parameter_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["parameters"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users/{id}", "get", "/parameters/path/id", "parameter_removed", True),
                ("/users/{id}", "delete", "/parameters/path/id", "parameter_removed", True),
            ],
        )

    def test_narrowed_parameter_enum_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "/parameters/query/order/schema", "enum_narrowed", True)],
        )


class TestRequestBody(unittest.TestCase):
    def _body(self, candidate):
        return candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_newly_required_existing_field_is_breaking(self):
        candidate = _candidate()
        self._body(candidate)["required"].append("role")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", JSON_BODY + "/properties/role", "property_became_required", True)],
        )

    def test_new_required_field_is_breaking(self):
        candidate = _candidate()
        body = self._body(candidate)
        body["properties"]["team"] = {"type": "string"}
        body["required"].append("team")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", JSON_BODY + "/properties/team", "required_property_added", True)],
        )

    def test_additive_optional_field_is_non_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "post", JSON_BODY + "/properties/nickname", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "post", JSON_BODY + "/properties/role", "enum_narrowed", True),
                ("/users", "post", JSON_BODY + "/properties/role", "enum_widened", False),
            ],
        )

    def test_nested_required_field_is_breaking(self):
        candidate = _candidate()
        address = self._body(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "/users", "post", JSON_BODY + "/properties/address/properties/zip",
                    "required_property_added", True,
                )
            ],
        )

    def test_type_change_is_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", JSON_BODY + "/properties/name", "type_changed", True)],
        )


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "/responses/400", "response_removed", True)],
        )

    def test_added_status_code_is_non_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "post", "/responses/409", "response_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_nested_response_property_through_ref_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "/users", "get", JSON_OK + "/items/properties/profile/properties/avatar",
                    "property_removed", True,
                )
            ],
        )

    def test_additive_response_property_is_non_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "get", JSON_OK + "/items/properties/created", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_response_field_no_longer_required_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["required"] = []
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", JSON_OK + "/items/properties/id", "property_became_optional", True)],
        )

    def test_recursive_ref_terminates(self):
        base = _candidate()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"]["type"] = "integer"
        kinds = {(c.location, c.kind) for c in diff_openapi(base, candidate).changes}
        self.assertIn((JSON_OK + "/items/properties/email", "type_changed"), kinds)


class TestReport(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        return candidate

    def test_changes_are_sorted_and_deterministic(self):
        first = diff_openapi(BASE, self._mixed_candidate())
        second = diff_openapi(copy.deepcopy(BASE), self._mixed_candidate())
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.location) for c in first.changes],
            [
                ("/orders", "get", ""),
                ("/users", "get", "/parameters/query/limit"),
                ("/users", "post", "/responses/409"),
                ("/users/{id}", "delete", ""),
            ],
        )
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_to_dict(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "endpoint_removed")
        self.assertEqual(
            set(payload["changes"][0]),
            set(OpenApiChange.__dataclass_fields__),
        )


if __name__ == "__main__":
    unittest.main()
