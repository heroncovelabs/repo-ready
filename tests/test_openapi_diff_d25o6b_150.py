import copy
import unittest

from repo_ready.openapi_diff_d25o6b_150 import ApiChange, OpenApiDiffReport, diff_openapi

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
                "responses": {"201": {"description": "created"}, "400": {"description": "invalid"}},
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
                        "properties": {"nickname": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}

POST_SCHEMA = ("paths", "/users", "post", "requestBody", "content", "application/json", "schema")


def _candidate():
    return copy.deepcopy(BASE)


def _at(document, keys):
    for key in keys:
        document = document[key]
    return document


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdenticalDocuments(unittest.TestCase):
    def test_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users/{id}", "", "", "endpoint_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users/{id}", "DELETE", "", "operation_removed", True)])

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "POST", "responses/400", "response_removed", True)])

    def test_removed_response_property_through_ref(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "GET", "responses/200/application/json/items/properties/email", "property_removed", True)],
        )

    def test_removed_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "GET", "parameters/query/limit", "parameter_removed", True)])


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/users", "GET", "parameters/header/tenant", "required_parameter_added", True)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_parameter_becomes_required(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "GET", "parameters/query/limit", "parameter_now_required", True)])

    def test_new_required_request_field(self):
        candidate = _candidate()
        schema = _at(candidate, POST_SCHEMA)
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody/application/json/properties/team", "required_property_added", True)],
        )

    def test_existing_request_field_becomes_required(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["required"].append("role")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody/application/json/properties/role", "property_now_required", True)],
        )


class TestNonBreakingAdditions(unittest.TestCase):
    def test_additive_optional_changes(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "page", "in": "query"})
        candidate["components"]["schemas"]["User"]["properties"]["createdAt"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/health", "", "", "endpoint_added", False),
                ("/users", "GET", "parameters/query/page", "optional_parameter_added", False),
                ("/users", "GET", "responses/200/application/json/items/properties/createdAt", "property_added", False),
                ("/users", "POST", "requestBody/application/json/properties/nickname", "property_added", False),
                ("/users", "POST", "responses/409", "response_added", False),
                ("/users", "PUT", "", "operation_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_widened_enum_and_relaxed_requirement(self):
        candidate = _candidate()
        schema = _at(candidate, POST_SCHEMA)
        schema["properties"]["role"]["enum"].append("owner")
        schema["required"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [change.kind for change in report.changes], ["property_now_optional", "enum_widened"]
        )
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_and_response_diffs(self):
        candidate = _candidate()
        address = _at(candidate, POST_SCHEMA)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users",
                    "GET",
                    "responses/200/application/json/items/properties/profile/properties/avatar",
                    "property_removed",
                    True,
                ),
                (
                    "/users",
                    "POST",
                    "requestBody/application/json/properties/address/properties/city",
                    "type_changed",
                    True,
                ),
                (
                    "/users",
                    "POST",
                    "requestBody/application/json/properties/address/properties/zip",
                    "required_property_added",
                    True,
                ),
            ],
        )

    def test_narrowed_enum_is_breaking(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["properties"]["role"]["enum"] = ["admin", "member"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody/application/json/properties/role", "enum_narrowed", True)],
        )
        self.assertIn('"guest"', report.changes[0].message)

    def test_recursive_ref_terminates(self):
        base = {
            "paths": {
                "/tree": {
                    "get": {
                        "responses": {
                            "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}
                        }
                    }
                }
            },
            "components": {
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
                        },
                    }
                }
            },
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["label"]
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("/tree", "GET", "responses/200/application/json/properties/label", "property_removed", True)],
        )


class TestReport(unittest.TestCase):
    def test_sorted_and_deterministic(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        _at(candidate, POST_SCHEMA)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual([c.kind for c in first.breaking_changes], ["endpoint_removed"])

    def test_to_dict(self):
        report = OpenApiDiffReport((ApiChange("/a", "", "", "endpoint_removed", True, "/a was removed"),))
        self.assertEqual(
            report.to_dict(),
            {
                "changes": [
                    {
                        "path": "/a",
                        "method": "",
                        "location": "",
                        "kind": "endpoint_removed",
                        "breaking": True,
                        "message": "/a was removed",
                    }
                ],
                "has_breaking_changes": True,
            },
        )

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
