import copy
import unittest

from repo_ready.openapi_diff_d24e1_356 import ApiChange, OpenApiDiffReport, diff_openapi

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
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}},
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
                                    "role": {"type": "string", "enum": ["admin", "member"]},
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
                        "properties": {"nickname": {"type": "string"}, "bio": {"type": "string"}},
                    },
                },
            }
        }
    },
}

POST_BODY = ("paths", "/users", "post", "requestBody", "content", "application/json", "schema")


def _candidate():
    return copy.deepcopy(BASE)


def _at(document, *keys):
    for key in keys:
        document = document[key]
    return document


def _records(report):
    return [(c.method, c.path, c.location, c.kind, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("", "/users/{id}", "", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("DELETE", "/users/{id}", "", "operation_removed", True)])

    def test_removed_response_status_code(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("POST", "/users", "responses[400]", "response_removed", True)])

    def test_removed_response_property_through_ref(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("GET", "/users", "responses[200][application/json][].email", "property_removed", True)],
        )

    def test_removed_parameter_and_request_body(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["get"]["parameters"]
        del candidate["paths"]["/users"]["post"]["requestBody"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("GET", "/users", "parameters[query:limit]", "parameter_removed", True),
                ("POST", "/users", "requestBody", "request_body_removed", True),
            ],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("GET", "/users", "parameters[header:tenant]", "required_parameter_added", True)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_parameter_becomes_required(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("GET", "/users", "parameters[query:limit]", "required_added", True)])

    def test_new_required_request_field(self):
        candidate = _candidate()
        body = _at(candidate, *POST_BODY)
        body["properties"]["team"] = {"type": "string"}
        body["required"].append("team")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("POST", "/users", "requestBody[application/json].team", "required_property_added", True)],
        )

    def test_existing_request_field_becomes_required(self):
        candidate = _candidate()
        _at(candidate, *POST_BODY)["required"].append("role")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("POST", "/users", "requestBody[application/json].role", "required_added", True)]
        )

    def test_relaxed_request_requirement_is_not_breaking(self):
        candidate = _candidate()
        _at(candidate, *POST_BODY)["required"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("POST", "/users", "requestBody[application/json].name", "required_removed", False)]
        )
        self.assertFalse(report.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_request_field_is_not_breaking(self):
        candidate = _candidate()
        _at(candidate, *POST_BODY)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("POST", "/users", "requestBody[application/json].nickname", "property_added", False)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_response_field_path_and_code(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("", "/health", "", "path_added", False),
                ("GET", "/users", "parameters[query:q]", "parameter_added", False),
                ("GET", "/users", "responses[200][application/json][].avatar", "property_added", False),
                ("PATCH", "/users", "", "operation_added", False),
                ("POST", "/users", "responses[409]", "response_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        _at(candidate, *POST_BODY, "properties", "role")["enum"].append("guest")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("POST", "/users", "requestBody[application/json].role", "enum_widened", False)]
        )


class TestSchemaDiffs(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self):
        candidate = _candidate()
        _at(candidate, *POST_BODY, "properties", "role")["enum"] = ["admin"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("POST", "/users", "requestBody[application/json].role", "enum_narrowed", True)]
        )
        self.assertIn('"member"', report.changes[0].message)

    def test_nested_request_schema_changes(self):
        candidate = _candidate()
        address = _at(candidate, *POST_BODY, "properties", "address")
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["zip"] = {"type": "integer"}
        address["required"] = ["country"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("POST", "/users", "requestBody[application/json].address.country", "required_property_added", True),
                ("POST", "/users", "requestBody[application/json].address.zip", "type_changed", True),
            ],
        )

    def test_nested_response_property_removed_and_added(self):
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["bio"]
        profile["properties"]["pronouns"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        location = "responses[200][application/json][].profile"
        self.assertEqual(
            _records(report),
            [
                ("GET", "/users", f"{location}.bio", "property_removed", True),
                ("GET", "/users", f"{location}.pronouns", "property_added", False),
            ],
        )

    def test_response_field_no_longer_required_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["required"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("GET", "/users", "responses[200][application/json][].id", "required_removed", True)],
        )

    def test_recursive_refs_terminate(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"]["type"] = "integer"
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("GET", "/users", "responses[200][application/json][].email", "type_changed", True)],
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        _at(candidate, *POST_BODY, "properties", "role")["enum"] = ["member"]
        candidate["paths"]["/audit"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))

        report = diff_openapi(BASE, candidate)
        keys = [(c.path, c.method, c.location, c.kind) for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(report, diff_openapi(BASE, reordered))
        self.assertTrue(all(isinstance(c, ApiChange) for c in report.changes))

    def test_to_dict_includes_verdict(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["get"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "operation_removed")
        self.assertEqual(len(diff_openapi(BASE, candidate).breaking_changes), 1)


if __name__ == "__main__":
    unittest.main()
