import copy
import unittest

from repo_ready.openapi_diff_d25o6a_077 import (
    BREAKING_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    diff_openapi,
)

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
                                "schema": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "name": {"type": "string"},
                                        },
                                    },
                                }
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
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
}

POST_SCHEMA = ("paths", "/users", "post", "requestBody", "content", "application/json", "schema")
GET_ITEM = ("paths", "/users", "get", "responses", "200", "content", "application/json", "schema", "items")


def _candidate():
    return copy.deepcopy(BASE)


def _at(document, keys):
    for key in keys:
        document = document[key]
    return document


def _records(report):
    return [(c.path, c.method, c.location, c.kind) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "dict"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users/{id}", "", "", "path_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "POST", "", "operation_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "POST", "responses.400", "response_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property(self):
        candidate = _candidate()
        del _at(candidate, GET_ITEM)["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "GET", "responses.200.application/json.items.properties.name", "property_removed")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "GET", "parameters.query.limit", "parameter_removed")])


class TestRequiredParameters(unittest.TestCase):
    def test_existing_parameter_becomes_required(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "GET", "parameters.query.limit", "parameter_required_added")])
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/users", "GET", "parameters.header.X-Tenant", "parameter_required_added")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/users", "GET", "parameters.query.offset", "parameter_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_becoming_optional_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["parameters"][0]["required"] = False
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/users/{id}", "DELETE", "parameters.path.id", "parameter_required_removed")]
        )
        self.assertFalse(report.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def test_newly_required_request_field(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["required"].append("role")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody.application/json.properties.role", "required_added")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody.application/json.properties.nickname", "property_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        schema = _at(candidate, POST_SCHEMA)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody.application/json.properties.email", "required_added")],
        )

    def test_narrowed_enum_is_breaking(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["properties"]["role"]["enum"] = ["admin", "member"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody.application/json.properties.role", "enum_narrowed")],
        )
        self.assertTrue(report.has_breaking_changes)
        self.assertIn('"guest"', report.changes[0].message)

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["properties"]["role"]["enum"].append("owner")
        report = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in report.changes], ["enum_widened"])
        self.assertFalse(report.has_breaking_changes)

    def test_type_change_is_breaking(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["properties"]["name"]["type"] = "integer"
        report = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in report.changes], ["type_changed"])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_media_type(self):
        candidate = _candidate()
        content = candidate["paths"]["/users"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/users", "POST", "requestBody.application/json", "request_body_removed"),
                ("/users", "POST", "requestBody.application/xml", "request_body_added"),
            ],
        )

    def test_new_required_request_body(self):
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = {"required": True, "content": {}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/users/{id}", "DELETE", "requestBody", "request_body_required_added")]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_newly_required(self):
        candidate = _candidate()
        address = _at(candidate, POST_SCHEMA)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip", "city"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/users", "POST", "requestBody.application/json.properties.address.properties.city", "required_added"),
                ("/users", "POST", "requestBody.application/json.properties.address.properties.zip", "required_added"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_optional_field_is_not_breaking(self):
        candidate = _candidate()
        _at(candidate, POST_SCHEMA)["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/users", "POST", "requestBody.application/json.properties.address.properties.zip", "property_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_nested_response_property_removed_inside_array_items(self):
        candidate = _candidate()
        item = _at(candidate, GET_ITEM)
        item["properties"]["profile"] = {"type": "object", "properties": {"bio": {"type": "string"}}}
        base = copy.deepcopy(candidate)
        del item["properties"]["profile"]["properties"]["bio"]
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users", "GET",
                    "responses.200.application/json.items.properties.profile.properties.bio",
                    "property_removed",
                )
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_required_list_is_ignored(self):
        candidate = _candidate()
        _at(candidate, GET_ITEM)["required"] = ["id"]
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())


class TestAdditions(unittest.TestCase):
    def test_additive_changes_are_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        _at(candidate, GET_ITEM)["properties"]["email"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/health", "", "", "path_added"),
                ("/users", "GET", "responses.200.application/json.items.properties.email", "property_added"),
                ("/users", "POST", "responses.409", "response_added"),
                ("/users/{id}", "GET", "", "operation_added"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())


class TestReport(unittest.TestCase):
    def _mixed(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        _at(candidate, POST_SCHEMA)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/a"] = {}
        return candidate

    def test_changes_are_sorted_and_deterministic(self):
        first = diff_openapi(BASE, self._mixed())
        second = diff_openapi(copy.deepcopy(BASE), self._mixed())
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            keys,
            [
                ("/a", "", "", "path_added"),
                ("/users", "GET", "parameters.query.limit", "parameter_required_added"),
                ("/users", "POST", "requestBody.application/json.properties.nickname", "property_added"),
                ("/users/{id}", "", "", "path_removed"),
            ],
        )

    def test_breaking_flag_matches_kind(self):
        report = diff_openapi(BASE, self._mixed())
        self.assertIsInstance(report, OpenApiDiffReport)
        for change in report.changes:
            self.assertIsInstance(change, OpenApiChange)
            self.assertEqual(change.breaking, change.kind in BREAKING_KINDS)
        self.assertEqual(len(report.breaking_changes), 2)

    def test_to_dict(self):
        data = diff_openapi(BASE, self._mixed()).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(
            set(data["changes"][0]), {"path", "method", "location", "kind", "breaking", "message"}
        )

    def test_integer_status_codes_match_strings(self):
        candidate = _candidate()
        responses = candidate["paths"]["/users"]["post"]["responses"]
        responses[201] = responses.pop("201")
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())


if __name__ == "__main__":
    unittest.main()
