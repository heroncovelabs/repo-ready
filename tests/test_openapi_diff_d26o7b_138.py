import copy
import unittest

from repo_ready.openapi_diff_d26o7b_138 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    DiffReport,
    diff_openapi,
)


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/User"},
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                            "address": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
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
                        "properties": {
                            "bio": {"type": "string"},
                            "links": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"url": {"type": "string"}},
                                },
                            },
                        },
                    },
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(report):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, DiffReport)
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/health", None, "", "path_removed", BREAKING)])
        self.assertIs(report.has_breaking_changes, True)

    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("/users/{id}", "delete", "", "operation_removed", BREAKING)]
        )

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["delete"]["responses"] = {"200": {"description": "x"}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users/{id}", "delete", "response 200", "response_status_added", NON_BREAKING),
                ("/users/{id}", "delete", "response 204", "response_status_removed", BREAKING),
            ],
        )

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "response 200 application/json: [].email",
                 "response_property_removed", BREAKING),
                ("/users", "post", "response 201 application/json: email",
                 "response_property_removed", BREAKING),
                ("/users/{id}", "get", "response 200 application/json: email",
                 "response_property_removed", BREAKING),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Probe", "in": "header", "required": True}
        ]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/health", "get", "parameter header.X-Probe", "required_parameter_added", BREAKING)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "get", "parameter query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "get", "parameter query.q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertIs(report.has_breaking_changes, False)


class TestRequestSchema(unittest.TestCase):
    def _body(self, candidate):
        return candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_not_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "request application/json: nickname",
              "optional_request_field_added", NON_BREAKING)],
        )
        self.assertIs(report.has_breaking_changes, False)

    def test_new_required_field_is_breaking(self):
        candidate = _candidate()
        body = self._body(candidate)
        body["properties"]["team"] = {"type": "string"}
        body["required"].append("team")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "request application/json: team",
              "required_request_field_added", BREAKING)],
        )

    def test_existing_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        self._body(candidate)["required"].append("role")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "request application/json: role",
              "request_field_became_required", BREAKING)],
        )

    def test_narrowed_request_enum_is_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "request application/json: role",
                 "request_enum_narrowed", BREAKING),
                ("/users", "post", "request application/json: role",
                 "request_enum_widened", NON_BREAKING),
            ],
        )
        self.assertIn('"guest"', report.changes[0].message)

    def test_nested_request_field_changes(self):
        candidate = _candidate()
        address = self._body(candidate)["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["country"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "request application/json: address.city",
                 "request_field_became_required", BREAKING),
                ("/users", "post", "request application/json: address.country",
                 "optional_request_field_added", NON_BREAKING),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "request", "request_body_became_required", BREAKING)],
        )


class TestNestedResponseSchema(unittest.TestCase):
    def test_nested_array_item_property_removed_through_ref(self):
        candidate = _candidate()
        links = candidate["components"]["schemas"]["User"]["properties"]["profile"][
            "properties"
        ]["links"]
        links["items"]["properties"] = {"href": {"type": "string"}}
        report = diff_openapi(BASE, candidate)
        located = [(c.method, c.location, c.kind, c.severity) for c in report.changes
                   if c.path == "/users/{id}"]
        self.assertEqual(
            located,
            [
                ("get", "response 200 application/json: profile.links[].href",
                 "response_property_added", NON_BREAKING),
                ("get", "response 200 application/json: profile.links[].url",
                 "response_property_removed", BREAKING),
            ],
        )
        self.assertIs(report.has_breaking_changes, True)

    def test_additive_response_property_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "avatar"
        ] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(len(report.changes), 3)
        self.assertTrue(all(c.kind == "response_property_added" for c in report.changes))
        self.assertIs(report.has_breaking_changes, False)

    def test_type_change_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["id"]["type"] = "integer"
        report = diff_openapi(BASE, candidate)
        self.assertTrue(report.changes)
        self.assertTrue(all(c.kind == "schema_type_changed" for c in report.changes))
        self.assertIs(report.has_breaking_changes, True)

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(base, candidate)
        self.assertEqual(len(report.changes), 3)
        self.assertTrue(report.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def _mixed(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        candidate["paths"]["/users"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        return candidate

    def test_changes_are_sorted_and_repeatable(self):
        first = diff_openapi(BASE, self._mixed())
        second = diff_openapi(copy.deepcopy(BASE), self._mixed())
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/health", None, "path_removed"),
                ("/teams", None, "path_added"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "patch", "operation_added"),
            ],
        )

    def test_to_dict_carries_verdict(self):
        report = diff_openapi(BASE, self._mixed())
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertEqual(len(report.breaking_changes), 2)
        self.assertIsInstance(report.changes[0], ApiChange)


class TestErrors(unittest.TestCase):
    def test_non_mapping_document_rejected(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_unresolved_ref_rejected(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
