import copy
import unittest

from repo_ready.openapi_diff_d26o8a_026 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "email": {"type": "string"},
                                },
                            },
                        }
                    ),
                    "404": {"description": "missing"},
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/NewUser"}),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class CompareOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.new_user = self.candidate["components"]["schemas"]["NewUser"]

    def test_identical_documents_have_no_changes(self):
        result = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/health"]
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("/health", "", "", "path_removed")])
        self.assertEqual(result.changes[0].severity, BREAKING)
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.paths["/users"]["post"]
        self.paths["/health"]["head"] = {}
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/health", "head", "", "method_added"), ("/users", "post", "", "method_removed")],
        )
        self.assertEqual([c.severity for c in result.changes], [NON_BREAKING, BREAKING])

    def test_added_path_is_non_breaking(self):
        self.paths["/teams"] = {"get": {}}
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("/teams", "", "", "path_added")])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["get"]["responses"]["404"]
        self.paths["/users"]["get"]["responses"]["429"] = {"description": "slow down"}
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("responses.404", "response_removed", BREAKING),
                ("responses.429", "response_added", NON_BREAKING),
            ],
        )

    def test_newly_required_parameters_are_breaking(self):
        params = self.paths["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in result.changes],
            [
                ("parameters.header.X-Tenant", "required_parameter_added"),
                ("parameters.query.limit", "parameter_became_required"),
            ],
        )
        self.assertTrue(all(c.severity == BREAKING for c in result.changes))

    def test_optional_parameter_added_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [("parameters.query.offset", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        self.new_user["properties"]["nickname"] = {"type": "string"}
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [("request.application/json.nickname", "optional_request_field_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.new_user["properties"]["age"] = {"type": "integer"}
        self.new_user["required"] = ["name", "age", "role"]
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in result.changes],
            [
                ("request.application/json.age", "required_request_field_added"),
                ("request.application/json.role", "request_field_became_required"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        self.new_user["properties"]["role"]["enum"] = ["admin", "user", "owner"]
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.severity) for c in result.changes],
            [("enum_narrowed", BREAKING), ("enum_widened", NON_BREAKING)],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_nested_request_schema_diffs(self):
        address = self.new_user["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"] = {"type": "integer"}
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("request.application/json.address.city", "type_changed", BREAKING),
                ("request.application/json.address.zip", "required_request_field_added", BREAKING),
            ],
        )

    def test_nested_response_property_removal_is_breaking(self):
        item = self.paths["/users"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]["items"]
        del item["properties"]["email"]
        item["properties"]["created"] = {"type": "string"}
        result = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("responses.200.application/json[].created", "response_property_added", NON_BREAKING),
                ("responses.200.application/json[].email", "response_property_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        self.new_user["properties"]["nickname"] = {"type": "string"}
        del self.paths["/users"]["get"]["responses"]["404"]
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(first.changes[0].path, "/health")
        self.assertEqual(len(first.breaking), 2)
        self.assertEqual(len(first.non_breaking), 2)

    def test_recursive_refs_terminate(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"post": {"requestBody": _json({"$ref": "#/components/schemas/Node"})}}},
            components={"schemas": {"Node": node}},
        )
        result = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())

    def test_to_dict_and_type_errors(self):
        record = ChangeRecord("/a", "get", "", "method_removed", BREAKING, "gone")
        self.assertEqual(record.to_dict()["severity"], BREAKING)
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
