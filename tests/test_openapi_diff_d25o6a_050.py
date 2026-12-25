import copy
import unittest

from repo_ready.openapi_diff_d25o6a_050 import (
    CHANGE_KINDS,
    ChangeRecord,
    DiffResult,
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
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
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
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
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
                        "properties": {"avatar": {"type": "string"}, "bio": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind) for c in result.changes]


class TestIdentical(unittest.TestCase):
    def test_same_document_has_no_changes(self):
        result = diff_openapi(BASE, _candidate())
        self.assertIsInstance(result, DiffResult)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/health", "", "", "endpoint_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "delete", "", "method_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "response 400", "response_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "response 200 application/json body[].email", "property_removed"),
                (
                    "/users/{id}", "get", "response 200 application/json body.email",
                    "property_removed",
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Probe", "in": "header", "required": True}
        ]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/health", "get", "header parameter X-Probe", "required_parameter_added")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "query parameter limit", "parameter_became_required")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "query parameter offset", "optional_parameter_added")],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def _body(self, candidate):
        return candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_not_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json body.nickname", "optional_field_added")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = _candidate()
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json body.email", "required_field_added")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        self._body(candidate)["required"].append("role")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json body.role", "field_became_required")],
        )

    def test_narrowed_enum_is_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json body.role", "enum_narrowed")],
        )
        self.assertIn("'guest'", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in result.changes], ["enum_widened"])
        self.assertFalse(result.has_breaking_changes)

    def test_type_change_is_breaking(self):
        candidate = _candidate()
        self._body(candidate)["properties"]["name"] = {"type": "integer"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in result.changes], ["type_changed"])
        self.assertTrue(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required(self):
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "request application/json body.address.country",
                    "required_field_added",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_via_ref_and_array_items(self):
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["bio"]
        profile["properties"]["website"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "response 200 application/json body[].profile.bio",
                    "property_removed",
                ),
                (
                    "/users", "get", "response 200 application/json body[].profile.website",
                    "property_added",
                ),
                (
                    "/users/{id}", "get", "response 200 application/json body.profile.bio",
                    "property_removed",
                ),
                (
                    "/users/{id}", "get", "response 200 application/json body.profile.website",
                    "property_added",
                ),
            ],
        )
        self.assertEqual([c.breaking for c in result.changes], [True, False, True, False])
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in result.changes],
            [
                "response 200 application/json body[].nickname",
                "response 200 application/json body.nickname",
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_new_endpoint_method_and_status_are_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/status"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "head", "", "method_added"),
                ("/status", "", "", "endpoint_added"),
                ("/users", "post", "response 409", "response_added"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_records_are_sorted_and_stable(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "fields", "in": "query", "required": True}
        ]
        first = diff_openapi(BASE, candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(BASE, {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(first.breaking_changes, tuple(c for c in first.changes if c.breaking))
        self.assertTrue(first.has_breaking_changes)

    def test_record_breaking_flag_matches_kind_table(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]
        for change in diff_openapi(BASE, candidate).changes:
            self.assertIsInstance(change, ChangeRecord)
            self.assertEqual(change.breaking, CHANGE_KINDS[change.kind])
            self.assertEqual(change.to_dict()["kind"], change.kind)


class TestErrors(unittest.TestCase):
    def test_non_mapping_document(self):
        with self.assertRaises(TypeError):
            diff_openapi("not a spec", BASE)

    def test_unresolved_ref(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
