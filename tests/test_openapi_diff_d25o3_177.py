import copy
import unittest

from repo_ready.openapi_diff_d25o3_177 import (
    BREAKING,
    CHANGE_KINDS,
    NON_BREAKING,
    SEVERITIES,
    ChangeRecord,
    diff_openapi,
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
                                    "address": {
                                        "type": "object",
                                        "properties": {
                                            "city": {"type": "string"},
                                            "zip": {"type": "string"},
                                        },
                                    },
                                },
                            },
                        }
                    ),
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    **_json({"$ref": "#/components/schemas/NewUser"}),
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "NewUser": {
                "type": "object",
                "required": ["email"],
                "properties": {
                    "email": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(c.kind, c.path, c.method, c.location) for c in result.changes]


class IdenticalSpecTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("path_removed", "/health", None, "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("method_removed", "/users/{id}", "delete", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("response_status_removed", "/users", "post", "responses[400]")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_nested_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]
        del schema["items"]["properties"]["address"]["properties"]["zip"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "response_property_removed",
                    "/users",
                    "get",
                    "responses[200][application/json][].address.zip",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)


class RequiredParameterTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Tenant", "in": "header", "required": True}
        ]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("required_parameter_added", "/health", "get", "parameters[header:X-Tenant]")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("parameter_became_required", "/users", "get", "parameters[query:limit]")],
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "page", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("optional_parameter_added", "/users", "get", "parameters[query:page]")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_parameter_ref_is_resolved(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["parameters"] = {
            "Limit": {"name": "limit", "in": "query", "required": True}
        }
        candidate["paths"]["/users"]["get"]["parameters"] = [
            {"$ref": "#/components/parameters/Limit"}
        ]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(result.changes[0].kind, "parameter_became_required")


class RequestSchemaTests(unittest.TestCase):
    def _new_user(self, candidate):
        return candidate["components"]["schemas"]["NewUser"]

    def test_additive_optional_request_field_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._new_user(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "optional_request_field_added",
                    "/users",
                    "post",
                    "requestBody[application/json].nickname",
                )
            ],
        )
        self.assertEqual(result.changes[0].severity, NON_BREAKING)
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = self._new_user(candidate)
        schema["properties"]["password"] = {"type": "string"}
        schema["required"].append("password")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "required_request_field_added",
                    "/users",
                    "post",
                    "requestBody[application/json].password",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_field_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._new_user(candidate)["properties"]["profile"]["required"] = ["bio"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "request_field_became_required",
                    "/users",
                    "post",
                    "requestBody[application/json].profile.bio",
                )
            ],
        )

    def test_nested_optional_field_added_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._new_user(candidate)["properties"]["profile"]["properties"]["avatar"] = {
            "type": "string"
        }
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [c.location for c in result.changes],
            ["requestBody[application/json].profile.avatar"],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        narrowed = copy.deepcopy(BASE)
        self._new_user(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, narrowed)
        self.assertEqual(
            _kinds(result),
            [("enum_narrowed", "/users", "post", "requestBody[application/json].role")],
        )
        self.assertIn('"guest"', result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

        widened = copy.deepcopy(BASE)
        self._new_user(widened)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, widened)
        self.assertEqual([c.kind for c in result.changes], ["enum_widened"])
        self.assertFalse(result.has_breaking_changes)

    def test_type_change_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._new_user(candidate)["properties"]["email"]["type"] = "integer"
        result = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in result.changes], ["type_changed"])
        self.assertTrue(result.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = {
            "required": True,
            **_json({"type": "object"}),
        }
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("request_body_became_required", "/users/{id}", "delete", "requestBody")],
        )

    def test_recursive_schema_terminates(self):
        node = {
            "type": "object",
            "properties": {
                "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}
            },
        }
        base = _spec(
            {"/tree": {"post": {"requestBody": _json({"$ref": "#/components/schemas/Node"})}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in result.changes], ["requestBody[application/json].name"]
        )


class AdditiveChangeTests(unittest.TestCase):
    def test_additions_are_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/metrics"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]
        schema["items"]["properties"]["created_at"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("response_status_added", "/health", "get", "responses[503]"),
                ("method_added", "/health", "head", ""),
                ("path_added", "/metrics", None, ""),
                (
                    "response_property_added",
                    "/users",
                    "get",
                    "responses[200][application/json][].created_at",
                ),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class OrderingAndShapeTests(unittest.TestCase):
    def _candidate(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {"type": "string"}
        return candidate

    def test_changes_are_sorted_and_deterministic(self):
        result = diff_openapi(BASE, self._candidate())
        self.assertEqual(
            _kinds(result),
            [
                ("path_removed", "/health", None, ""),
                ("required_parameter_added", "/users", "get", "parameters[query:org]"),
                (
                    "optional_request_field_added",
                    "/users",
                    "post",
                    "requestBody[application/json].nickname",
                ),
                ("method_removed", "/users/{id}", "delete", ""),
            ],
        )
        self.assertEqual(result, diff_openapi(BASE, self._candidate()))
        self.assertEqual(
            [c.to_dict() for c in result.breaking_changes],
            [c.to_dict() for c in result.changes if c.severity == BREAKING],
        )

    def test_to_dict_shape(self):
        result = diff_openapi(BASE, self._candidate())
        payload = result.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(
            set(payload["changes"][0]),
            {"kind", "severity", "path", "method", "location", "message"},
        )
        self.assertIsInstance(result.changes[0], ChangeRecord)

    def test_every_kind_has_a_severity(self):
        self.assertEqual(set(CHANGE_KINDS), set(SEVERITIES))
        self.assertTrue(set(SEVERITIES.values()) <= {BREAKING, NON_BREAKING})


class ValidationTests(unittest.TestCase):
    def test_rejects_non_mapping_document(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_unresolved_ref(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["NewUser"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
