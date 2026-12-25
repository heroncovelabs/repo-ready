import copy
import unittest

from repo_ready.openapi_diff_d25o3_062 import Change, DiffResult, diff_openapi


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
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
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
                "requestBody": _json({"$ref": "#/components/schemas/NewUser"}),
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
    "components": {
        "schemas": {
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class IdenticalTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(result, DiffResult)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/health", "", "", "endpoint_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "delete", "", "method_removed", True)])

    def test_removed_response_status_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "response 400", "response_status_removed", True)],
        )

    def test_removed_nested_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["items"]
        del item["properties"]["address"]["properties"]["zip"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "response 200 application/json [].address.zip",
              "response_property_removed", True)],
        )


class RequiredTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter header tenant", "required_parameter_added", True)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter query limit", "parameter_became_required", True)],
        )

    def test_new_required_request_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json email",
              "required_request_field_added", True)],
        )

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json role",
              "request_field_became_required", True)],
        )


class EnumTests(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = [
            "admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json role", "enum_narrowed", True)],
        )
        self.assertIn("guest", result.changes[0].message)

    def test_widened_enum_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json role", "enum_widened", False)],
        )
        self.assertFalse(result.has_breaking_changes)


class AdditiveTests(unittest.TestCase):
    def test_additive_changes_are_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/status"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "dup"}
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {
            "type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "head", "", "method_added", False),
                ("/status", "", "", "endpoint_added", False),
                ("/users", "get", "parameter query q", "optional_parameter_added", False),
                ("/users", "post", "request application/json nickname",
                 "optional_request_field_added", False),
                ("/users", "post", "response 409", "response_status_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_added_response_property_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["items"]
        item["properties"]["email"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "response 200 application/json [].email",
              "response_property_added", False)],
        )


class NestedSchemaTests(unittest.TestCase):
    def test_nested_request_changes_are_classified(self):
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["NewUser"]["properties"]["profile"]
        profile["properties"]["avatar"] = {"type": "string"}
        profile["properties"]["handle"] = {"type": "string"}
        profile["required"] = ["handle"]
        profile["properties"]["bio"] = {"type": "integer"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "request application/json profile.avatar",
                 "optional_request_field_added", False),
                ("/users", "post", "request application/json profile.bio", "type_changed", True),
                ("/users", "post", "request application/json profile.handle",
                 "required_request_field_added", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_refs_terminate(self):
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        spec = {
            "paths": {"/tree": {"get": {"responses": {
                "200": _json({"$ref": "#/components/schemas/Node"})}}}},
            "components": {"schemas": {"Node": node}},
        }
        self.assertEqual(diff_openapi(spec, copy.deepcopy(spec)).changes, ())


class DeterminismTests(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_key_order(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        reordered = dict(reversed(list(candidate["paths"].items())))
        candidate_reordered = {**candidate, "paths": reordered}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, candidate_reordered)
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(len(first.breaking), 3)
        self.assertTrue(all(isinstance(change, Change) for change in first.changes))

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_remote_ref(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _json({"$ref": "other.yaml#/X"})
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
