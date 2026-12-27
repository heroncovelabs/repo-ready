import copy
import unittest

from repo_ready.openapi_diff_d27o10c_076 import Change, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/User"},
                                }
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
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
                                        "properties": {"city": {"type": "string"}},
                                    },
                                },
                            }
                        }
                    }
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _candidate():
    return copy.deepcopy(BASE)


def _post_schema(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(result):
    return [(change.kind, change.breaking) for change in result.changes]


class IdenticalTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            result.changes,
            (Change("/users/{id}", "", "", "path_removed", True, "path /users/{id} was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("operation_removed", True)])
        self.assertEqual(result.changes[0].method, "delete")

    def test_removed_status_code_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("response_removed", True)])
        self.assertEqual(result.changes[0].location, "response 400")

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("response_property_removed", True)])
        self.assertEqual(result.changes[0].location, "response 200 application/json[].email")

    def test_type_change_is_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["properties"]["name"] = {"type": "integer"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("type_changed", True)])


class RequiredParameterTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("required_parameter_added", True)])
        self.assertEqual(result.changes[0].location, "parameter header.tenant")
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("parameter_became_required", True)])

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("optional_parameter_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_override_is_compared(self):
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "expand", "in": "query", "required": True}
        ]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("required_parameter_added", True)])
        self.assertEqual(result.changes[0].method, "get")


class RequestFieldTests(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        schema = _post_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("required_request_field_added", True)])

    def test_existing_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["required"].append("role")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("request_field_became_required", True)])

    def test_narrowed_enum_is_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["properties"]["role"]["enum"] = ["admin"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("enum_narrowed", True)])
        self.assertIn("'member'", result.changes[0].message)

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["properties"]["role"]["enum"].append("guest")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("enum_widened", False)])


class AdditiveTests(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "dup"}
        candidate["paths"]["/users/{id}"]["patch"] = {}
        candidate["paths"]["/teams"] = {"get": {}}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("path_added", False),
                ("response_property_added", False),
                ("optional_request_field_added", False),
                ("response_added", False),
                ("operation_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class NestedSchemaTests(unittest.TestCase):
    def test_nested_request_field_added_as_required(self):
        candidate = _candidate()
        address = _post_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("required_request_field_added", True)])
        self.assertEqual(result.changes[0].location, "request application/json.address.zip")

    def test_nested_response_property_removed_through_ref_and_items(self):
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        profile["properties"] = {"avatar": {"type": "string"}}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in result.changes],
            [
                ("response 200 application/json[].profile.avatar", "response_property_added", False),
                ("response 200 application/json[].profile.bio", "response_property_removed", True),
            ],
        )

    def test_recursive_schema_terminates(self):
        base = _spec(
            {"/nodes": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Node"}}}}}}}},
            components={"schemas": {"Node": {
                "type": "object",
                "properties": {"child": {"$ref": "#/components/schemas/Node"}},
            }}},
        )
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())


class DeterminismTests(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_key_order(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        _post_schema(candidate)["properties"]["role"]["enum"] = ["member"]
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        first = diff_openapi(BASE, candidate)
        self.assertEqual(first, diff_openapi(BASE, reordered))
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(change.path, change.method, change.kind) for change in first.changes],
            [
                ("/users", "get", "parameter_became_required"),
                ("/users", "post", "enum_narrowed"),
                ("/users/{id}", "", "path_removed"),
            ],
        )
        self.assertEqual(len(first.breaking), 3)
        self.assertEqual(first.non_breaking, ())

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


if __name__ == "__main__":
    unittest.main()
