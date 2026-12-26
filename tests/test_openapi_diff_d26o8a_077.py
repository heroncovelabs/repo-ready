import copy
import unittest

from repo_ready.openapi_diff_d26o8a_077 import (
    BREAKING,
    NON_BREAKING,
    Change,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, required=False):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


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
                "requestBody": _json_body(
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
                    },
                    required=True,
                ),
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
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(result):
    return [(change.kind, change.severity) for change in result.changes]


class TestIdenticalDocuments(unittest.TestCase):
    def test_no_changes(self):
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            result.changes,
            (
                Change(
                    "/users/{id}", "", "", "endpoint_removed", BREAKING,
                    "path /users/{id} was removed",
                ),
            ),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("operation_removed", BREAKING)])
        self.assertEqual(result.changes[0].method, "delete")

    def test_removed_status_code_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("response_removed", BREAKING)])
        self.assertEqual(result.changes[0].location, "responses.400")

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("response_property_removed", BREAKING)])
        self.assertEqual(result.changes[0].location, "responses.200.application/json[].email")

    def test_removed_request_property_is_non_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]["properties"]["role"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("request_property_removed", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("required_parameter_added", BREAKING)])
        self.assertEqual(result.changes[0].location, "parameters.header.tenant")

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("parameter_became_required", BREAKING)])

    def test_required_parameter_becoming_optional_is_non_breaking(self):
        base = _candidate()
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(base, _candidate())
        self.assertEqual(_kinds(result), [("parameter_became_optional", NON_BREAKING)])

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["password"] = {"type": "string"}
        schema["required"].append("password")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("request_required_property_added", BREAKING)])

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]["required"].append("role")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("request_property_became_required", BREAKING)])

    def test_new_required_request_body_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = _json_body(
            {"type": "object"}, required=True
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("request_body_added", BREAKING)])


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_changes_are_non_breaking(self):
        candidate = _candidate()
        paths = candidate["paths"]
        paths["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        paths["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["nickname"] = {"type": "string"}
        paths["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}

        result = diff_openapi(BASE, candidate)

        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            [(c.path, c.method, c.location, c.kind) for c in result.changes],
            [
                ("/health", "", "", "endpoint_added"),
                ("/users", "get", "parameters.query.offset", "optional_parameter_added"),
                (
                    "/users", "get", "responses.200.application/json[].created",
                    "response_property_added",
                ),
                (
                    "/users", "post", "requestBody.application/json.nickname",
                    "request_property_added",
                ),
                ("/users", "post", "responses.409", "response_added"),
                ("/users/{id}", "patch", "", "operation_added"),
            ],
        )
        self.assertTrue(all(c.severity == NON_BREAKING for c in result.changes))


class TestEnums(unittest.TestCase):
    def _with_roles(self, roles):
        candidate = _candidate()
        role = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        if roles is None:
            del role["enum"]
        else:
            role["enum"] = roles
        return candidate

    def test_narrowed_enum_is_breaking(self):
        result = diff_openapi(BASE, self._with_roles(["admin", "member"]))
        self.assertEqual(_kinds(result), [("enum_narrowed", BREAKING)])
        self.assertIn("'guest'", result.changes[0].message)

    def test_widened_enum_is_non_breaking(self):
        result = diff_openapi(BASE, self._with_roles(["admin", "member", "guest", "owner"]))
        self.assertEqual(_kinds(result), [("enum_widened", NON_BREAKING)])

    def test_dropping_enum_is_non_breaking(self):
        result = diff_openapi(BASE, self._with_roles(None))
        self.assertEqual(_kinds(result), [("enum_widened", NON_BREAKING)])

    def test_parameter_enum_narrowed(self):
        base = _candidate()
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10]}
        result = diff_openapi(base, candidate)
        self.assertEqual(_kinds(result), [("enum_narrowed", BREAKING)])
        self.assertEqual(result.changes[0].location, "parameters.query.limit")


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_and_response_changes(self):
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        address["properties"]["zip"] = {"type": "integer"}
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "avatar"
        ]

        result = diff_openapi(BASE, candidate)

        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.severity) for c in result.changes],
            [
                (
                    "get", "responses.200.application/json[].profile.avatar",
                    "response_property_removed", BREAKING,
                ),
                (
                    "post", "requestBody.application/json.address.country",
                    "request_required_property_added", BREAKING,
                ),
                ("post", "requestBody.application/json.address.zip", "type_changed", BREAKING),
            ],
        )

    def test_recursive_schema_terminates(self):
        ref = {"$ref": "#/components/schemas/Node"}
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": ref}},
        }
        response = {"content": {"application/json": {"schema": ref}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": response}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(_kinds(result), [("response_property_added", NON_BREAKING)])


class TestDeterminism(unittest.TestCase):
    def test_changes_sorted_and_independent_of_key_order(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/a"] = {"get": {}}
        reordered = dict(reversed(list(candidate["paths"].items())))

        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, {**candidate, "paths": reordered})

        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [c.kind for c in first.changes],
            ["endpoint_added", "response_removed", "endpoint_removed"],
        )

    def test_rejects_non_mapping_document(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")

    def test_rejects_unresolved_ref(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"] = [{"$ref": "#/components/parameters/X"}]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
