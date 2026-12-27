import copy
import unittest

from repo_ready.openapi_diff_d27o10c_052 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {
                        "name": "sort",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["asc", "desc"]},
                    },
                ],
                "responses": {
                    "200": _json_body(
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                    ),
                },
            },
            "post": {
                "requestBody": _json_body(
                    {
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
                ),
                "responses": {"201": _json_body({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {}, "404": {}}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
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
                        "properties": {
                            "bio": {"type": "string"},
                            "avatar": {"type": "string"},
                        },
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


class TestIdenticalSpecs(unittest.TestCase):
    def test_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking_and_not_expanded(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("/users/{id}", "", "", "path_removed", BREAKING)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("/users/{id}", "delete", "", "operation_removed", BREAKING)]
        )

    def test_removed_response_status_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["get"]["responses"]["404"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users/{id}", "get", "responses.404", "response_status_removed", BREAKING)],
        )

    def test_removed_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "responses.200.application/json[].email",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/users", "post", "responses.201.application/json.email",
                    "response_property_removed", BREAKING,
                ),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Probe", "in": "header", "required": True}
        ]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/health", "get", "parameters.header.X-Probe",
                    "required_parameter_added", BREAKING,
                )
            ],
        )

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "verbose", "in": "query"}
        ]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/health", "get", "parameters.query.verbose", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_path_parameter_is_always_required(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["parameters"] = [{"name": "zone", "in": "path"}]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(result.changes[0].kind, "required_parameter_added")

    def test_narrowed_parameter_enum_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.sort", "enum_narrowed", BREAKING)],
        )


class TestRequestSchema(unittest.TestCase):
    def _post_body(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody.application/json.nickname",
                    "optional_request_field_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        body = self._post_body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody.application/json.email",
                    "required_request_field_added", BREAKING,
                ),
                (
                    "/users", "post", "requestBody.application/json.role",
                    "request_field_became_required", BREAKING,
                ),
            ],
        )

    def test_enum_narrowed_and_widened(self):
        candidate = copy.deepcopy(BASE)
        self._post_body(candidate)["properties"]["role"]["enum"] = ["member", "guest"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.severity, c.message) for c in result.changes],
            [
                ("enum_narrowed", BREAKING, "enum values removed: [\"'admin'\"]"),
                ("enum_widened", NON_BREAKING, "enum values added: [\"'guest'\"]"),
            ],
        )

    def test_enum_added_to_unrestricted_field_is_narrowing(self):
        candidate = copy.deepcopy(BASE)
        self._post_body(candidate)["properties"]["name"]["enum"] = ["a"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in result.changes], ["enum_narrowed"])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_required_field(self):
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody.application/json.address.street",
                    "optional_request_field_added", NON_BREAKING,
                ),
                (
                    "/users", "post", "requestBody.application/json.address.zip",
                    "required_request_field_added", BREAKING,
                ),
            ],
        )

    def test_nested_response_property_via_ref_and_array_items(self):
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["pronouns"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "responses.200.application/json[].profile.avatar",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/users", "get", "responses.200.application/json[].profile.pronouns",
                    "response_property_added", NON_BREAKING,
                ),
                (
                    "/users", "post", "responses.201.application/json.profile.avatar",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/users", "post", "responses.201.application/json.profile.pronouns",
                    "response_property_added", NON_BREAKING,
                ),
            ],
        )

    def test_recursive_schema_terminates(self):
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        spec = _spec(
            {"/tree": {"get": {"responses": {"200": _json_body({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(spec, copy.deepcopy(spec)).changes, ())


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/metrics"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "get", "responses.503", "response_status_added", NON_BREAKING),
                ("/health", "head", "", "operation_added", NON_BREAKING),
                ("/metrics", "", "", "path_added", NON_BREAKING),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/admin"] = {"get": {}}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/admin", "/health", "/users/{id}"])
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertTrue(first.has_breaking_changes)
        self.assertIsInstance(first.changes[0], ApiChange)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi("{}", BASE)

    def test_unresolvable_ref_raises(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"$ref": "#/components/parameters/Missing"}
        ]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
