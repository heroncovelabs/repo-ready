import copy
import unittest

from repo_ready.openapi_diff_d26o7c_038 import (
    BREAKING,
    NON_BREAKING,
    OpenApiChange,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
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
                        "properties": {"nickname": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _post_body(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertIs(result.has_breaking_changes, False)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a dict")


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_operation(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users/{id}", "get", "", "endpoint_removed", BREAKING),
                ("/users/{id}", "delete", "", "endpoint_removed", BREAKING),
            ],
        )
        self.assertIs(result.has_breaking_changes, True)

    def test_removed_method(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "", "endpoint_removed", BREAKING)],
        )

    def test_removed_status_code(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "post", "responses.400", "response_removed", BREAKING)],
        )

    def test_removed_response_property(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "get", "responses.200.application/json[].email", "response_property_removed", BREAKING)],
        )

    def test_narrowed_request_enum(self):
        candidate = copy.deepcopy(BASE)
        _post_body(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            result.changes,
            (
                OpenApiChange(
                    "/users", "post", "requestBody.application/json.role", "enum_narrowed", BREAKING, "removed 'guest'"
                ),
            ),
        )

    def test_type_change_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        _post_body(candidate)["properties"]["name"]["type"] = "integer"
        result = diff_openapi(BASE, candidate)
        self.assertEqual(result.changes[0].kind, "type_changed")
        self.assertEqual(result.changes[0].detail, "'string' -> 'integer'")
        self.assertIs(result.has_breaking_changes, True)


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "tenant", "in": "header", "required": True})
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", BREAKING)],
        )

    def test_parameter_became_required(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_required_request_field(self):
        candidate = copy.deepcopy(BASE)
        body = _post_body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "post", "requestBody.application/json.email", "required_request_property_added", BREAKING)],
        )

    def test_existing_request_field_became_required(self):
        candidate = copy.deepcopy(BASE)
        _post_body(candidate)["required"].append("role")
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "post", "requestBody.application/json.role", "request_property_became_required", BREAKING)],
        )


class TestNonBreaking(unittest.TestCase):
    def test_additive_optional_fields(self):
        candidate = copy.deepcopy(BASE)
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameters.query.offset", "optional_parameter_added", NON_BREAKING),
                ("/users", "get", "responses.200.application/json[].created", "response_property_added", NON_BREAKING),
                ("/users", "post", "requestBody.application/json.nickname", "request_property_added", NON_BREAKING),
            ],
        )
        self.assertIs(result.has_breaking_changes, False)

    def test_added_endpoint_status_and_widened_request_enum(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        _post_body(candidate)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "get", "", "endpoint_added", NON_BREAKING),
                ("/users", "post", "requestBody.application/json.role", "enum_widened", NON_BREAKING),
                ("/users", "post", "responses.409", "response_added", NON_BREAKING),
            ],
        )
        self.assertIs(result.has_breaking_changes, False)

    def test_response_enum_widening_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["status"] = {"type": "string", "enum": ["on"]}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["status"]["enum"].append("off")
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [("/users", "get", "responses.200.application/json[].status", "enum_widened", BREAKING)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed_through_ref_and_items(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                (
                    "/users",
                    "get",
                    "responses.200.application/json[].profile.avatar",
                    "response_property_removed",
                    BREAKING,
                )
            ],
        )

    def test_nested_request_fields(self):
        candidate = copy.deepcopy(BASE)
        address = _post_body(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["zip"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                ("/users", "post", "requestBody.application/json.address.country", "request_property_added", NON_BREAKING),
                ("/users", "post", "requestBody.application/json.address.zip", "required_request_property_added", BREAKING),
            ],
        )

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {
                "/tree": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}},
                            }
                        }
                    }
                }
            },
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [("/tree", "get", "responses.200.application/json.label", "response_property_added", NON_BREAKING)],
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_sorted_and_independent_of_key_order(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        _post_body(candidate)["properties"]["role"]["enum"] = ["admin"]
        reordered = {**candidate, "paths": dict(reversed(list(candidate["paths"].items())))}

        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/users", "get"), ("/users", "post"), ("/users/{id}", "delete")],
        )
        self.assertEqual(first.breaking_changes, first.changes)


if __name__ == "__main__":
    unittest.main()
