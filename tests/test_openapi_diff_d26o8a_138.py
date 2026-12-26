import copy
import unittest

from repo_ready.openapi_diff_d26o8a_138 import BREAKING, NON_BREAKING, Change, diff_openapi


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
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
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
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(report):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in report.changes]


class TestDiffOpenapi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self):
        del self.paths["/health"]
        del self.paths["/users"]["post"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/health", "", "", "path_removed", BREAKING),
                ("/users", "post", "", "method_removed", BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self):
        self.paths["/teams"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/health", "head", "", "method_added", NON_BREAKING),
                ("/teams", "", "", "path_added", NON_BREAKING),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_params_are_breaking(self):
        get = self.paths["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "cursor", "in": "query"},
        ]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "parameters.header.X-Tenant", "required_parameter_added", BREAKING),
                ("/users", "get", "parameters.query.cursor", "optional_parameter_added", NON_BREAKING),
                ("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_path_parameter_is_required(self):
        self.paths["/users"]["parameters"] = [{"name": "org", "in": "path"}]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            {c.kind for c in report.changes}, {"required_parameter_added"}
        )
        self.assertEqual({c.method for c in report.changes}, {"get", "post"})

    def test_additive_optional_request_field_is_non_breaking(self):
        self.post_body["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users", "post", "requestBody.application/json.nickname",
                    "optional_request_field_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"] = ["name", "email", "role"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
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
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users", "post", "requestBody.application/json.role",
                    "request_enum_narrowed", BREAKING,
                )
            ],
        )
        self.assertIn('"guest"', report.changes[0].message)

        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "guest", "owner"]
        self.assertEqual(diff_openapi(BASE, self.candidate).changes, ())

    def test_nested_request_schema_diff(self):
        address = self.post_body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users", "post", "requestBody.application/json.address.zip",
                    "required_request_field_added", BREAKING,
                )
            ],
        )

    def test_removed_nested_response_property_via_ref_is_breaking(self):
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["phone"]
        profile["properties"]["avatar"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users", "get", "responses.200.application/json[].profile.avatar",
                    "response_property_added", NON_BREAKING,
                ),
                (
                    "/users", "get", "responses.200.application/json[].profile.phone",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/users", "post", "responses.201.application/json.profile.avatar",
                    "response_property_added", NON_BREAKING,
                ),
                (
                    "/users", "post", "responses.201.application/json.profile.phone",
                    "response_property_removed", BREAKING,
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_status_codes(self):
        responses = self.paths["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "responses.400", "response_status_removed", BREAKING),
                ("/users", "post", "responses.409", "response_status_added", NON_BREAKING),
            ],
        )

    def test_recursive_schema_terminates(self):
        base = _spec(
            {"/nodes": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {"child": {"$ref": "#/components/schemas/Node"}},
                    }
                }
            },
        )
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        self.post_body["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(c, Change) for c in first.changes))

    def test_rejects_non_mapping_and_external_refs(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        self.post_body["properties"]["name"] = {"$ref": "other.yaml#/Name"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
