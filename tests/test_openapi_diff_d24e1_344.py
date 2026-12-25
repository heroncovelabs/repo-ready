import copy
import unittest

from repo_ready.openapi_diff_d24e1_344 import (
    BREAKING,
    NON_BREAKING,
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
                        "properties": {"email": {"type": "string"}, "bio": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(report):
    return [(change.severity, change.kind, change.method, change.location) for change in report.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)
        self.users = self.candidate["paths"]["/users"]
        self.post_body = self.users["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/health"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "path_removed", "", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        del self.users["get"]
        self.candidate["paths"]["/health"]["head"] = {"responses": {"200": {}}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (NON_BREAKING, "operation_added", "head", ""),
                (BREAKING, "operation_removed", "get", ""),
            ],
        )

    def test_added_path_is_not_breaking(self) -> None:
        self.candidate["paths"]["/teams"] = {"get": {}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "path_added", "", "")])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        self.users["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "tenant", "in": "header", "required": True},
            {"name": "cursor", "in": "query"},
        ]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (BREAKING, "required_parameter_added", "get", "parameter:header:tenant"),
                (NON_BREAKING, "optional_parameter_added", "get", "parameter:query:cursor"),
                (BREAKING, "parameter_became_required", "get", "parameter:query:limit"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        self.post_body["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "optional_request_field_added", "post", "request:application/json#nickname")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"] = ["name", "email", "role"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (BREAKING, "required_request_field_added", "post", "request:application/json#email"),
                (BREAKING, "request_field_became_required", "post", "request:application/json#role"),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self) -> None:
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (BREAKING, "enum_narrowed", "post", "request:application/json#role"),
                (NON_BREAKING, "enum_widened", "post", "request:application/json#role"),
            ],
        )
        self.assertIn("'guest'", report.breaking[0].message)

    def test_nested_request_schema_diff(self) -> None:
        address = self.post_body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (NON_BREAKING, "optional_request_field_added", "post",
                 "request:application/json#address.country"),
                (BREAKING, "required_request_field_added", "post",
                 "request:application/json#address.zip"),
            ],
        )

    def test_nested_response_property_changes_through_refs_and_items(self) -> None:
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["bio"]
        profile["properties"]["avatar"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (NON_BREAKING, "response_property_added", "get",
                 "response:200:application/json#[].profile.avatar"),
                (BREAKING, "response_property_removed", "get",
                 "response:200:application/json#[].profile.bio"),
                (NON_BREAKING, "response_property_added", "post",
                 "response:201:application/json#profile.avatar"),
                (BREAKING, "response_property_removed", "post",
                 "response:201:application/json#profile.bio"),
            ],
        )

    def test_response_status_codes(self) -> None:
        responses = self.users["post"]["responses"]
        del responses["400"]
        responses["409"] = {}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (BREAKING, "response_removed", "post", "response:400"),
                (NON_BREAKING, "response_added", "post", "response:409"),
            ],
        )

    def test_recursive_schema_refs_terminate(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())

    def test_output_is_deterministic_and_serialisable(self) -> None:
        del self.candidate["paths"]["/health"]
        self.post_body["required"] = ["name", "role"]
        self.users["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual([change.path for change in first.changes], ["/health", "/users", "/users"])
        self.assertEqual(
            first.changes[0].to_dict(),
            {
                "severity": BREAKING,
                "kind": "path_removed",
                "path": "/health",
                "method": "",
                "location": "",
                "message": "path /health was removed",
            },
        )

    def test_unresolved_ref_raises(self) -> None:
        self.users["post"]["responses"]["201"] = _json({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
