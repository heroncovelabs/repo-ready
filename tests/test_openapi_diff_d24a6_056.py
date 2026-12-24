import copy
import unittest

from repo_ready.openapi_diff_d24a6_056 import (
    BREAKING,
    CHANGE_SEVERITY,
    NON_BREAKING,
    ChangeRecord,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, **extra):
    return {"content": {"application/json": {"schema": schema}}, **extra}


BASE = _spec(
    {
        "/orders": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json_body(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "status": {"type": "string"},
                                },
                            },
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json_body({"$ref": "#/components/schemas/NewOrder"}),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/orders/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "NewOrder": {
                "type": "object",
                "required": ["sku"],
                "properties": {
                    "sku": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                    "shipping": {"$ref": "#/components/schemas/Address"},
                },
            },
            "Address": {
                "type": "object",
                "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
            },
        }
    },
)


def _kinds(report):
    return [(c.kind, c.path, c.method, c.target) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/orders/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("path_removed", "/orders/{id}", None, "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/orders/{id}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("method_removed", "/orders/{id}", "delete", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/orders"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("response_status_removed", "/orders", "post", "response 400")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_nested_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/orders"]["get"]["responses"]["200"]["content"]
        del schema["application/json"]["schema"]["items"]["properties"]["status"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "response_property_removed", "/orders", "get",
                    "response 200 application/json:[].status",
                )
            ],
        )
        self.assertTrue(report.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/orders"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("required_parameter_added", "/orders", "get", "header:X-Tenant")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/orders"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("parameter_became_required", "/orders", "get", "query:limit")]
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/orders"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("optional_parameter_added", "/orders", "get", "query:q")]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_applies_to_every_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/orders/{id}"]["parameters"].append(
            {"name": "v", "in": "query", "required": True}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("required_parameter_added", "/orders/{id}", "get", "query:v"),
                ("required_parameter_added", "/orders/{id}", "delete", "query:v"),
            ],
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewOrder"]["properties"]["note"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("optional_request_field_added", "/orders", "post", "request application/json:note")],
        )
        self.assertEqual(report.changes[0].severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["components"]["schemas"]["NewOrder"]
        schema["properties"]["quantity"] = {"type": "integer"}
        schema["required"].append("quantity")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "required_request_field_added", "/orders", "post",
                    "request application/json:quantity",
                )
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewOrder"]["required"].append("priority")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "request_field_became_required", "/orders", "post",
                    "request application/json:priority",
                )
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        candidate = copy.deepcopy(BASE)
        priority = candidate["components"]["schemas"]["NewOrder"]["properties"]["priority"]
        priority["enum"] = ["low", "normal", "urgent"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.severity) for c in report.changes],
            [("enum_narrowed", BREAKING), ("enum_widened", NON_BREAKING)],
        )
        self.assertIn("'high'", report.changes[0].message)
        self.assertTrue(report.has_breaking_changes)

    def test_nested_schema_diff_through_refs(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["Address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["geo"] = {
            "type": "object",
            "properties": {"lat": {"type": "number"}},
        }
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["Address"]["properties"]["geo"] = {
            "type": "object",
            "properties": {},
        }
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "optional_request_field_added", "/orders", "post",
                    "request application/json:shipping.geo.lat",
                ),
                (
                    "required_request_field_added", "/orders", "post",
                    "request application/json:shipping.zip",
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        base = _spec(
            {"/tree": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"})}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [("optional_request_field_added", "/tree", "post", "request application/json:name")],
        )


class TestAdditions(unittest.TestCase):
    def test_added_path_method_status_and_property_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {}}
        candidate["paths"]["/orders/{id}"]["patch"] = {}
        candidate["paths"]["/orders"]["post"]["responses"]["409"] = {"description": "conflict"}
        items = candidate["paths"]["/orders"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        items["properties"]["total"] = {"type": "number"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("path_added", "/health", None, ""),
                (
                    "response_property_added", "/orders", "get",
                    "response 200 application/json:[].total",
                ),
                ("response_status_added", "/orders", "post", "response 409"),
                ("method_added", "/orders/{id}", "patch", ""),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestReport(unittest.TestCase):
    def test_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/orders/{id}"]
        del candidate["paths"]["/orders"]["post"]["responses"]["201"]
        candidate["paths"]["/orders"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/a"] = {"get": {}}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            _kinds(first),
            [
                ("path_added", "/a", None, ""),
                ("parameter_became_required", "/orders", "get", "query:limit"),
                ("response_status_removed", "/orders", "post", "response 201"),
                ("path_removed", "/orders/{id}", None, ""),
            ],
        )
        self.assertEqual(len(first.breaking), 3)
        self.assertEqual(len(first.non_breaking), 1)

    def test_to_dict(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/orders/{id}"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")
        self.assertEqual(payload["changes"][0]["severity"], BREAKING)

    def test_every_kind_has_a_known_severity(self) -> None:
        self.assertTrue(set(CHANGE_SEVERITY.values()) <= {BREAKING, NON_BREAKING})
        record = ChangeRecord("path_removed", BREAKING, "/x", None, "", "m")
        self.assertTrue(record.is_breaking)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})
        with self.assertRaises(ValueError):
            diff_openapi(
                _spec({"/x": {"get": {}}}),
                _spec({"/x": {"get": {"parameters": [{"$ref": "other.yaml#/p"}]}}}),
            )


if __name__ == "__main__":
    unittest.main()
