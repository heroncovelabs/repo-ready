import copy
import unittest

from repo_ready.openapi_diff_d25o1_145 import (
    BREAKING,
    NON_BREAKING,
    OpenApiDiffReport,
    compare_openapi,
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
                        {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/User"},
                        }
                    )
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
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _records(report):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = compare_openapi(BASE, _candidate())
        self.assertEqual(report, OpenApiDiffReport(()))
        self.assertFalse(report.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(compare_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi("{}", BASE)
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [(BREAKING, "path_removed", "/users/{id}", None, "")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "operation_removed", "/users/{id}", "delete", "")],
        )

    def test_removed_status_code(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "response_removed", "/users", "post", "response 400")],
        )

    def test_removed_response_property(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (BREAKING, "response_property_removed", "/users", "get",
                 "response 200 application/json body[].name"),
                (BREAKING, "response_property_removed", "/users", "post",
                 "response 201 application/json body.name"),
                (BREAKING, "response_property_removed", "/users/{id}", "get",
                 "response 200 application/json body.name"),
            ],
        )

    def test_additions_are_non_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"] = {"get": {}}
        candidate["paths"]["/users/{id}"]["patch"] = {}
        candidate["paths"]["/users/{id}"]["delete"]["responses"]["404"] = {}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                (NON_BREAKING, "path_added", "/health", None, ""),
                (NON_BREAKING, "response_added", "/users/{id}", "delete", "response 404"),
                (NON_BREAKING, "operation_added", "/users/{id}", "patch", ""),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "required_parameter_added", "/users", "get", "parameter header X-Tenant")],
        )

    def test_optional_parameter_becomes_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "parameter_became_required", "/users", "get", "parameter query limit")],
        )
        self.assertIn("now required", report.changes[0].message)

    def test_new_optional_parameter_and_relaxed_parameter(self) -> None:
        base = _candidate()
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = compare_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [
                (NON_BREAKING, "parameter_became_optional", "/users", "get",
                 "parameter query limit"),
                (NON_BREAKING, "optional_parameter_added", "/users", "get", "parameter query q"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_and_refs(self) -> None:
        candidate = _candidate()
        candidate["components"]["parameters"] = {
            "Fields": {"name": "fields", "in": "query", "required": True}
        }
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"$ref": "#/components/parameters/Fields"}
        )
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (BREAKING, "required_parameter_added", "/users/{id}", "get",
                 "parameter query fields"),
                (BREAKING, "required_parameter_added", "/users/{id}", "delete",
                 "parameter query fields"),
            ],
        )


class TestRequestSchema(unittest.TestCase):
    def _body(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = _candidate()
        self._body(candidate)["properties"]["email"] = {"type": "string"}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [(NON_BREAKING, "request_optional_field_added", "/users", "post",
              "request application/json body.email")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = _candidate()
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "request_required_field_added", "/users", "post",
              "request application/json body.email")],
        )

    def test_existing_field_becomes_required(self) -> None:
        candidate = _candidate()
        self._body(candidate)["required"].append("role")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "request_field_became_required", "/users", "post",
              "request application/json body.role")],
        )

    def test_narrowed_and_widened_enums(self) -> None:
        narrowed = _candidate()
        self._body(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        widened = _candidate()
        self._body(widened)["properties"]["role"]["enum"].append("owner")
        location = "request application/json body.role"
        self.assertEqual(
            _records(compare_openapi(BASE, narrowed)),
            [(BREAKING, "enum_narrowed", "/users", "post", location)],
        )
        self.assertEqual(
            _records(compare_openapi(BASE, widened)),
            [(NON_BREAKING, "enum_widened", "/users", "post", location)],
        )

    def test_type_change(self) -> None:
        candidate = _candidate()
        self._body(candidate)["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "type_changed", "/users", "post", "request application/json body.name")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_fields(self) -> None:
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["country"] = {"type": "string"}
        del address["properties"]["zip"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (BREAKING, "request_field_became_required", "/users", "post",
                 "request application/json body.address.city"),
                (NON_BREAKING, "request_optional_field_added", "/users", "post",
                 "request application/json body.address.country"),
                (NON_BREAKING, "request_field_removed", "/users", "post",
                 "request application/json body.address.zip"),
            ],
        )

    def test_nested_response_properties_through_ref_and_items(self) -> None:
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["links"] = {"type": "array", "items": {"type": "string"}}
        records = _records(compare_openapi(BASE, candidate))
        self.assertIn(
            (BREAKING, "response_property_removed", "/users", "get",
             "response 200 application/json body[].profile.avatar"),
            records,
        )
        self.assertIn(
            (NON_BREAKING, "response_property_added", "/users/{id}", "get",
             "response 200 application/json body.profile.links"),
            records,
        )
        self.assertEqual(len(records), 6)

    def test_recursive_schema_terminates(self) -> None:
        def spec(extra):
            node = {
                "type": "object",
                "properties": {"child": {"$ref": "#/components/schemas/Node"}, **extra},
            }
            return {
                "paths": {"/tree": {"get": {"responses": {"200": _json(
                    {"$ref": "#/components/schemas/Node"}
                )}}}},
                "components": {"schemas": {"Node": node}},
            }

        report = compare_openapi(spec({"label": {"type": "string"}}), spec({}))
        self.assertEqual(
            _records(report),
            [(BREAKING, "response_property_removed", "/tree", "get",
              "response 200 application/json body.label")],
        )


class TestDeterminism(unittest.TestCase):
    def test_order_is_independent_of_insertion_order(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["components"]["schemas"]["User"]["properties"].pop("id")
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        first = compare_openapi(BASE, candidate)
        self.assertEqual(first, compare_openapi(BASE, reordered))
        keys = [(c.path, c.method or "", c.location) for c in first.changes]
        self.assertEqual(keys[0], ("/users", "get", "parameter query limit"))
        self.assertEqual(first.changes[-1].kind, "operation_removed")

    def test_to_dict(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        payload = compare_openapi(BASE, candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")
        self.assertEqual(payload["changes"][0]["severity"], BREAKING)


if __name__ == "__main__":
    unittest.main()
