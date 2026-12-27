import json
import unittest

from repo_ready.openapi_diff_d27n2_052 import (
    CHANGE_KINDS,
    compareOpenApiSpecs,
)


def _doc(paths: dict, components: dict | None = None) -> dict:
    doc: dict = {"openapi": "3.0.3", "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def _body(schema: dict, required: bool | None = None) -> dict:
    body: dict = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _json_response(schema: dict) -> dict:
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report) -> list[str]:
    return [change.kind for change in report.changes]


class TestPathAndOperationChanges(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        before = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compareOpenApiSpecs(before, _doc({}))
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["path_removed"])
        self.assertEqual(report.changes[0].path, "/a")
        self.assertTrue(report.changes[0].breaking)

    def test_removed_operation_is_breaking(self) -> None:
        before = _doc({"/a": {
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        }})
        after = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["operation_removed"])
        self.assertEqual(report.changes[0].method, "delete")

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        before = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        after = _doc({
            "/a": {
                "get": {"responses": {"200": {"description": "ok"}}},
                "post": {"responses": {"201": {"description": "made"}}},
            },
            "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
        })
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["operation_added", "path_added"])

    def test_identical_documents_have_no_changes(self) -> None:
        doc = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compareOpenApiSpecs(doc, json.loads(json.dumps(doc)))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def _with_params(self, *params: dict) -> dict:
        return _doc({"/items": {"get": {
            "parameters": list(params),
            "responses": {"200": {"description": "ok"}},
        }}})

    def test_new_required_parameter_is_breaking(self) -> None:
        before = self._with_params()
        after = self._with_params({"name": "tenant", "in": "header", "required": True})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["parameter_required_added"])
        self.assertEqual(report.changes[0].subject, "header:tenant")

    def test_optional_parameter_became_required_is_breaking(self) -> None:
        before = self._with_params({"name": "q", "in": "query", "required": False})
        after = self._with_params({"name": "q", "in": "query", "required": True})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["parameter_required_added"])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        before = self._with_params()
        after = self._with_params({"name": "limit", "in": "query"})
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["parameter_added"])

    def test_removed_parameter_is_non_breaking(self) -> None:
        before = self._with_params({"name": "limit", "in": "query"})
        report = compareOpenApiSpecs(before, self._with_params())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["parameter_removed"])

    def test_path_parameter_is_always_required(self) -> None:
        before = self._with_params()
        after = self._with_params({"name": "id", "in": "path"})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["parameter_required_added"])

    def test_required_parameter_made_optional_is_non_breaking(self) -> None:
        before = self._with_params({"name": "q", "in": "query", "required": True})
        after = self._with_params({"name": "q", "in": "query", "required": False})
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes, ())


class TestRequestBodySchemas(unittest.TestCase):
    def _post(self, schema: dict, required: bool | None = None) -> dict:
        op: dict = {"responses": {"201": {"description": "created"}}}
        op["requestBody"] = _body(schema, required)
        return _doc({"/users": {"post": op}})

    def test_newly_required_request_field_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_field_required_added"])
        self.assertEqual(report.changes[0].subject, "body.email")

    def test_existing_optional_field_made_required_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_field_required_added"])

    def test_additive_optional_field_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "nickname": {"type": "string"},
            },
        })
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_field_added"])
        self.assertEqual(report.changes[0].subject, "body.nickname")

    def test_request_body_becoming_required_is_breaking(self) -> None:
        schema = {"type": "object", "properties": {}}
        before = self._post(schema)
        after = self._post(schema, required=True)
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_body_required_added"])

    def test_removed_request_field_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"},
        }})
        after = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_field_removed"])


class TestResponses(unittest.TestCase):
    def _get(self, responses: dict) -> dict:
        return _doc({"/users/{id}": {"get": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "responses": responses,
        }}})

    def test_removed_status_code_is_breaking(self) -> None:
        before = self._get({
            "200": {"description": "ok"},
            "404": {"description": "missing"},
        })
        after = self._get({"200": {"description": "ok"}})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["response_removed"])
        self.assertEqual(report.changes[0].subject, "404")

    def test_added_status_code_is_non_breaking(self) -> None:
        before = self._get({"200": {"description": "ok"}})
        after = self._get({
            "200": {"description": "ok"},
            "304": {"description": "not modified"},
        })
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["response_added"])

    def test_removed_response_property_is_breaking(self) -> None:
        before = self._get({"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"}, "email": {"type": "string"},
        }})})
        after = self._get({"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"},
        }})})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["response_field_removed"])
        self.assertEqual(report.changes[0].subject, "200.body.email")

    def test_added_response_property_is_non_breaking(self) -> None:
        before = self._get({"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"},
        }})})
        after = self._get({"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"}, "createdAt": {"type": "string"},
        }})})
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["response_field_added"])


class TestEnumsAndTypes(unittest.TestCase):
    def _status(self, schema: dict) -> dict:
        return _doc({"/orders": {"post": {
            "requestBody": _body(schema),
            "responses": {"201": {"description": "created"}},
        }}})

    def test_narrowed_enum_is_breaking(self) -> None:
        before = self._status({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open", "closed", "pending"]},
        }})
        after = self._status({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open", "closed"]},
        }})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["enum_narrowed"])
        self.assertIn('["pending"]', report.changes[0].message)

    def test_widened_enum_is_non_breaking(self) -> None:
        before = self._status({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]},
        }})
        after = self._status({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open", "closed"]},
        }})
        report = compareOpenApiSpecs(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["enum_widened"])

    def test_type_change_is_breaking(self) -> None:
        before = self._status({"type": "object", "properties": {
            "amount": {"type": "integer"},
        }})
        after = self._status({"type": "object", "properties": {
            "amount": {"type": "string"},
        }})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["type_changed"])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_required_field_is_breaking(self) -> None:
        before = _doc({"/p": {"put": {
            "requestBody": _body({"type": "object", "properties": {
                "address": {"type": "object", "properties": {
                    "zip": {"type": "string"},
                }},
            }}),
            "responses": {"200": {"description": "ok"}},
        }}})
        after = _doc({"/p": {"put": {
            "requestBody": _body({"type": "object", "properties": {
                "address": {"type": "object", "properties": {
                    "zip": {"type": "string"},
                    "country": {"type": "string"},
                }, "required": ["country"]},
            }}),
            "responses": {"200": {"description": "ok"}},
        }}})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_field_required_added"])
        self.assertEqual(report.changes[0].subject, "body.address.country")

    def test_array_items_are_compared(self) -> None:
        before = _doc({"/l": {"get": {"responses": {"200": _json_response({
            "type": "array",
            "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "name": {"type": "string"},
            }},
        })}}}})
        after = _doc({"/l": {"get": {"responses": {"200": _json_response({
            "type": "array",
            "items": {"type": "object", "properties": {"id": {"type": "string"}}},
        })}}}})
        report = compareOpenApiSpecs(before, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["response_field_removed"])
        self.assertEqual(report.changes[0].subject, "200.body[].name")

    def test_local_refs_are_resolved_in_each_document(self) -> None:
        def make(extra_required: list) -> dict:
            return _doc(
                {"/u": {"post": {
                    "requestBody": {"$ref": "#/components/requestBodies/User"},
                    "responses": {"201": {"description": "created"}},
                }}},
                components={
                    "requestBodies": {"User": _body({"$ref": "#/components/schemas/User"})},
                    "schemas": {"User": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                        "required": extra_required,
                    }},
                },
            )

        report = compareOpenApiSpecs(make([]), make(["age"]))
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_field_required_added"])
        self.assertEqual(report.changes[0].subject, "body.age")

    def test_recursive_schema_terminates(self) -> None:
        def make(extra: dict) -> dict:
            node = {"type": "object", "properties": {"value": {"type": "string"}}}
            node["properties"].update(extra)
            node["properties"]["child"] = {"$ref": "#/components/schemas/Node"}
            return _doc(
                {"/t": {"post": {
                    "requestBody": _body({"$ref": "#/components/schemas/Node"}),
                    "responses": {"200": {"description": "ok"}},
                }}},
                components={"schemas": {"Node": node}},
            )

        report = compareOpenApiSpecs(make({}), make({"label": {"type": "string"}}))
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), ["request_field_added"])


class TestDeterminismAndInput(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        before = _doc({
            "/b": {"get": {"responses": {"200": {"description": "ok"}, "500": {"description": "x"}}}},
            "/a": {"get": {"responses": {"200": {"description": "ok"}}}},
        })
        after = _doc({"/b": {"get": {"responses": {"200": {"description": "ok"}}}}})
        first = compareOpenApiSpecs(before, after)
        second = compareOpenApiSpecs(json.dumps(before), json.dumps(after))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.kind) for c in first.changes],
            [("/a", "path_removed"), ("/b", "response_removed")],
        )

    def test_to_dict_contains_verdict_and_changes(self) -> None:
        report = compareOpenApiSpecs(
            _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}}),
            _doc({}),
        )
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        json.dumps(data)

    def test_every_reported_kind_is_known(self) -> None:
        self.assertIn("request_field_required_added", CHANGE_KINDS)
        self.assertIn("response_field_removed", CHANGE_KINDS)

    def test_rejects_non_object_documents(self) -> None:
        with self.assertRaises(TypeError):
            compareOpenApiSpecs([], _doc({}))
        with self.assertRaises(ValueError):
            compareOpenApiSpecs("{not json", _doc({}))

    def test_rejects_non_local_refs(self) -> None:
        before = _doc({"/a": {"post": {
            "requestBody": {"$ref": "other.yaml#/Body"},
            "responses": {"200": {"description": "ok"}},
        }}})
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(before, before)


if __name__ == "__main__":
    unittest.main()
