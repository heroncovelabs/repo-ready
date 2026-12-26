import copy
import unittest

from repo_ready.openapi_diff_d25o6b_026 import ChangeRecord, OpenApiDiffReport, diff_openapi


def _doc(paths=None, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components:
        doc["components"] = components
    return doc


def _op(*, params=None, body=None, responses=None):
    op = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    if body is not None:
        op["requestBody"] = {"content": {"application/json": {"schema": body}}}
    return op


def _resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _base():
    return _doc({
        "/pets": {
            "get": _op(params=[{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                       responses={"200": _resp({"type": "object", "properties": {"id": {"type": "integer"}}})}),
            "post": _op(body={"type": "object", "required": ["name"],
                              "properties": {"name": {"type": "string"}}},
                        responses={"201": _resp({"type": "object", "properties": {"id": {"type": "integer"}}})}),
        },
        "/pets/{id}": {
            "delete": _op(responses={"204": {"description": "gone"}}),
        },
    })


def _kinds(report, breaking=None):
    return [(c.section, c.kind, c.subject) for c in report.changes
            if breaking is None or c.breaking is breaking]


class TestIdentityAndGate(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)

    def test_has_breaking_changes_is_bool_true_when_any_breaking(self):
        cand = _base()
        del cand["paths"]["/pets/{id}"]
        report = diff_openapi(_base(), cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in report.changes))

    def test_non_breaking_only_gate_is_false(self):
        cand = _base()
        cand["paths"]["/owners"] = {"get": _op()}
        report = diff_openapi(_base(), cand)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(len(report.non_breaking_changes), len(report.changes))

    def test_changes_sorted_and_independent_of_key_order(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"].append({"name": "zz", "in": "query", "required": True})
        cand["paths"]["/pets/{id}"]["delete"]["parameters"] = [{"name": "a", "in": "query", "required": True}]
        del cand["paths"]["/pets"]["post"]
        forward = diff_openapi(_base(), cand)
        reordered_base = dict(reversed(list(_base().items())))
        reordered_cand = copy.deepcopy(cand)
        reordered_cand["paths"] = dict(reversed(list(cand["paths"].items())))
        self.assertEqual(forward, diff_openapi(reordered_base, reordered_cand))
        self.assertEqual(list(forward.changes), sorted(forward.changes, key=ChangeRecord.sort_key))

    def test_rejects_non_mapping_input(self):
        with self.assertRaises(TypeError):
            diff_openapi("{}", _base())

    def test_external_ref_is_rejected(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"][0] = {"$ref": "other.yaml#/limit"}
        with self.assertRaises(ValueError):
            diff_openapi(_base(), cand)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        cand = _base()
        del cand["paths"]["/pets/{id}"]
        report = diff_openapi(_base(), cand)
        self.assertEqual(report.changes[0].kind, "removed")
        self.assertEqual(report.changes[0].section, "path")
        self.assertTrue(report.changes[0].breaking)

    def test_removed_method_is_breaking(self):
        cand = _base()
        del cand["paths"]["/pets"]["post"]
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [("operation", "removed", "")])
        self.assertEqual(report.changes[0].method, "post")

    def test_removed_status_code_is_breaking(self):
        cand = _base()
        del cand["paths"]["/pets/{id}"]["delete"]["responses"]["204"]
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [("response", "removed", "204")])

    def test_removed_parameter_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"] = []
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [("parameter", "removed", "query:limit")])

    def test_removed_request_field_is_breaking(self):
        cand = _base()
        del cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]
        report = diff_openapi(_base(), cand)
        self.assertIn(("request_field", "removed", "body:application/json.name"), _kinds(report, breaking=True))

    def test_removed_response_property_is_breaking(self):
        cand = _base()
        del cand["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True),
                         [("response_property", "removed", "200:application/json.id")])


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"].append({"name": "tenant", "in": "header", "required": True})
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [("parameter", "required_added", "header:tenant")])

    def test_optional_parameter_became_required_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [("parameter", "became_required", "query:limit")])

    def test_path_parameter_is_always_required(self):
        base = _doc({"/a/{id}": {"get": _op(params=[{"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        cand = _doc({"/a/{id}": {"get": _op(params=[{"name": "id", "in": "path", "required": True,
                                                    "schema": {"type": "string"}}])}})
        self.assertEqual(diff_openapi(base, cand).changes, ())

    def test_new_optional_parameter_is_non_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=False), [("parameter", "added", "query:offset")])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_became_optional_is_non_breaking(self):
        base = _base()
        base["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(base, _base())
        self.assertEqual(_kinds(report), [("parameter", "became_optional", "query:limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_are_inherited_and_overridable(self):
        base = _doc({"/a": {
            "parameters": [{"name": "k", "in": "query", "schema": {"type": "string"}}],
            "get": _op(),
        }})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["parameters"] = [{"name": "k", "in": "query", "required": True,
                                                    "schema": {"type": "string"}}]
        self.assertEqual(_kinds(diff_openapi(base, cand)), [("parameter", "became_required", "query:k")])


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        cand = _base()
        cand["paths"]["/owners"] = {"get": _op()}
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report), [("path", "added", "")])
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["put"] = _op()
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report), [("operation", "added", "")])
        self.assertEqual(report.changes[0].method, "put")
        self.assertFalse(report.has_breaking_changes)

    def test_added_status_code_is_non_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "missing"}
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report), [("response", "added", "404")])
        self.assertFalse(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["name"] = {"type": "string"}
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report), [("response_property", "added", "200:application/json.name")])
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_request_field_is_non_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["tag"] = {"type": "string"}
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report), [("request_field", "added", "body:application/json.tag")])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        cand = _base()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["tag"] = {"type": "string"}
        schema["required"].append("tag")
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True),
                         [("request_field", "required_added", "body:application/json.tag")])

    def test_request_field_became_optional_is_non_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = []
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report), [("request_field", "became_optional", "body:application/json.name")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_became_required_is_breaking(self):
        cand = _base()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["tag"] = {"type": "string"}
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=False), [("request_field", "added", "body:application/json.tag")])
        schema["required"] = ["name", "tag"]
        report = diff_openapi(_base(), cand)
        self.assertIn(("request_field", "required_added", "body:application/json.tag"), _kinds(report, breaking=True))

    def test_response_property_became_required_is_non_breaking(self):
        cand = _base()
        schema = cand["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["required"] = ["id"]
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report), [("response_property", "became_required", "200:application/json.id")])
        self.assertFalse(report.has_breaking_changes)

    def test_response_property_became_optional_is_breaking(self):
        base = _base()
        base["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["required"] = ["id"]
        report = diff_openapi(base, _base())
        self.assertEqual(_kinds(report, breaking=True),
                         [("response_property", "became_optional", "200:application/json.id")])


class TestEnumsAndTypes(unittest.TestCase):
    def test_enum_value_added_to_request_field_is_non_breaking(self):
        base = _base()
        base["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["a", "b"]
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["a", "b", "c"]
        report = diff_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field", "enum_widened", "body:application/json.name")])
        self.assertFalse(report.has_breaking_changes)

    def test_enum_value_added_to_parameter_is_non_breaking(self):
        base = _base()
        base["paths"]["/pets"]["get"]["parameters"][0]["schema"] = {"type": "string", "enum": ["x"]}
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["get"]["parameters"][0]["schema"]["enum"].append("y")
        self.assertFalse(diff_openapi(base, cand).has_breaking_changes)

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"][0]["schema"]["enum"] = [1, 2]
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [("parameter", "enum_added", "query:limit")])

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["a"]
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [("request_field", "enum_added", "body:application/json.name")])

    def test_enum_value_removed_is_breaking_for_request_and_response(self):
        base = _base()
        base["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["a", "b"]
        base["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]["enum"] = [1, 2]
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["a"]
        cand["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]["enum"] = [1]
        report = diff_openapi(base, cand)
        self.assertEqual(_kinds(report, breaking=True), [
            ("response_property", "enum_narrowed", "200:application/json.id"),
            ("request_field", "enum_narrowed", "body:application/json.name"),
        ])

    def test_enum_added_to_response_property_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]["enum"] = [1]
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True),
                         [("response_property", "enum_added", "200:application/json.id")])

    def test_enum_dropped_entirely_is_non_breaking(self):
        base = _base()
        base["paths"]["/pets"]["get"]["parameters"][0]["schema"] = {"type": "integer", "enum": [1]}
        cand = _base()
        report = diff_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter", "enum_removed", "query:limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_type_change_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["type"] = "integer"
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True), [
            ("parameter", "type_changed", "query:limit"),
            ("request_field", "type_changed", "body:application/json.name"),
        ])
        self.assertIn("'integer'", report.breaking_changes[1].detail)

    def test_response_property_type_change_is_breaking(self):
        cand = _base()
        cand["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]["type"] = "string"
        report = diff_openapi(_base(), cand)
        self.assertEqual(_kinds(report, breaking=True),
                         [("response_property", "type_changed", "200:application/json.id")])


class TestNestedSchemas(unittest.TestCase):
    def _nested(self):
        return {"type": "object", "properties": {
            "address": {"type": "object", "required": ["zip"], "properties": {
                "zip": {"type": "string"},
                "city": {"type": "string"},
            }},
            "tags": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}}}},
        }}

    def _with_nested(self, schema):
        doc = _base()
        doc["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"] = schema
        return doc

    def test_nested_object_field_removed_is_breaking(self):
        cand_schema = self._nested()
        del cand_schema["properties"]["address"]["properties"]["city"]
        report = diff_openapi(self._with_nested(self._nested()), self._with_nested(cand_schema))
        self.assertEqual(_kinds(report, breaking=True),
                         [("request_field", "removed", "body:application/json.address.city")])

    def test_nested_required_field_added_is_breaking(self):
        cand_schema = self._nested()
        cand_schema["properties"]["address"]["properties"]["country"] = {"type": "string"}
        cand_schema["properties"]["address"]["required"].append("country")
        report = diff_openapi(self._with_nested(self._nested()), self._with_nested(cand_schema))
        self.assertEqual(_kinds(report, breaking=True),
                         [("request_field", "required_added", "body:application/json.address.country")])

    def test_nested_optional_field_added_is_non_breaking(self):
        cand_schema = self._nested()
        cand_schema["properties"]["address"]["properties"]["note"] = {"type": "string"}
        report = diff_openapi(self._with_nested(self._nested()), self._with_nested(cand_schema))
        self.assertEqual(_kinds(report), [("request_field", "added", "body:application/json.address.note")])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_array_item_schema_diff_is_reported(self):
        cand_schema = self._nested()
        cand_schema["properties"]["tags"]["items"]["properties"]["label"]["type"] = "integer"
        cand_schema["properties"]["tags"]["items"]["properties"]["color"] = {"type": "string"}
        report = diff_openapi(self._with_nested(self._nested()), self._with_nested(cand_schema))
        self.assertEqual(_kinds(report), [
            ("request_field", "added", "body:application/json.tags[].color"),
            ("request_field", "type_changed", "body:application/json.tags[].label"),
        ])
        self.assertEqual([c.breaking for c in report.changes], [False, True])

    def test_ref_schemas_are_resolved_and_diffed(self):
        base = _doc(
            {"/pets": {"post": _op(body={"$ref": "#/components/schemas/Pet"})}},
            schemas={"Pet": {"type": "object", "properties": {"name": {"type": "string"}}}},
        )
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Pet"]["properties"]["name"]["type"] = "integer"
        report = diff_openapi(base, cand)
        self.assertEqual(_kinds(report, breaking=True),
                         [("request_field", "type_changed", "body:application/json.name")])

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"name": {"type": "string"},
                                                  "child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc({"/n": {"post": _op(body={"$ref": "#/components/schemas/Node"})}},
                    schemas={"Node": node})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"]["type"] = "integer"
        report = diff_openapi(base, cand)
        self.assertEqual(_kinds(report, breaking=True),
                         [("request_field", "type_changed", "body:application/json.name")])


if __name__ == "__main__":
    unittest.main()
