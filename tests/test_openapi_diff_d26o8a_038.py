import unittest

from repo_ready.openapi_diff_d26o8a_038 import (
    BREAKING,
    NON_BREAKING,
    diff_openapi,
)


def spec(paths=None, version="3.0.3"):
    return {"openapi": version, "paths": paths or {}}


def op(**extra):
    base = {"responses": {"200": {"description": "ok"}}}
    base.update(extra)
    return base


def kinds(report):
    return [(c.kind, c.severity) for c in report.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        s = spec({"/pets": {"get": op()}})
        report = diff_openapi(s, s)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = spec({"/pets": {"get": op()}, "/owners": {"get": op()}})
        cand = spec({"/pets": {"get": op()}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("path-removed", BREAKING)])
        self.assertEqual(report.changes[0].path, "/owners")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = spec({"/pets": {"get": op(), "delete": op()}})
        cand = spec({"/pets": {"get": op()}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("operation-removed", BREAKING)])
        self.assertEqual(report.changes[0].method, "delete")

    def test_added_path_and_operation_are_non_breaking(self):
        base = spec({"/pets": {"get": op()}})
        cand = spec({"/pets": {"get": op(), "post": op()}, "/owners": {"get": op()}})
        report = diff_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("path-added", NON_BREAKING), ("operation-added", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_deterministically(self):
        base = spec({"/b": {"get": op()}, "/a": {"get": op()}})
        cand = spec({})
        report = diff_openapi(base, cand)
        self.assertEqual([c.path for c in report.changes], ["/a", "/b"])

    def test_breaking_property_exposes_only_breaking_changes(self):
        base = spec({"/pets": {"get": op()}})
        cand = spec({"/pets": {"get": op()}, "/x": {"get": op()}})
        report = diff_openapi(base, cand)
        self.assertEqual(report.breaking, ())


class TestParameters(unittest.TestCase):
    def test_removed_parameter_is_breaking(self):
        base = spec({"/pets": {"get": op(parameters=[
            {"name": "limit", "in": "query", "required": False}])}})
        cand = spec({"/pets": {"get": op()}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter-removed", BREAKING)])

    def test_new_required_parameter_is_breaking(self):
        base = spec({"/pets": {"get": op()}})
        cand = spec({"/pets": {"get": op(parameters=[
            {"name": "tenant", "in": "header", "required": True}])}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter-required-added", BREAKING)])
        self.assertEqual(report.changes[0].location, "param:header:tenant")

    def test_new_optional_parameter_is_non_breaking(self):
        base = spec({"/pets": {"get": op()}})
        cand = spec({"/pets": {"get": op(parameters=[
            {"name": "limit", "in": "query"}])}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter-added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        base = spec({"/pets": {"get": op(parameters=[
            {"name": "limit", "in": "query", "required": False}])}})
        cand = spec({"/pets": {"get": op(parameters=[
            {"name": "limit", "in": "query", "required": True}])}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter-required-changed", BREAKING)])

    def test_required_parameter_becoming_optional_is_non_breaking(self):
        base = spec({"/pets": {"get": op(parameters=[
            {"name": "limit", "in": "query", "required": True}])}})
        cand = spec({"/pets": {"get": op(parameters=[
            {"name": "limit", "in": "query", "required": False}])}})
        report = diff_openapi(base, cand)
        self.assertEqual(report.changes, ())

    def test_same_name_different_location_is_a_different_parameter(self):
        base = spec({"/pets": {"get": op(parameters=[
            {"name": "id", "in": "query"}])}})
        cand = spec({"/pets": {"get": op(parameters=[
            {"name": "id", "in": "path", "required": True}])}})
        report = diff_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("parameter-removed", BREAKING), ("parameter-required-added", BREAKING)],
        )


class TestRequestBody(unittest.TestCase):
    @staticmethod
    def body(schema, required=None):
        rb = {"content": {"application/json": {"schema": schema}}}
        if required is not None:
            rb["required"] = required
        return op(requestBody=rb)

    def test_new_required_request_field_is_breaking(self):
        base = spec({"/pets": {"post": self.body(
            {"type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = spec({"/pets": {"post": self.body(
            {"type": "object",
             "properties": {"name": {"type": "string"},
                            "tag": {"type": "string"}},
             "required": ["tag"]})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-field-required-added", BREAKING)])
        self.assertEqual(
            report.changes[0].location,
            "requestBody:application/json.tag",
        )

    def test_additive_optional_request_field_is_non_breaking(self):
        base = spec({"/pets": {"post": self.body(
            {"type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = spec({"/pets": {"post": self.body(
            {"type": "object",
             "properties": {"name": {"type": "string"},
                            "nickname": {"type": "string"}}})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-field-added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_breaking(self):
        base = spec({"/pets": {"post": self.body(
            {"type": "object",
             "properties": {"name": {"type": "string"},
                            "age": {"type": "integer"}}})}})
        cand = spec({"/pets": {"post": self.body(
            {"type": "object", "properties": {"name": {"type": "string"}}})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-field-removed", BREAKING)])

    def test_existing_field_becoming_required_is_breaking(self):
        base = spec({"/pets": {"post": self.body(
            {"type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = spec({"/pets": {"post": self.body(
            {"type": "object", "properties": {"name": {"type": "string"}},
             "required": ["name"]})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-field-required-added", BREAKING)])

    def test_request_body_becoming_required_is_breaking(self):
        schema = {"type": "object", "properties": {}}
        base = spec({"/pets": {"post": self.body(schema, required=False)}})
        cand = spec({"/pets": {"post": self.body(schema, required=True)}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-body-required-added", BREAKING)])

    def test_removed_request_media_type_is_breaking(self):
        base = spec({"/pets": {"post": op(requestBody={"content": {
            "application/json": {"schema": {}},
            "application/xml": {"schema": {}}}})}})
        cand = spec({"/pets": {"post": op(requestBody={"content": {
            "application/json": {"schema": {}}}})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-media-removed", BREAKING)])
        self.assertEqual(report.changes[0].location,
                         "requestBody:application/xml")

    def test_added_request_body_is_non_breaking(self):
        base = spec({"/pets": {"post": op()}})
        cand = spec({"/pets": {"post": self.body({"type": "object"})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-body-added", NON_BREAKING)])


class TestResponses(unittest.TestCase):
    def test_removed_response_status_is_breaking(self):
        base = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "missing"}}}}})
        cand = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("response-removed", BREAKING)])
        self.assertEqual(report.changes[0].location, "response:404")

    def test_added_response_status_is_non_breaking(self):
        base = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}}}}})
        cand = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "503": {"description": "down"}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("response-added", NON_BREAKING)])

    def test_removed_response_property_is_breaking(self):
        base = spec({"/pets": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"type": "object", "properties": {
                "id": {"type": "integer"}, "name": {"type": "string"}}}}}}}}}})
        cand = spec({"/pets": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"type": "object", "properties": {
                "id": {"type": "integer"}}}}}}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("response-property-removed", BREAKING)])
        self.assertEqual(report.changes[0].location,
                         "response:200:application/json.name")

    def test_added_response_property_is_non_breaking(self):
        base = spec({"/pets": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"type": "object", "properties": {
                "id": {"type": "integer"}}}}}}}}}})
        cand = spec({"/pets": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"type": "object", "properties": {
                "id": {"type": "integer"}, "tag": {"type": "string"}}}}}}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("response-property-added", NON_BREAKING)])

    def test_removed_response_media_type_is_breaking(self):
        base = spec({"/pets": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {}},
            "text/csv": {"schema": {}}}}}}}})
        cand = spec({"/pets": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {}}}}}}}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("response-media-removed", BREAKING)])


class TestEnumsAndNestedSchemas(unittest.TestCase):
    @staticmethod
    def status_spec(enum):
        return spec({"/pets": {"get": op(parameters=[{
            "name": "status", "in": "query",
            "schema": {"type": "string", "enum": enum}}])}})

    def test_narrowed_enum_is_breaking(self):
        base = self.status_spec(["open", "closed", "pending"])
        cand = self.status_spec(["open", "closed"])
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("enum-narrowed", BREAKING)])
        self.assertIn("'pending'", report.changes[0].message)

    def test_widened_enum_is_non_breaking(self):
        base = self.status_spec(["open"])
        cand = self.status_spec(["open", "closed"])
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("enum-widened", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_request_object_field_removed_is_breaking(self):
        base = spec({"/pets": {"post": op(requestBody={"content": {
            "application/json": {"schema": {"type": "object", "properties": {
                "owner": {"type": "object", "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"}}}}}}}})}})
        cand = spec({"/pets": {"post": op(requestBody={"content": {
            "application/json": {"schema": {"type": "object", "properties": {
                "owner": {"type": "object", "properties": {
                    "name": {"type": "string"}}}}}}}})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-field-removed", BREAKING)])
        self.assertEqual(report.changes[0].location,
                         "requestBody:application/json.owner.email")

    def test_nested_new_required_field_in_array_items_is_breaking(self):
        base = spec({"/pets": {"post": op(requestBody={"content": {
            "application/json": {"schema": {"type": "array", "items": {
                "type": "object", "properties": {"id": {"type": "integer"}}}}}}})}})
        cand = spec({"/pets": {"post": op(requestBody={"content": {
            "application/json": {"schema": {"type": "array", "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"},
                               "sku": {"type": "string"}},
                "required": ["sku"]}}}}})}})
        report = diff_openapi(base, cand)
        self.assertEqual(kinds(report), [("request-field-required-added", BREAKING)])
        self.assertEqual(report.changes[0].location,
                         "requestBody:application/json[].sku")


class TestValidation(unittest.TestCase):
    def test_non_mapping_spec_raises_type_error(self):
        with self.assertRaises(TypeError):
            diff_openapi([], spec())
        with self.assertRaises(TypeError):
            diff_openapi(spec(), None)

    def test_missing_or_non_three_version_raises_value_error(self):
        with self.assertRaises(ValueError):
            diff_openapi({"paths": {}}, spec())
        with self.assertRaises(ValueError):
            diff_openapi(spec(version="2.0"), spec())
        with self.assertRaises(ValueError):
            diff_openapi(spec(), spec(version=3))

    def test_empty_paths_are_accepted(self):
        report = diff_openapi({"openapi": "3.1.0"}, {"openapi": "3.1.0", "paths": {}})
        self.assertEqual(report.changes, ())

    def test_parameters_must_be_a_list(self):
        bad = spec({"/pets": {"get": op(parameters="limit")}})
        with self.assertRaises(TypeError):
            diff_openapi(bad, spec({"/pets": {"get": op()}}))


if __name__ == "__main__":
    unittest.main()
