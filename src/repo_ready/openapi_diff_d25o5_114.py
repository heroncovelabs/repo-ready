"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference plus
a ``has_breaking_changes`` gate verdict.

Only a subset of the specification is compared:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* parameters, merged from the path item and the operation and keyed by
  ``in`` and ``name`` (path parameters always count as required);
* the request body and its media types;
* response status codes and their media types;
* schemas under parameters, request bodies and responses: ``type``,
  ``enum``, ``properties``, ``required`` and ``items``, recursively.

Local ``$ref`` values (``#/components/...``) are resolved against the
document they appear in; other references are compared as they are.

A change is *breaking* when a client written against the base document may
stop working with the candidate:

* removed paths, operations, parameters, media types and response codes;
* new required parameters or request body, and parameters or request
  properties that became required;
* removed schema properties, in requests and responses alike, and response
  properties that are no longer required;
* changed schema types and narrowed enums (values dropped, or an enum
  introduced where there was none).

Everything else reported (new paths, operations, optional parameters,
optional properties, response codes, media types, widened enums) is
non-breaking.

Changes are sorted by URL path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item, in the order they are inspected.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and the candidate document.

    ``path`` is the URL path and ``method`` the lower-case HTTP method, empty
    for path-level changes.  ``location`` points inside the operation, such
    as ``requestBody/content/application/json/schema/properties/name``.
    """

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(spec: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` within ``spec``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return node
        seen.add(ref)
        target: object = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                return node
            target = target[token]
        node = target
    return node


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, breaking: bool, op: tuple[str, str], location: str, detail: str) -> None:
        path, method = op
        target = " ".join(part for part in (method.upper(), path, location) if part)
        self.changes.append(ApiChange(kind, path, method, location, breaking, f"{target} {detail}"))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            op = (path, "")
            if path not in new_paths:
                self.add("path_removed", True, op, "", "was removed")
            elif path not in old_paths:
                self.add("path_added", False, op, "", "was added")
            else:
                self.compare_path_item(
                    path,
                    _mapping(_resolve(self.base, old_paths[path])),
                    _mapping(_resolve(self.candidate, new_paths[path])),
                )

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            op = (path, method)
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add("operation_removed", True, op, "", "was removed")
            elif old_op is None:
                self.add("operation_added", False, op, "", "was added")
            else:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self.compare_parameters(
                    op,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(op, old_op, new_op)
                self.compare_responses(op, old_op, new_op)

    @staticmethod
    def parameters(spec: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-item and operation parameters; the operation wins."""
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            for parameter in source or ():
                parameter = _resolve(spec, parameter)
                if isinstance(parameter, Mapping) and "name" in parameter:
                    merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self,
        op: tuple[str, str],
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(old_params) | set(new_params)):
            location = f"parameters/{key[0]}/{key[1]}"
            old_param, new_param = old_params.get(key), new_params.get(key)
            if new_param is None:
                self.add("parameter_removed", True, op, location, "was removed")
            elif old_param is None:
                if _is_required(new_param):
                    self.add("required_parameter_added", True, op, location, "was added as required")
                else:
                    self.add("optional_parameter_added", False, op, location, "was added as optional")
            else:
                old_required, new_required = _is_required(old_param), _is_required(new_param)
                if new_required and not old_required:
                    self.add("parameter_became_required", True, op, location, "is now required")
                elif old_required and not new_required:
                    self.add("parameter_became_optional", False, op, location, "is no longer required")
                self.compare_schema(
                    op, f"{location}/schema", old_param.get("schema"), new_param.get("schema"), request=True
                )

    def compare_request_body(self, op: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody")))
        location = "requestBody"
        if not old_body and not new_body:
            return
        if not new_body:
            self.add("request_body_removed", True, op, location, "was removed")
        elif not old_body:
            if new_body.get("required") is True:
                self.add("required_request_body_added", True, op, location, "was added as required")
            else:
                self.add("optional_request_body_added", False, op, location, "was added as optional")
        else:
            if new_body.get("required") is True and old_body.get("required") is not True:
                self.add("request_body_became_required", True, op, location, "is now required")
            self.compare_content(op, location, old_body, new_body, request=True)

    def compare_responses(self, op: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        # Status codes may be ints when the document was loaded from YAML.
        old_responses = {str(code): value for code, value in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): value for code, value in _mapping(new_op.get("responses")).items()}
        for status in sorted(set(old_responses) | set(new_responses)):
            location = f"responses/{status}"
            if status not in new_responses:
                self.add("response_removed", True, op, location, "was removed")
            elif status not in old_responses:
                self.add("response_added", False, op, location, "was added")
            else:
                self.compare_content(
                    op,
                    location,
                    _mapping(_resolve(self.base, old_responses[status])),
                    _mapping(_resolve(self.candidate, new_responses[status])),
                    request=False,
                )

    def compare_content(
        self, op: tuple[str, str], location: str, old: Mapping, new: Mapping, request: bool
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = f"{location}/content/{media_type}"
            if media_type not in new_content:
                self.add("media_type_removed", True, op, media_location, "was removed")
            elif media_type not in old_content:
                self.add("media_type_added", False, op, media_location, "was added")
            else:
                self.compare_schema(
                    op,
                    f"{media_location}/schema",
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    request,
                )

    def compare_schema(
        self,
        op: tuple[str, str],
        location: str,
        old: object,
        new: object,
        request: bool,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old_schema, new_schema = _resolve(self.base, old), _resolve(self.candidate, new)
        if not isinstance(old_schema, Mapping) or not isinstance(new_schema, Mapping):
            return
        # Recursive schemas would otherwise be walked forever.
        pair = (id(old_schema), id(new_schema))
        if pair in seen:
            return
        seen = seen | {pair}

        old_type, new_type = old_schema.get("type"), new_schema.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add("type_changed", True, op, location, f"type changed from {old_type!r} to {new_type!r}")

        self.compare_enum(op, location, old_schema.get("enum"), new_schema.get("enum"))
        self.compare_properties(op, location, old_schema, new_schema, request, seen)

        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                op, f"{location}/items", old_schema["items"], new_schema["items"], request, seen
            )

    def compare_enum(self, op: tuple[str, str], location: str, old_enum: object, new_enum: object) -> None:
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add("enum_widened", False, op, location, "is no longer restricted to an enum")
        elif old_enum is None:
            self.add("enum_narrowed", True, op, location, "is now restricted to an enum")
        else:
            dropped = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if dropped:
                self.add("enum_narrowed", True, op, location, f"enum dropped {dropped!r}")
            if added:
                self.add("enum_widened", False, op, location, f"enum added {added!r}")

    def compare_properties(
        self,
        op: tuple[str, str],
        location: str,
        old_schema: Mapping,
        new_schema: Mapping,
        request: bool,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        old_props, new_props = _mapping(old_schema.get("properties")), _mapping(new_schema.get("properties"))
        old_required = set(old_schema.get("required") or ())
        new_required = set(new_schema.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            prop_location = f"{location}/properties/{name}"
            if name not in new_props:
                self.add("property_removed", True, op, prop_location, "was removed")
            elif name not in old_props:
                if request and name in new_required:
                    self.add("required_property_added", True, op, prop_location, "was added as required")
                else:
                    self.add("property_added", False, op, prop_location, "was added")
            else:
                if request and name in new_required - old_required:
                    self.add("property_became_required", True, op, prop_location, "is now required")
                elif not request and name in old_required - new_required:
                    self.add("property_became_optional", True, op, prop_location, "is no longer guaranteed")
                self.compare_schema(op, prop_location, old_props[name], new_props[name], request, seen)


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The published OpenAPI 3.x document, as a parsed mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
