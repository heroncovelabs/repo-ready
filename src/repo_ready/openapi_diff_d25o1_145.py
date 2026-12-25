"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and reports one :class:`OpenApiChange` per
difference in the supported subset:

* Paths and HTTP methods: a removal is breaking, an addition is not.  The
  operations of a removed or added path are not reported separately.
* Parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``; path parameters are always required): a new required parameter,
  or an optional one that becomes required, is breaking; a new optional
  parameter, a removed one, or one that becomes optional is not.
* Request body schemas: a new required field, or an existing field that
  becomes required, is breaking; a new optional field or a removed field is
  not.
* Response status codes: a removal is breaking, an addition is not.  Within
  a status code both documents declare, a removed response property is
  breaking and an added one is not.
* In any compared schema, a changed ``type`` or an ``enum`` that loses
  values (or gains an ``enum`` restriction) is breaking; an ``enum`` that
  only gains values (or drops its restriction) is not.

Schemas are compared recursively through ``properties`` and array ``items``
for each media type that both documents declare.  Local ``$ref`` pointers
are resolved, and recursive schemas are compared once per pair of
references.  Composition keywords (``allOf``, ``oneOf``, ``anyOf``) are not
interpreted.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
location, then kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` names where in the operation the change is, for
    example ``"parameter query limit"`` or
    ``"response 200 application/json body.items[].id"``; it is empty for
    path and method changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.is_breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _resolve(document: Mapping, node: object, label: str) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref followed."""
    seen: set[str] = set()
    ref = None
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node, ref


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], bool] = {}
    for entry in declared:
        parameter, _ = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _content(document: Mapping, holder: object, label: str) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    holder, _ = _resolve(document, holder, label)
    content = _mapping(_mapping(holder, label).get("content"), f"{label} content")
    return {
        media: _mapping(entry, f"{label} {media}").get("schema")
        for media, entry in content.items()
    }


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
    )


class _Comparison:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(
        self, severity: str, kind: str, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(OpenApiChange(severity, kind, path, method, location, message))

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"), "base paths")
        candidate_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.add(BREAKING, "path_removed", path, None, "", f"path {path} was removed")
            elif path not in base_paths:
                self.add(NON_BREAKING, "path_added", path, None, "", f"path {path} was added")
            else:
                self.compare_path(
                    path,
                    _mapping(base_paths[path], f"base path {path}"),
                    _mapping(candidate_paths[path], f"candidate path {path}"),
                )

    def compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            route = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self.add(BREAKING, "operation_removed", path, method, "", f"{route} was removed")
            elif in_candidate and not in_base:
                self.add(NON_BREAKING, "operation_added", path, method, "", f"{route} was added")
            elif in_base:
                self.compare_operation(path, method, base_item, candidate_item)

    def compare_operation(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        base_op = _mapping(base_item[method], f"base {route}")
        candidate_op = _mapping(candidate_item[method], f"candidate {route}")
        self.compare_parameters(path, method, base_item, base_op, candidate_item, candidate_op)

        base_body = _content(self.base, base_op.get("requestBody"), f"base {route} requestBody")
        candidate_body = _content(
            self.candidate, candidate_op.get("requestBody"), f"candidate {route} requestBody"
        )
        for media in sorted(base_body.keys() & candidate_body.keys()):
            self.compare_schema(
                path, method, f"request {media}", "body",
                base_body[media], candidate_body[media], _REQUEST, frozenset(),
            )

        base_responses = _mapping(base_op.get("responses"), f"base {route} responses")
        candidate_responses = _mapping(
            candidate_op.get("responses"), f"candidate {route} responses"
        )
        base_by_status = {str(status): value for status, value in base_responses.items()}
        candidate_by_status = {
            str(status): value for status, value in candidate_responses.items()
        }
        for status in sorted(base_by_status.keys() | candidate_by_status.keys()):
            location = f"response {status}"
            if status not in candidate_by_status:
                self.add(
                    BREAKING, "response_removed", path, method, location,
                    f"{route} no longer returns status {status}",
                )
            elif status not in base_by_status:
                self.add(
                    NON_BREAKING, "response_added", path, method, location,
                    f"{route} may now return status {status}",
                )
            else:
                base_content = _content(
                    self.base, base_by_status[status], f"base {route} {location}"
                )
                candidate_content = _content(
                    self.candidate, candidate_by_status[status], f"candidate {route} {location}"
                )
                for media in sorted(base_content.keys() & candidate_content.keys()):
                    self.compare_schema(
                        path, method, f"{location} {media}", "body",
                        base_content[media], candidate_content[media], _RESPONSE, frozenset(),
                    )

    def compare_parameters(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_op: Mapping,
        candidate_item: Mapping,
        candidate_op: Mapping,
    ) -> None:
        route = f"{method.upper()} {path}"
        old = {
            **_parameters(self.base, base_item.get("parameters"), f"base {path}"),
            **_parameters(self.base, base_op.get("parameters"), f"base {route}"),
        }
        new = {
            **_parameters(self.candidate, candidate_item.get("parameters"), f"candidate {path}"),
            **_parameters(self.candidate, candidate_op.get("parameters"), f"candidate {route}"),
        }
        for key in sorted(old.keys() | new.keys()):
            where, name = key
            location = f"parameter {where} {name}"
            subject = f"{route} {where} parameter {name!r}"
            if key not in new:
                self.add(
                    NON_BREAKING, "parameter_removed", path, method, location,
                    f"{subject} was removed",
                )
            elif key not in old:
                if new[key]:
                    self.add(
                        BREAKING, "required_parameter_added", path, method, location,
                        f"{subject} was added as required",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_parameter_added", path, method, location,
                        f"{subject} was added as optional",
                    )
            elif new[key] and not old[key]:
                self.add(
                    BREAKING, "parameter_became_required", path, method, location,
                    f"{subject} is now required",
                )
            elif old[key] and not new[key]:
                self.add(
                    NON_BREAKING, "parameter_became_optional", path, method, location,
                    f"{subject} is now optional",
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        prefix: str,
        field: str,
        old: object,
        new: object,
        direction: str,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        label = f"{method.upper()} {path} {prefix} {field}"
        old, old_ref = _resolve(self.base, old, f"base {label}")
        new, new_ref = _resolve(self.candidate, new, f"candidate {label}")
        if old_ref is not None and new_ref is not None:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        location = f"{prefix} {field}"
        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                BREAKING, "type_changed", path, method, location,
                f"{label} changed type from {old_type!r} to {new_type!r}",
            )
            return

        self.compare_enum(path, method, location, label, old.get("enum"), new.get("enum"))

        old_properties = _mapping(old.get("properties"), f"base {label} properties")
        new_properties = _mapping(new.get("properties"), f"candidate {label} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{field}.{name}"
            child_location = f"{prefix} {child}"
            subject = f"{method.upper()} {path} {prefix} field {child!r}"
            if name not in new_properties:
                if direction == _RESPONSE:
                    self.add(
                        BREAKING, "response_property_removed", path, method, child_location,
                        f"{subject} was removed",
                    )
                else:
                    self.add(
                        NON_BREAKING, "request_field_removed", path, method, child_location,
                        f"{subject} was removed",
                    )
            elif name not in old_properties:
                if direction == _RESPONSE:
                    self.add(
                        NON_BREAKING, "response_property_added", path, method, child_location,
                        f"{subject} was added",
                    )
                elif name in new_required:
                    self.add(
                        BREAKING, "request_required_field_added", path, method, child_location,
                        f"{subject} was added as required",
                    )
                else:
                    self.add(
                        NON_BREAKING, "request_optional_field_added", path, method,
                        child_location, f"{subject} was added as optional",
                    )
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.add(
                        BREAKING, "request_field_became_required", path, method,
                        child_location, f"{subject} is now required",
                    )
                self.compare_schema(
                    path, method, prefix, child,
                    old_properties[name], new_properties[name], direction, seen,
                )

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, prefix, f"{field}[]", old["items"], new["items"], direction, seen
            )

    def compare_enum(
        self, path: str, method: str, location: str, label: str, old: object, new: object
    ) -> None:
        if old is None and new is None:
            return
        if new is None:
            self.add(
                NON_BREAKING, "enum_widened", path, method, location,
                f"{label} is no longer restricted to an enum",
            )
        elif old is None:
            self.add(
                BREAKING, "enum_narrowed", path, method, location,
                f"{label} is now restricted to {list(new)!r}",
            )
        else:
            removed = [value for value in old if value not in new]
            added = [value for value in new if value not in old]
            if removed:
                self.add(
                    BREAKING, "enum_narrowed", path, method, location,
                    f"{label} no longer allows {removed!r}",
                )
            elif added:
                self.add(
                    NON_BREAKING, "enum_widened", path, method, location,
                    f"{label} now also allows {added!r}",
                )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The current published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a section the comparison reads is malformed, or a
            ``$ref`` is not local, is circular, or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    return OpenApiDiffReport(tuple(sorted(comparison.changes, key=_sort_key)))
