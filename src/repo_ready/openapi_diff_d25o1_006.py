"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- in a
``base`` and a ``candidate`` document and returns an :class:`OpenApiDiff`
holding one :class:`ApiChange` per difference.

Breaking changes (``severity == "breaking"``):

* a removed path, operation, response status code or media type;
* a parameter or request field that is newly required, whether it was added
  as required or an existing optional one became required;
* a narrowed enum: values removed, or an enum introduced where there was none;
* a removed response property;
* a changed schema ``type``.

Non-breaking changes: added paths, operations, status codes and media types,
added optional parameters and fields, added response properties, removed
parameters and request fields, and widened enums.

Parameters are the path-level ``parameters`` overridden by the operation's
own, keyed by location (``in``) and name; path parameters are always
required.  Schemas are compared recursively through ``properties`` and array
``items``, so nested fields are reported with dotted names such as
``address.city`` or ``tags[]``.  Local ``$ref`` pointers are resolved and
recursive schemas are compared once per pair of references.

Changes are sorted by path, method, location, kind and message, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY: Mapping = {}


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the part of the operation that changed, such
    as ``"parameter query:limit"``, ``"request application/json"`` or
    ``"response 200 application/json"``, and is ``""`` for path- and
    operation-level changes.  Field order defines the sort order.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY


def _deref(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node), ref


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def record(
        self, severity: str, kind: str, where: tuple[str, str], location: str, message: str
    ) -> None:
        path, method = where
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    def diff_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            where = (path, "")
            if path not in new_paths:
                self.record(BREAKING, "path_removed", where, "", f"path {path} was removed")
            elif path not in old_paths:
                self.record(NON_BREAKING, "path_added", where, "", f"path {path} was added")
            else:
                self.diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            where = (path, method)
            route = f"{method.upper()} {path}"
            if method not in new_item:
                self.record(BREAKING, "operation_removed", where, "", f"{route} was removed")
            elif method not in old_item:
                self.record(NON_BREAKING, "operation_added", where, "", f"{route} was added")
            else:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.diff_parameters(
                    where,
                    _parameters(self.base, old_item, old_op),
                    _parameters(self.candidate, new_item, new_op),
                )
                old_body, _ = _deref(self.base, old_op.get("requestBody"))
                new_body, _ = _deref(self.candidate, new_op.get("requestBody"))
                self.diff_content(where, "request", old_body, new_body, "request")
                self.diff_responses(
                    where, _mapping(old_op.get("responses")), _mapping(new_op.get("responses"))
                )

    def diff_parameters(
        self,
        where: tuple[str, str],
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_params.keys() | new_params.keys()):
            location = f"parameter {key[0]}:{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new_params:
                self.record(
                    NON_BREAKING, "parameter_removed", where, location, f"{label} was removed"
                )
                continue
            new_required = _is_required(new_params[key])
            if key not in old_params:
                if new_required:
                    self.record(
                        BREAKING, "required_parameter_added", where, location,
                        f"required {label} was added",
                    )
                else:
                    self.record(
                        NON_BREAKING, "optional_parameter_added", where, location,
                        f"optional {label} was added",
                    )
                continue
            if new_required and not _is_required(old_params[key]):
                self.record(
                    BREAKING, "parameter_became_required", where, location,
                    f"{label} became required",
                )
            self.diff_schema(
                where, location, "",
                old_params[key].get("schema"), new_params[key].get("schema"),
                "request", frozenset(),
            )

    def diff_responses(
        self, where: tuple[str, str], old_responses: Mapping, new_responses: Mapping
    ) -> None:
        old_by_code = {str(code): response for code, response in old_responses.items()}
        new_by_code = {str(code): response for code, response in new_responses.items()}
        for code in sorted(old_by_code.keys() | new_by_code.keys()):
            location = f"response {code}"
            if code not in new_by_code:
                self.record(BREAKING, "response_removed", where, location, f"{location} was removed")
            elif code not in old_by_code:
                self.record(NON_BREAKING, "response_added", where, location, f"{location} was added")
            else:
                old_response, _ = _deref(self.base, old_by_code[code])
                new_response, _ = _deref(self.candidate, new_by_code[code])
                self.diff_content(where, location, old_response, new_response, "response")

    def diff_content(
        self, where: tuple[str, str], prefix: str, old: Mapping, new: Mapping, side: str
    ) -> None:
        """Compare the ``content`` media types of a request body or response."""
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() | new_content.keys()):
            location = f"{prefix} {media_type}"
            if media_type not in new_content:
                self.record(
                    BREAKING, "media_type_removed", where, location, f"{location} was removed"
                )
            elif media_type not in old_content:
                self.record(
                    NON_BREAKING, "media_type_added", where, location, f"{location} was added"
                )
            else:
                self.diff_schema(
                    where, location, "",
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    side, frozenset(),
                )

    def diff_schema(
        self,
        where: tuple[str, str],
        location: str,
        field: str,
        old_node: object,
        new_node: object,
        side: str,
        visiting: frozenset[tuple[str, str]],
    ) -> None:
        """Compare two schemas; ``side`` is ``"request"`` or ``"response"``."""
        old, old_ref = _deref(self.base, old_node)
        new, new_ref = _deref(self.candidate, new_node)
        if old_ref is not None and new_ref is not None:
            if (old_ref, new_ref) in visiting:
                return
            visiting = visiting | {(old_ref, new_ref)}
        label = f"field {field!r}" if field else "schema"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.record(
                BREAKING, "type_changed", where, location,
                f"{label} type changed from {old_type!r} to {new_type!r}",
            )
            return

        self.diff_enum(where, location, label, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(_strings(old.get("required")))
        new_required = set(_strings(new.get("required")))
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{field}.{name}" if field else name
            if name not in new_props:
                if side == "response":
                    self.record(
                        BREAKING, "response_property_removed", where, location,
                        f"response property {child!r} was removed",
                    )
                else:
                    self.record(
                        NON_BREAKING, "request_field_removed", where, location,
                        f"request field {child!r} was removed",
                    )
            elif name not in old_props:
                if side == "request" and name in new_required:
                    self.record(
                        BREAKING, "required_request_field_added", where, location,
                        f"required request field {child!r} was added",
                    )
                else:
                    self.record(
                        NON_BREAKING, f"{side}_field_added", where, location,
                        f"optional {side} field {child!r} was added",
                    )
            else:
                if side == "request" and name in new_required and name not in old_required:
                    self.record(
                        BREAKING, "request_field_became_required", where, location,
                        f"request field {child!r} became required",
                    )
                self.diff_schema(
                    where, location, child, old_props[name], new_props[name], side, visiting
                )

        if "items" in old and "items" in new:
            self.diff_schema(
                where, location, f"{field}[]", old["items"], new["items"], side, visiting
            )

    def diff_enum(
        self, where: tuple[str, str], location: str, label: str, old_enum: object, new_enum: object
    ) -> None:
        if isinstance(new_enum, list) and not isinstance(old_enum, list):
            self.record(
                BREAKING, "enum_narrowed", where, location,
                f"{label} is now restricted to {new_enum!r}",
            )
        elif isinstance(old_enum, list) and not isinstance(new_enum, list):
            self.record(
                NON_BREAKING, "enum_widened", where, location,
                f"{label} is no longer restricted to an enum",
            )
        elif isinstance(old_enum, list) and isinstance(new_enum, list):
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                self.record(
                    BREAKING, "enum_narrowed", where, location,
                    f"{label} enum values removed: {removed!r}",
                )
            if added:
                self.record(
                    NON_BREAKING, "enum_widened", where, location,
                    f"{label} enum values added: {added!r}",
                )


def _strings(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], Mapping]:
    """Map ``(location, name)`` to the operation's effective parameters."""
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        if not isinstance(declared, list):
            continue
        for entry in declared:
            parameter, _ = _deref(document, entry)
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = parameter
    return result


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiff(tuple(sorted(differ.changes)))
