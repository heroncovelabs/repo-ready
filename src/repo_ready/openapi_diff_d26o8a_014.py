"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base and
a candidate document (plain dicts, as returned by :func:`json.loads`) and
reports one :class:`Change` per difference it finds in this subset of the
specification:

* paths and HTTP methods: removed ones are breaking, added ones are not;
* parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter, or an optional one that became
  required, is breaking; new optional or removed parameters are not;
* request bodies: a body that became required is breaking;
* response status codes: removed codes are breaking, added ones are not;
* media types of request and response content: removed ones are breaking,
  added ones are not;
* schemas of parameters, request bodies and responses, recursing through
  ``properties`` and array ``items``:

  - a changed ``type`` is breaking;
  - a narrowed ``enum`` (values removed, or an enum introduced) is breaking,
    a widened one is not;
  - in requests, a new required property or a property that became required
    is breaking, a new optional property or a removed property is not;
  - in responses, a removed property is breaking, a new one is not.

Local ``$ref`` pointers (``#/components/...``) are resolved against the
document they appear in; recursive schemas are compared once per pair of
references.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element within the operation,
    for example ``parameter[query:limit]``, ``request[application/json].user.name``
    or ``response[200][application/json].items[].id``; it is ``""`` for path
    and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffResult:
    """The sorted changes and whether any of them is breaking."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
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
    return node


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(Change(self.path, self.method, location, kind, severity, message))

    def paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, ""
            if path not in new_paths:
                self.add("", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in old_paths:
                self.add("", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                self.path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))

    def path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            if old_operation is None and new_operation is None:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if new_operation is None:
                self.add("", "operation_removed", BREAKING, f"operation {route} was removed")
            elif old_operation is None:
                self.add("", "operation_added", NON_BREAKING, f"operation {route} was added")
            else:
                self.parameters(
                    self.operation_parameters(self.base, old_item, old_operation),
                    self.operation_parameters(self.candidate, new_item, new_operation),
                )
                self.request_body(
                    _mapping(_resolve(self.base, old_operation.get("requestBody"))),
                    _mapping(_resolve(self.candidate, new_operation.get("requestBody"))),
                )
                self.responses(
                    _mapping(old_operation.get("responses")),
                    _mapping(new_operation.get("responses")),
                )

    @staticmethod
    def operation_parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of ``operation``."""
        result: dict[tuple[str, str], Mapping] = {}
        for entry in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _mapping(_resolve(document, entry))
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def parameters(
        self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameter[{location}:{name}]"
            label = f"{location} parameter {name!r}"
            if key not in new:
                self.add(where, "parameter_removed", NON_BREAKING, f"{label} was removed")
                continue
            required = location == "path" or new[key].get("required") is True
            if key not in old:
                if required:
                    self.add(where, "required_parameter_added", BREAKING,
                             f"required {label} was added")
                else:
                    self.add(where, "optional_parameter_added", NON_BREAKING,
                             f"optional {label} was added")
                continue
            if required and not (location == "path" or old[key].get("required") is True):
                self.add(where, "parameter_became_required", BREAKING,
                         f"{label} became required")
            self.schema(old[key].get("schema"), new[key].get("schema"), where, True, frozenset())

    def request_body(self, old: Mapping, new: Mapping) -> None:
        if new.get("required") is True and old.get("required") is not True:
            self.add("request", "request_body_became_required", BREAKING,
                     "request body became required")
        self.content(_mapping(old.get("content")), _mapping(new.get("content")), "request", True)

    def responses(self, old: Mapping, new: Mapping) -> None:
        old_codes = {str(code): response for code, response in old.items()}
        new_codes = {str(code): response for code, response in new.items()}
        for code in sorted(old_codes.keys() | new_codes.keys()):
            where = f"response[{code}]"
            if code not in new_codes:
                self.add(where, "response_removed", BREAKING, f"response {code} was removed")
            elif code not in old_codes:
                self.add(where, "response_added", NON_BREAKING, f"response {code} was added")
            else:
                old_response = _mapping(_resolve(self.base, old_codes[code]))
                new_response = _mapping(_resolve(self.candidate, new_codes[code]))
                self.content(
                    _mapping(old_response.get("content")),
                    _mapping(new_response.get("content")),
                    where,
                    False,
                )

    def content(self, old: Mapping, new: Mapping, prefix: str, in_request: bool) -> None:
        for media in sorted(old.keys() | new.keys()):
            where = f"{prefix}[{media}]"
            if media not in new:
                self.add(where, "media_type_removed", BREAKING, f"media type {media} was removed")
            elif media not in old:
                self.add(where, "media_type_added", NON_BREAKING, f"media type {media} was added")
            else:
                self.schema(
                    _mapping(old[media]).get("schema"),
                    _mapping(new[media]).get("schema"),
                    where,
                    in_request,
                    frozenset(),
                )

    def schema(
        self,
        old: object,
        new: object,
        where: str,
        in_request: bool,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        old_ref, new_ref = _ref(old), _ref(new)
        if old_ref is not None and new_ref is not None:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        old, new = _resolve(self.base, old), _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        if old.get("type") != new.get("type"):
            self.add(where, "type_changed", BREAKING,
                     f"type changed from {old.get('type')!r} to {new.get('type')!r}")
            return
        self.enum(old.get("enum"), new.get("enum"), where)

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{where}.{name}"
            if name not in new_properties:
                severity = NON_BREAKING if in_request else BREAKING
                self.add(child, "property_removed", severity, f"property {name!r} was removed")
            elif name not in old_properties:
                if in_request and name in new_required:
                    self.add(child, "required_property_added", BREAKING,
                             f"required property {name!r} was added")
                else:
                    self.add(child, "property_added", NON_BREAKING,
                             f"property {name!r} was added")
            else:
                if in_request and name in new_required and name not in old_required:
                    self.add(child, "property_became_required", BREAKING,
                             f"property {name!r} became required")
                self.schema(old_properties[name], new_properties[name], child, in_request, seen)

        if "items" in old and "items" in new:
            self.schema(old["items"], new["items"], f"{where}[]", in_request, seen)

    def enum(self, old: object, new: object, where: str) -> None:
        if new is None:
            if old is not None:
                self.add(where, "enum_widened", NON_BREAKING, "enum constraint was removed")
            return
        if old is None:
            self.add(where, "enum_narrowed", BREAKING, "enum constraint was added")
            return
        removed = sorted(repr(value) for value in old if value not in new)
        added = sorted(repr(value) for value in new if value not in old)
        if removed:
            self.add(where, "enum_narrowed", BREAKING,
                     f"enum values removed: {', '.join(removed)}")
        if added:
            self.add(where, "enum_widened", NON_BREAKING,
                     f"enum values added: {', '.join(added)}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a dict.
        candidate: The proposed document, as a dict.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is ``True`` when any change is
        breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.paths()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return DiffResult(changes, any(change.is_breaking for change in changes))
