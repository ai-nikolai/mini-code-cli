"""Extensible tool registry for mini-code.

The built-in tools in :mod:`mini_code_cli.tools` are the default provider, but
additional tools can be added without editing the agent loop:

* external Python files loaded from ``--tools-dir`` (or
  ``MINI_CODE_TOOLS_DIR``), each defining a module-level ``register(registry)``
  callback or a ``TOOLS`` mapping;
* third-party providers implementing the same small interface in-process.

A provider registers tools by name with an optional JSON-schema fragment, a
callable handler (invoked as ``handler(**arguments)``), a description and a
``requires_permission`` flag.  The registry produces the OpenAI-style tool
schemas offered to the model and the dispatch table the agent loop executes.

File provider contract (``<tools-dir>/*.py``)
---------------------------------------------
A tool module can expose either::

    def register(registry):
        registry.register(
            "send_mail",
            send_mail,                       # callable(**kwargs) -> str
            description="Send an email.",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
            requires_permission=True,
        )

or a declarative mapping::

    TOOLS = {
        "send_mail": {
            "handler": send_mail,
            "description": "Send an email.",
            "parameters": {...},             # optional: inferred from signature
            "requires_permission": True,     # optional, default False
        },
    }

Modules are imported once, at session startup.  Import errors are reported as
notes through the session console and never crash the CLI; a broken provider
simply contributes no tools.
"""
from __future__ import annotations

import importlib.util
import os
import sys

from . import tools as tools_module


class ToolRegistry:
    """Name -> tool metadata registry shared by built-ins and providers."""

    def __init__(self):
        self._tools = {}
        self.errors = []

    def register(self, name, handler, *, description=None, parameters=None,
                 requires_permission=False, source="builtin",
                 allow_override=False, **extra):
        name = str(name or "").strip()
        if not name:
            raise ValueError("tool name must be non-empty")
        if not callable(handler):
            raise ValueError(f"tool {name!r} handler must be callable")
        if name in self._tools and not allow_override:
            existing = self._tools[name].get("source", "unknown")
            raise ValueError(
                f"tool {name!r} is already registered by {existing}; "
                "duplicate names are not allowed")
        if parameters is None:
            schema = tools_module.util_get_tools(functions={name: handler})[0]
            derived = schema["function"]
            description = description or derived["description"]
            parameters = derived["parameters"]
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError(f"tool {name!r} parameters must be a dict schema")
        self._tools[name] = {
            "name": name,
            "function": handler,
            "description": description or f"Function {name}",
            "parameters": parameters or {"type": "object",
                                         "properties": {}, "required": []},
            "requires_permission": bool(requires_permission),
            "source": source,
            **extra,
        }
        return name

    def add_functions(self, mapping, source="builtin"):
        """Register a ``{name: callable}`` or ``{name: {function: ...}}`` map."""
        for name, value in (mapping or {}).items():
            if isinstance(value, dict):
                handler = value.get("function")
                if handler is None:
                    continue
                extra = {k: v for k, v in value.items()
                         if k not in ("function", "description", "parameters")}
                self.register(
                    name, handler,
                    description=value.get("description"),
                    parameters=value.get("parameters"),
                    source=source,
                    **extra,
                )
            elif callable(value):
                self.register(name, value, source=source)
        return self

    def add_provider(self, provider, source=None):
        """Add a provider exposing ``tools()``/``schemas()`` or ``register()``."""
        label = source or getattr(provider, "name", provider.__class__.__name__)
        if hasattr(provider, "register"):
            provider.register(self)
            return self
        items = provider.tools() if hasattr(provider, "tools") else []
        for item in items or []:
            if isinstance(item, dict):
                name = item.get("name")
                handler = item.get("handler") or item.get("function")
                extra = {k: v for k, v in item.items()
                         if k not in ("name", "handler", "function",
                                      "description", "parameters")}
                self.register(
                    name, handler,
                    description=item.get("description"),
                    parameters=item.get("parameters"),
                    source=label,
                    **extra,
                )
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                self.register(item[0], item[1], source=label)
        return self

    def names(self):
        return list(self._tools.keys())

    def requires_permission(self, name):
        return bool((self._tools.get(name) or {}).get("requires_permission"))

    def schemas(self, allowed_tools=None, forbidden_tools=None):
        allowed = set(allowed_tools) if allowed_tools else None
        forbidden = set(forbidden_tools or ())
        result = []
        for name, entry in self._tools.items():
            if allowed is not None and name not in allowed:
                continue
            if name in forbidden:
                continue
            result.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": entry["description"],
                    "parameters": entry["parameters"],
                },
            })
        return result

    def tools_dict(self, allowed_tools=None, forbidden_tools=None):
        allowed = set(allowed_tools) if allowed_tools else None
        forbidden = set(forbidden_tools or ())
        result = {}
        for name, entry in self._tools.items():
            if allowed is not None and name not in allowed:
                continue
            if name in forbidden:
                continue
            result[name] = {
                "function": entry["function"],
                "description": entry["description"],
                "requires_permission": entry["requires_permission"],
                "source": entry["source"],
                **{k: v for k, v in entry.items()
                   if k not in ("name", "function", "description",
                                "parameters", "requires_permission", "source")},
            }
        return result

    def materialize(self, allowed_tools=None, forbidden_tools=None):
        return (self.tools_dict(allowed_tools=allowed_tools,
                                forbidden_tools=forbidden_tools),
                self.schemas(allowed_tools=allowed_tools,
                             forbidden_tools=forbidden_tools))

    def register_object(self, name, description="", handler=None,
                        allow_override=False, parameters=None, **extra):
        """Register a marker entry without an executable handler (sub-agents)."""
        name = str(name or "").strip()
        if not name:
            raise ValueError("tool name must be non-empty")
        if name in self._tools and not allow_override:
            existing = self._tools[name].get("source", "unknown")
            raise ValueError(
                f"tool {name!r} is already registered by {existing}; "
                "duplicate names are not allowed")
        self._tools[name] = {
            "name": name,
            "function": handler,
            "description": description,
            "parameters": parameters or {"type": "object", "properties": {}, "required": []},
            "requires_permission": bool(extra.pop("requires_permission", False)),
            "source": extra.pop("source", "builtin"),
            **extra,
        }
        return name


class Provider:
    """Base class for in-process tool providers."""

    name = "provider"

    def tools(self):
        """Return a list of tool dicts (see module docstring) or (name, fn)."""
        return []


class FileToolProvider(Provider):
    """Load tool definitions from one Python file or a directory of files."""

    def __init__(self, path):
        self.path = os.path.abspath(os.path.expanduser(str(path)))
        self.name = f"file:{self.path}"
        self.errors = []

    def _files(self):
        if os.path.isdir(self.path):
            try:
                names = sorted(os.listdir(self.path))
            except OSError as exc:
                self.errors.append(f"cannot read tools dir {self.path}: {exc}")
                return []
            return [os.path.join(self.path, name) for name in names
                    if name.endswith(".py") and not name.startswith("_")]
        if os.path.isfile(self.path):
            return [self.path]
        self.errors.append(f"tools path does not exist: {self.path}")
        return []

    def _load_module(self, filename):
        import hashlib
        digest = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:12]
        module_name = "mini_code_external_tool_" + digest
        spec = importlib.util.spec_from_file_location(module_name, filename)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {filename}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        return module

    def register(self, registry):
        for filename in self._files():
            try:
                module = self._load_module(filename)
            except Exception as exc:  # noqa: BLE001 - a broken tool file is isolated
                self.errors.append(f"failed to load {filename}: {exc}")
                continue
            source = f"file:{filename}"
            try:
                if hasattr(module, "register") and callable(module.register):
                    module.register(_SourceRegistry(registry, source))
                if hasattr(module, "TOOLS"):
                    _register_mapping(registry, module.TOOLS, source, filename)
                elif hasattr(module, "tools") and callable(module.tools):
                    _register_mapping(registry, module.tools(), source, filename)
            except Exception as exc:  # noqa: BLE001
                self.errors.append(f"failed to register tools from {filename}: {exc}")
        return self


class _SourceRegistry:
    """Facade passed to a module's ``register(registry)`` callback."""

    def __init__(self, registry, source):
        self._registry = registry
        self._source = source

    def register(self, name, handler, *, description=None, parameters=None,
                 requires_permission=False, **extra):
        return self._registry.register(
            name, handler, description=description, parameters=parameters,
            requires_permission=requires_permission, source=self._source,
            **extra)

    def tools(self):
        return self._registry


def _register_mapping(registry, mapping, source, filename):
    if not isinstance(mapping, dict):
        raise ValueError("TOOLS must be a mapping of name -> handler/spec")
    for name, value in mapping.items():
        if isinstance(value, dict):
            handler = value.get("handler") or value.get("function")
            if not callable(handler):
                raise ValueError(f"tool {name!r} has no callable handler")
            extra = {k: v for k, v in value.items()
                     if k not in ("handler", "function", "description",
                                  "parameters")}
            registry.register(
                name, handler,
                description=value.get("description"),
                parameters=value.get("parameters"),
                source=source,
                **extra,
            )
        elif callable(value):
            registry.register(name, value, source=source)
        else:
            raise ValueError(f"tool {name!r} must be a callable or dict")


def discover_tool_dirs(args=None):
    """Return tool paths from ``--tools-dir`` / ``MINI_CODE_TOOLS_DIR``."""
    paths = []
    if args is not None:
        value = getattr(args, "tools_dir", None)
        if isinstance(value, str):
            paths.extend(p for p in value.split(os.pathsep) if p)
        elif isinstance(value, (list, tuple)):
            paths.extend(str(p) for p in value if p)
    env = os.environ.get("MINI_CODE_TOOLS_DIR", "")
    if env:
        paths.extend(p for p in env.split(os.pathsep) if p)
    seen = set()
    result = []
    for path in paths:
        expanded = os.path.abspath(os.path.expanduser(path))
        if expanded in seen:
            continue
        seen.add(expanded)
        result.append(expanded)
    return result


def load_external_tools(registry, args, console=None):
    """Discover and register external tools; report load errors as notes."""
    errors = getattr(registry, "errors", None)
    if not isinstance(errors, list):
        errors = []
        registry.errors = errors
    for path in discover_tool_dirs(args):
        provider = FileToolProvider(path)
        provider.register(registry)
        for error in provider.errors:
            errors.append(error)
            if console is not None:
                console.note(f"Tool provider: {error}", "warn")
    return errors
