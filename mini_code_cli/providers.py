"""Global model-provider definitions for mini-code.

Providers live in ``providers.json`` under mini-code's config directory
(``~/.config/mini-code`` unless ``MINI_CODE_CONFIG_DIR`` is set). The file is
written atomically with mode 0600 and API keys are never included in
``public_*`` responses.

A provider supplies an OpenAI-compatible ``base_url``, a default ``model`` and
either a stored ``api_key`` or an ``api_key_env`` reference. Use a provider with
``mini-code --provider <id>`` or manage them through the protocol
``providers.list`` / ``providers.set`` / ``providers.delete`` /
``providers.default`` / ``providers.use`` commands.
"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile

PROVIDERS_VERSION = 1
PROVIDERS_FILENAME = "providers.json"


class ProviderError(ValueError):
    """Invalid provider definition or unknown provider."""


def config_dir():
    override = os.environ.get("MINI_CODE_CONFIG_DIR")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(os.path.expanduser("~"), ".config", "mini-code")


def providers_path(path=None):
    if path:
        return os.path.abspath(os.path.expanduser(str(path)))
    env_path = os.environ.get("MINI_CODE_PROVIDERS_FILE")
    if env_path:
        return os.path.abspath(os.path.expanduser(env_path))
    return os.path.join(config_dir(), PROVIDERS_FILENAME)


def _atomic_write(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, mode=0o700, exist_ok=True)
    try:
        os.chmod(directory, 0o700)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=".providers-", suffix=".tmp",
                               dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _normalise_provider(raw, index=0):
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    base_url = str(raw.get("base_url") or raw.get("url") or "").strip()
    model = str(raw.get("model") or "").strip()
    provider_id = str(raw.get("id") or "").strip()
    if not provider_id:
        slug = re.sub(r"[^a-z0-9]+", "-", (name or model or base_url).lower()).strip("-")
        provider_id = slug or f"provider-{index + 1}"
    return {
        "id": provider_id,
        "name": name or model or base_url or provider_id,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": str(raw.get("api_key") or ""),
        "api_key_env": str(raw.get("api_key_env") or ""),
    }


def load_registry(path=None):
    file_path = providers_path(path)
    payload = None
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            payload = loaded
    except (OSError, ValueError):
        payload = None
    if payload is None:
        payload = {}
    providers = []
    raw_providers = payload.get("providers")
    if isinstance(raw_providers, list):
        for index, raw in enumerate(raw_providers):
            provider = _normalise_provider(raw, index)
            if provider is not None and all(
                    item["id"] != provider["id"] for item in providers):
                providers.append(provider)
    default_provider = str(payload.get("default_provider") or "") or None
    if not any(item["id"] == default_provider for item in providers):
        default_provider = None
    return {
        "version": PROVIDERS_VERSION,
        "providers": providers,
        "default_provider": default_provider,
    }


def save_registry(registry, path=None):
    file_path = providers_path(path)
    _atomic_write(file_path, {
        "version": PROVIDERS_VERSION,
        "providers": registry.get("providers", []),
        "default_provider": registry.get("default_provider"),
    })
    return file_path


def public_provider(provider):
    result = copy.deepcopy(provider or {})
    key = result.pop("api_key", "") or ""
    result["has_api_key"] = bool(key)
    result["api_key_hint"] = (
        key[:3] + "\u2026" + key[-4:] if len(key) > 8
        else ("\u2022\u2022\u2022\u2022" if key else "")
    )
    result.setdefault("name", result.get("id", "Provider"))
    result.setdefault("base_url", "")
    result.setdefault("model", "")
    result.setdefault("api_key_env", "")
    return result


def state(path=None):
    registry = load_registry(path)
    return {
        "providers": [public_provider(item)
                      for item in registry["providers"]],
        "default_provider": registry["default_provider"],
        "file": providers_path(path),
    }


def get_provider(provider_id, path=None):
    registry = load_registry(path)
    for item in registry["providers"]:
        if item["id"] == provider_id:
            return copy.deepcopy(item)
    raise ProviderError(f"unknown provider {provider_id!r}")


def upsert_provider(payload, path=None):
    if not isinstance(payload, dict):
        raise ProviderError("provider payload must be an object")
    registry = load_registry(path)
    providers = registry["providers"]
    requested_id = str(payload.get("id") or "").strip()
    existing = next((item for item in providers
                     if item["id"] == requested_id), None) if requested_id else None
    if existing is None:
        name = str(payload.get("name") or payload.get("model")
                   or payload.get("base_url") or "provider").strip()
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "provider"
        provider_id = requested_id or slug
        if any(item["id"] == provider_id for item in providers):
            provider_id = f"{provider_id}-{len(providers) + 1}"
        merged = {
            "id": provider_id, "name": name, "base_url": "", "model": "",
            "api_key": "", "api_key_env": "",
        }
    else:
        merged = dict(existing)
    for key in ("name", "base_url", "model", "api_key_env"):
        if key in payload:
            merged[key] = str(payload.get(key) or "").strip()
    if payload.get("clear_api_key"):
        merged["api_key"] = ""
    elif str(payload.get("api_key") or "").strip():
        merged["api_key"] = str(payload.get("api_key")).strip()
    merged["base_url"] = str(merged.get("base_url") or "").rstrip("/")
    merged["name"] = (merged.get("name") or merged.get("model")
                      or merged.get("base_url") or merged["id"])
    if not merged["base_url"]:
        raise ProviderError(
            "provider needs a base URL (e.g. http://localhost:30000)")
    if not merged["base_url"].startswith(("http://", "https://")):
        raise ProviderError("provider base URL must start with http:// or https://")
    if existing is None:
        providers.append(merged)
    else:
        providers[providers.index(existing)] = merged
    if payload.get("set_default") or not registry.get("default_provider"):
        registry["default_provider"] = merged["id"]
    if payload.get("clear_default") and registry.get("default_provider") == merged["id"]:
        remaining = [item["id"] for item in providers if item["id"] != merged["id"]]
        registry["default_provider"] = remaining[0] if remaining else None
    save_registry(registry, path)
    return {
        "provider": public_provider(merged),
        **state(path),
    }


def delete_provider(provider_id, path=None):
    registry = load_registry(path)
    providers = registry["providers"]
    if not any(item["id"] == provider_id for item in providers):
        raise ProviderError(f"unknown provider {provider_id!r}")
    registry["providers"] = [item for item in providers
                             if item["id"] != provider_id]
    if registry.get("default_provider") == provider_id:
        registry["default_provider"] = (
            registry["providers"][0]["id"] if registry["providers"] else None)
    save_registry(registry, path)
    return state(path)


def set_default_provider(provider_id, path=None):
    registry = load_registry(path)
    if provider_id:
        if not any(item["id"] == provider_id
                   for item in registry["providers"]):
            raise ProviderError(f"unknown provider {provider_id!r}")
        registry["default_provider"] = provider_id
    else:
        registry["default_provider"] = None
    save_registry(registry, path)
    return state(path)


def resolve_provider(ref=None, path=None):
    """Resolve a provider id/name (or default) with its effective API key."""
    registry = load_registry(path)
    providers = registry["providers"]
    if not providers:
        raise ProviderError(
            "no providers configured; add one to providers.json")
    wanted = str(ref or "").strip() or str(registry.get("default_provider") or "")
    if not wanted:
        raise ProviderError(
            "no provider selected and no default provider configured")
    provider = None
    for item in providers:
        if item["id"] == wanted or item["name"].lower() == wanted.lower():
            provider = item
            break
    if provider is None:
        raise ProviderError(f"unknown provider {wanted!r}")
    result = copy.deepcopy(provider)
    env_name = result.get("api_key_env") or ""
    if env_name and os.environ.get(env_name):
        result["api_key"] = os.environ.get(env_name, "")
    elif not result.get("api_key") and env_name:
        result["api_key"] = ""
    return result
